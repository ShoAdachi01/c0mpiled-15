"""Compare saved policies on the Power PCB Holdout and Audit benchmarks."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from evolft.advisor import OpenAICompatAdvisor
from evolft.storage import RunStorage
from evolft.trainer import MockTrainer, build_trainer
from evolft.types import Problem, RunConfig, VerifyResult
from power_pcb.compare import MethodPoint, MethodSeries, write_comparison_report
from power_pcb.task import PowerPcbTask


def evaluate_policy(
    problems: list[Problem],
    solve: Callable[[Problem], VerifyResult],
    label: str,
    position: int,
) -> MethodPoint:
    results = {problem.id: solve(problem) for problem in problems}
    return MethodPoint(
        step_label=label,
        x_value=position,
        mean_score=round(sum(result.score for result in results.values()) / len(problems), 4),
        pass_rate=round(sum(result.passed for result in results.values()) / len(problems), 4),
        per_spec_scores={spec_id: result.score for spec_id, result in results.items()},
    )


def evaluate_checkpoint(
    config: RunConfig,
    task: PowerPcbTask,
    benchmarks: tuple[list[Problem], list[Problem]],
    adapter: Path | None,
    label: str,
    position: int,
) -> tuple[MethodPoint, MethodPoint]:
    if adapter is not None:
        weight_files = (
            ("mock_adapter.json",) if config.trainer == "mock" else ("adapter_model.safetensors", "adapter_model.bin")
        )
        if not any((adapter / name).is_file() for name in weight_files):
            raise ValueError(f"No {config.trainer} adapter weights in {adapter}")

    trainer = build_trainer(config)
    trainer.load_or_init(champion_adapter_path=str(adapter) if adapter else None)
    if isinstance(trainer, MockTrainer):
        trainer.bind_task(task)

    def solve(problem: Problem) -> VerifyResult:
        completion = trainer.generate(
            [
                {"role": "system", "content": task.system_prompt},
                {"role": "user", "content": problem.prompt},
            ],
            max_new_tokens=config.max_completion_length,
        )
        return task.verify(problem.prompt, completion, problem.metadata)

    holdout, audit = benchmarks
    return (
        evaluate_policy(holdout, solve, label, position),
        evaluate_policy(audit, solve, label, position),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--trainer", choices=("mock", "grpo"))
    parser.add_argument("--frontier-base-url")
    parser.add_argument("--frontier-model")
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()

    if bool(args.frontier_base_url) != bool(args.frontier_model):
        parser.error("--frontier-base-url and --frontier-model must be set together")
    if not all((args.run_dir / name).is_file() for name in ("config.json", "state.json")):
        parser.error(f"{args.run_dir} must contain config.json and state.json")
    storage = RunStorage(args.run_dir)
    config = storage.load_config()
    state = storage.load_state()
    if config is None or state is None:
        parser.error(f"Could not read the run in {args.run_dir}")
    trainer_name = args.trainer or config.trainer
    if trainer_name not in ("mock", "grpo"):
        parser.error("Select --trainer mock or --trainer grpo")
    # Direct generation uses the model, without a separate vLLM engine.
    config = replace(config, trainer=trainer_name, use_vllm=False)

    gen0_dir = storage.adapters_dir / "gen_0000"
    baseline = gen0_dir if gen0_dir.is_dir() else None
    champion_gen = int(state["champion_gen"])
    saved_adapter = state.get("champion_adapter_path")
    if saved_adapter:
        champion = storage.run_dir / saved_adapter
        if Path(saved_adapter).is_absolute() or not champion.is_dir():
            # Older runs can store paths from the original working directory or VM.
            champion = storage.adapters_dir / Path(saved_adapter).name
        if not champion.is_dir():
            parser.error(f"Champion adapter directory missing: {champion}")
    elif champion_gen == 0:
        champion = baseline
    else:
        parser.error(f"State is missing the adapter path for Champion Gen {champion_gen}")

    task = PowerPcbTask(snapshot_dir="", backend="ode" if trainer_name == "mock" else None)
    benchmarks = task.get_holdout(), task.get_audit()
    baseline_scores = evaluate_checkpoint(config, task, benchmarks, baseline, "Gen 0", 0)
    champion_scores = (
        tuple(replace(point, step_label="Champion", x_value=1) for point in baseline_scores)
        if champion == baseline
        else evaluate_checkpoint(config, task, benchmarks, champion, "Champion", 1)
    )
    policies = [
        ("Gen 0 baseline", "#3b82f6", baseline_scores),
        (f"Champion (Gen {champion_gen})", "#10b981", champion_scores),
    ]

    if args.frontier_base_url:
        advisor = OpenAICompatAdvisor(args.frontier_base_url, args.frontier_model)

        def solve_frontier(problem: Problem) -> VerifyResult:
            _, result = advisor.solve(
                task,
                problem,
                lambda completion: task.verify(problem.prompt, completion, problem.metadata),
                max_retries=0,
            )
            if result.reason == "frontier_api_error":
                raise SystemExit(f"Frontier request failed for {problem.id}")
            return result

        holdout, audit = benchmarks
        policies.append(
            (
                "Frontier",
                "#f59e0b",
                (
                    evaluate_policy(holdout, solve_frontier, "Frontier", 2),
                    evaluate_policy(audit, solve_frontier, "Frontier", 2),
                ),
            )
        )

    out_dir = args.out_dir or storage.run_dir / "comparison"
    report = write_comparison_report(
        out_dir,
        [MethodSeries(name, color, [holdout]) for name, color, (holdout, _) in policies],
        [MethodSeries(name, color, [audit]) for name, color, (_, audit) in policies],
        policy_comparison=True,
    )

    if trainer_name == "mock":
        print("Mock dry run (mock completions do not synthesize PCB designs).")
    print(f"{'Policy':<20} {'Holdout score':>13} {'Holdout pass':>12} {'Audit OOD score':>15} {'Audit pass':>10}")
    for name, _, (holdout, audit) in policies:
        print(
            f"{name:<20} {holdout.mean_score:>13.4f} {holdout.pass_rate:>12.1%} "
            f"{audit.mean_score:>15.4f} {audit.pass_rate:>10.1%}"
        )
    print(f"Report at {report}")
    print(f"Metrics at {out_dir / 'comparison_data.json'}")


if __name__ == "__main__":
    main()
