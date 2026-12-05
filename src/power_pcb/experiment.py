"""Run one PowerPCB search or training arm under shared comparison rules."""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from threading import Lock

from evolft.buffer import TrainingBuffer
from evolft.engine import ContinuousFTLoop
from evolft.storage import RunStorage
from evolft.trainer import build_trainer
from evolft.types import RunConfig
from power_pcb.demo_evidence import measure_answer, summarize
from power_pcb.experiment_budget import BudgetedTeacher
from power_pcb.experiment_examples import teacher_probes, verified_examples
from power_pcb.experiment_trace import TrainingTrace, write_json
from power_pcb.model_snapshot import model_snapshot
from power_pcb.task import PowerPcbTask

MODEL = "unsloth/gemma-4-E4B-it-unsloth-bnb-4bit"


class VerificationLimitReached(RuntimeError):
    pass


class SearchTask:
    """Count every training verifier invocation, including teacher retries and GRPO rewards."""

    def __init__(self, task: PowerPcbTask, limit: int, path: Path):
        self.task = task
        self.limit = limit
        self.path = path
        self.calls = 0
        self.lock = Lock()
        self._save()

    def __getattr__(self, name):
        return getattr(self.task, name)

    def _save(self) -> None:
        write_json(self.path, {"started": self.calls, "limit": self.limit})

    def verify(self, prompt, completion, metadata):
        with self.lock:
            if self.calls >= self.limit:
                raise VerificationLimitReached("Training verification budget exhausted")
            self.calls += 1
            self._save()
        return self.task.verify(prompt, completion, metadata)


class CandidateSearch(ContinuousFTLoop):
    def __init__(self, *args, trace, **kwargs):
        super().__init__(*args, **kwargs)
        self.trace = trace
        self.passing_answers = []
        self.answer_lock = Lock()

    def _solve_local(self, problem):
        with self.trace.phase("search_local_generation_and_scoring"):
            answers = super()._solve_local(problem)
        self._remember(answers)
        return answers

    def _solve_frontier(self, problem):
        answer = super()._solve_frontier(problem)
        self._remember([answer])
        return answer

    def _remember(self, answers):
        with self.answer_lock:
            self.passing_answers.extend(answer for answer in answers if answer.passed)

    def evaluation_examples(self, practice):
        examples = {}
        for row in sorted(self.passing_answers, key=lambda row: (-row.score, row.problem_id, row.completion)):
            examples.setdefault(row.prompt, row.completion)
        for prompt, answer in practice:
            examples.setdefault(prompt, answer)
        return list(examples.items())[:2]


def make_teacher(limit: Decimal, ledger: Path) -> BudgetedTeacher:
    return BudgetedTeacher(
        "https://openrouter.ai/api/v1",
        "deepseek/deepseek-v4.1-flash-1017",
        os.environ["OPENROUTER_API_KEY"],
        timeout=45,
        openrouter_distillation_provider="primeintellect",
        limit=limit,
        ledger=ledger,
    )


def evaluate(task, trainer, config, trace, run_dir: Path, examples, adapter: str) -> None:
    sets = {"holdout": task.get_holdout(), "ood": task.get_audit()}
    system = [{"role": "system", "content": task.system_prompt}]
    prompt_prefix = system.copy()
    for question, answer in examples:
        prompt_prefix.extend([{"role": "user", "content": question}, {"role": "assistant", "content": answer}])
    tokenizer = trainer.tokenizer
    max_prompt_tokens = max(256, config.max_seq_length - config.max_completion_length)

    def context_fits(prefix) -> bool:
        token_lengths = []
        for problems in sets.values():
            for problem in problems:
                messages = [*prefix, {"role": "user", "content": problem.prompt}]
                text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                token_lengths.append(len(tokenizer(text)["input_ids"]))
        return max(token_lengths, default=0) <= max_prompt_tokens

    while len(prompt_prefix) > 1 and not context_fits(prompt_prefix):
        del prompt_prefix[-2:]
    if not context_fits(prompt_prefix):
        raise ValueError("An evaluation specification does not fit in the model context")
    protocol = {
        "problem_sets": {name: [problem.to_dict() for problem in problems] for name, problems in sets.items()},
        "system_prompt_sha256": sha256(task.system_prompt.encode()).hexdigest(),
        "model": MODEL,
        "revision": os.environ.get("POWER_PCB_MODEL_REVISION") or None,
        "max_seq_length": config.max_seq_length,
        "max_new_tokens": config.max_completion_length,
        "temperature": 0.0,
        "batch_size": 1,
        "seed": config.seed,
        "example_policy": "up to 2 verified search answers, then verified practice answers; truncate examples before cases",
        "attention": "sdpa",
        "fast_generation": False,
        "ngspice": subprocess.check_output(["ngspice", "--version"], text=True).strip(),
    }
    write_json(run_dir / "evaluation_protocol.json", protocol)
    write_json(run_dir / "evaluation_context.json", {"messages": prompt_prefix, "adapter": adapter})
    scores = {}
    with trace.phase("evaluation"):
        for name, problems in sets.items():
            rows = []
            for problem in problems:
                case_dir = run_dir / "evaluation" / name / problem.id
                case_dir.mkdir(parents=True, exist_ok=True)
                messages = [*prompt_prefix, {"role": "user", "content": problem.prompt}]
                started = time.time()
                receipt = {"status": "started", "started_at_unix": started, "messages": messages}
                write_json(case_dir / "receipt.json", receipt)
                with trace.phase(f"{name}_generation"):
                    (completion,) = trainer.generate_batch(
                        [messages], max_new_tokens=config.max_completion_length, temperature=0.0
                    )
                    receipt.update(status="generated", completion=completion, generated_at_unix=time.time())
                    write_json(case_dir / "receipt.json", receipt)
                with trace.phase(f"{name}_scoring"):
                    row = measure_answer(problem, completion, case_dir)
                    rows.append(row)
                    receipt.update(status="scored", finished_at_unix=time.time())
                    write_json(case_dir / "receipt.json", receipt)
                    scores[name] = summarize(rows) | {
                        "passed": sum(r["passed"] for r in rows),
                        "total": len(problems),
                        "unscored": len(problems) - len(rows),
                    }
                    write_json(run_dir / "scores.json", scores)
    write_json(run_dir / "evaluation_complete.json", {"adapter": adapter, "finished_at_unix": time.time()})


def run(
    run_dir: Path,
    api_limit: Decimal,
    training_seconds: float,
    rollout_limit: int,
    arm: str,
    evaluate_only: bool,
    evaluate_adapter: str | None,
) -> None:
    import torch

    trace = TrainingTrace(run_dir / ("evaluation_trace.json" if evaluate_only else "training_trace.json"))
    storage = RunStorage(run_dir)
    task = PowerPcbTask(backend="ngspice", snapshot_dir="")
    config = RunConfig(
        task="power_pcb",
        model_name=MODEL,
        trainer="grpo",
        generations=1,
        problems_per_gen=4,
        max_explore_rounds_per_cycle=2,
        max_steps_per_gen=2,
        num_generations=4,
        max_seq_length=4096,
        max_completion_length=1536,
        run_dir=str(run_dir),
        frontier_retries=1,
        enable_sft_bridge=False,
        replay_ratio=0.2 if arm == "historical" else 1.0,
    )
    with trace.phase("model_load"):
        revision = os.environ.get("POWER_PCB_MODEL_REVISION")
        if revision:
            config.model_name = model_snapshot(MODEL, revision)
        trainer = build_trainer(config)
        trainer.load_or_init(champion_adapter_path=evaluate_adapter)
        trainer.model.get_base_model().set_attn_implementation("sdpa")
        bind = getattr(trainer, "bind_task", None)
        if bind is not None:
            bind(task)
    if evaluate_only:
        examples = json.loads((run_dir / "evaluation_examples.json").read_text())["examples"]
        adapter = Path(evaluate_adapter).name if evaluate_adapter else "base"
        evaluate(task, trainer, config, trace, run_dir, examples, adapter)
        trace.publish(status="completed")
        return

    storage.save_config(config)
    with trace.phase("verify_practice"):
        examples = verified_examples(task)
        write_json(run_dir / "evaluation_examples.json", {"examples": examples})
    adapter = "base"
    if arm != "frozen":
        with trace.phase("sft", torch.cuda.synchronize):
            trainer.train_sft_bridge(
                task,
                [{"prompt": prompt, "completion": completion} for prompt, completion in examples],
                max_steps=4,
                deadline=time.monotonic() + training_seconds * 0.25,
                on_update=trace.record_sft_update,
            )
        if not trace.sft_updates:
            raise RuntimeError("SFT produced no optimizer updates")
        with trace.phase("save_sft_adapter"):
            trainer.save_adapter(run_dir / "sft_adapter")
        adapter = "sft_adapter"
        write_json(run_dir / "sft_checkpoint.json", {"updates": trace.sft_updates})

    teacher = make_teacher(api_limit, run_dir / "teacher_usage.jsonl")
    teacher.examples = examples
    search = SearchTask(task, rollout_limit, run_dir / "verification_budget.json")
    loop = CandidateSearch(config=config, task=search, trainer=trainer, storage=storage, advisor=teacher, trace=trace)
    buffer = TrainingBuffer()
    excluded = {p.prompt.strip() for p in task.get_holdout() + task.get_audit()}
    # Independent API probes do not contribute answers or cases to these arms.
    probe_ids = {problem.id for problem in teacher_probes(task)}
    seeds = [problem for problem in task.get_seeds() if problem.id not in probe_ids]
    buffer.explore_progress = dict(
        cycle=1, explore_rounds=0, explored_problems=0, frontier_passed=0, dropped_proposals=0
    )
    # A separate GRPO verifier quota is part of the same total cap in each arm.
    reserve = config.num_generations * config.max_steps_per_gen
    per_round_cap = config.problems_per_gen * (config.num_generations + config.frontier_retries + 1)
    rounds = min(config.max_explore_rounds_per_cycle, (rollout_limit - reserve) // per_round_cap)
    with trace.phase("exploration"):
        with ThreadPoolExecutor(max_workers=config.problems_per_gen) as executor:
            for index in range(rounds):
                with trace.phase("exploration_round"):
                    loop._explore_round(buffer, seeds, excluded, random.Random(f"{config.seed}:1:{index}"), executor)
                buffer.explore_progress["explore_rounds"] += 1
                storage.save_buffer(buffer)
                write_json(run_dir / "evaluation_examples.json", {"examples": loop.evaluation_examples(examples)})

    grpo_status = "not_applicable" if arm == "frozen" else "insufficient_verified_rollouts"
    if arm != "frozen" and len(buffer.grpo_pool) >= config.min_grpo_problems:
        trainer.grpo_observer = trace
        champion = trainer.snapshot_champion()
        selected = list(buffer.grpo_pool.values())[: config.min_grpo_problems]
        problems = [row[0] for row in selected]
        rollouts = [rollout for _, group in selected for rollout in group]
        trace.first_grpo_started = time.monotonic()
        with trace.phase("grpo"):
            try:
                _, metrics = trainer.train_generation(
                    search,
                    problems,
                    1,
                    run_dir / "grpo_adapter",
                    precollected_rollouts=rollouts,
                )
            except VerificationLimitReached:
                trainer.restore_champion(champion)
                grpo_status = "verification_limit"
            else:
                grpo_status = "saved" if trace.grpo_updates else "no_optimizer_updates"
                write_json(run_dir / "grpo_metrics.json", metrics)
                if trace.grpo_updates:
                    adapter = "grpo_adapter"
                    write_json(run_dir / "grpo_checkpoint.json", {"updates": trace.grpo_updates})
    write_json(run_dir / "training_outcome.json", {"grpo": grpo_status, "evaluation_adapter": adapter})
    evaluate(task, trainer, config, trace, run_dir, loop.evaluation_examples(examples), adapter)
    trace.publish(status="completed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--api-limit", type=Decimal, required=True)
    parser.add_argument("--training-seconds", type=float, required=True)
    parser.add_argument("--rollout-limit", type=int, required=True)
    parser.add_argument("--arm", choices=("historical", "frozen", "continual"), required=True)
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--evaluate-adapter")
    args = parser.parse_args()
    run(
        args.run_dir,
        args.api_limit,
        args.training_seconds,
        args.rollout_limit,
        args.arm,
        args.evaluate_only,
        args.evaluate_adapter,
    )
