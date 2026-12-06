"""Collect frozen-model or checkpoint PowerPCB evidence on an A100."""

from __future__ import annotations

import re
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
app = modal.App("evolft-power-pcb-evidence")
volume = modal.Volume.from_name("evolft-power-pcb-a100")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ngspice")
    .uv_sync(str(ROOT), extras=["gpu"], extra_options="--no-dev")
    .env(
        {
            "PYTHONPATH": "/opt/evolft/src",
            "POWER_PCB_BACKEND": "ngspice",
            "HF_HOME": "/data/hf",
            "UNSLOTH_COMPILE_DISABLE": "1",
        }
    )
    .add_local_dir(ROOT / "src", remote_path="/opt/evolft/src")
)


@app.function(image=image, gpu="A100", cpu=4, memory=24576, timeout=1080, volumes={"/data": volume})
def collect(run_id: str, mode: str, adapter: str, search_seconds: int, search_evals: int) -> dict:
    import json
    import subprocess
    import time

    from evolft.trainer import build_trainer
    from evolft.types import RunConfig
    from power_pcb.demo_evidence import measure_answer, summarize
    from power_pcb.experiment_examples import verified_examples
    from power_pcb.experiment_trace import write_json
    from power_pcb.task import PowerPcbTask

    start = time.monotonic()
    out = Path("/data/demo") / run_id / mode
    out.mkdir(parents=True, exist_ok=True)
    with (out / "configuration.json").open("x") as config_file:
        json.dump(
            {"mode": mode, "adapter": adapter, "search_seconds": search_seconds, "search_evals": search_evals},
            config_file,
        )
    config = RunConfig(
        task="power_pcb",
        trainer="grpo",
        model_name="unsloth/gemma-4-E4B-it-unsloth-bnb-4bit",
        max_seq_length=4096,
        max_completion_length=1536,
    )
    trainer = build_trainer(config)
    if adapter:
        adapter_path = Path("/data/runs") / adapter
        if not (adapter_path / "adapter_config.json").exists():
            raise FileNotFoundError(f"No saved adapter: {adapter}")
    trainer.load_or_init(champion_adapter_path=str(adapter_path) if adapter else None)
    task = PowerPcbTask(backend="ngspice", snapshot_dir="")
    model_ready = time.monotonic()

    def prompt(problem, examples=()):
        messages = [{"role": "system", "content": task.system_prompt}]
        for question, answer in examples:
            messages.extend([{"role": "user", "content": question}, {"role": "assistant", "content": answer}])
        return [*messages, {"role": "user", "content": problem.prompt}]

    def evaluate(label, problems, examples=()):
        batch = [prompt(p, examples) for p in problems]
        completions = trainer.generate_batch(batch, max_new_tokens=1536, temperature=0.0)
        rows = [
            measure_answer(problem, completion, out / label / problem.id)
            for problem, completion in zip(problems, completions, strict=True)
        ]
        summary = summarize(rows)
        write_json(out / f"{label}.json", summary)
        volume.commit()
        print(f"{mode} {label}: {summary['stages']}; mean={summary['mean_score']}", flush=True)
        return summary

    report = {"mode": mode, "adapter": adapter, "model_load_seconds": model_ready - start}
    if mode == "frozen":
        report["gen0_holdout"] = evaluate("gen0-holdout", task.get_holdout())
        search_start = time.monotonic()
        deadline = search_start + search_seconds
        # Freeze the weights. Rank answers on the training curriculum and use verified examples in context.
        example_pool = [(1.0, q, a) for q, a in verified_examples(task)]
        evaluations = len(example_pool)
        seeds = task.get_seeds()
        previous_batch = 30.0
        for index in range((search_evals - evaluations + 3) // 4):
            batch_started = time.monotonic()
            if batch_started + previous_batch >= deadline:
                break
            problem = seeds[index % len(seeds)]
            count = min(4, search_evals - evaluations)
            generated = trainer.generate_batch([prompt(problem)] * count, max_new_tokens=1536, temperature=0.8)
            for answer in generated:
                result = task.verify(problem.prompt, answer, problem.metadata)
                if result.passed:
                    example_pool.append((result.score, problem.prompt, answer))
            evaluations += len(generated)
            previous_batch = time.monotonic() - batch_started
        examples = []
        for _, question, answer in sorted(example_pool, key=lambda item: -item[0]):
            if question not in {q for q, _ in examples}:
                examples.append((question, answer))
            if len(examples) == 2:
                break
        report["search"] = {
            "elapsed_seconds": time.monotonic() - search_start,
            "evaluations": evaluations,
            "evaluation_cap": search_evals,
            "time_cap_seconds": search_seconds,
            "selected_example_prompts": [q for q, _ in examples],
        }
        report["holdout"] = evaluate("holdout", task.get_holdout(), examples)
        report["ood"] = evaluate("ood", task.get_audit(), examples)
    else:
        report["holdout"] = evaluate("holdout", task.get_holdout())
        if mode == "ft":
            report["ood"] = evaluate("ood", task.get_audit())
    version = subprocess.run(["ngspice", "--version"], capture_output=True, text=True, check=True)
    report["ngspice"] = next((line.strip() for line in version.stdout.splitlines() if "ngspice-" in line), "unknown")
    report["worker_seconds"] = time.monotonic() - start
    write_json(out / "report.json", report)
    volume.commit()
    return {k: v for k, v in report.items() if not isinstance(v, dict)}


@app.local_entrypoint()
def main(run_id: str, mode: str, adapter: str = "", search_seconds: int = 720, search_evals: int = 42) -> None:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", run_id) or mode not in {"frozen", "ft", "sft"}:
        raise ValueError("Supply a valid run ID and frozen, sft, or ft mode")
    if (mode != "frozen") != bool(adapter) or any(part in ("", ".", "..") for part in adapter.split("/") if adapter):
        raise ValueError("Use a relative Volume adapter path for the sft and ft modes")
    if not (0 < search_seconds < 1080 and 2 <= search_evals <= 42):
        raise ValueError("Supply valid search caps")
    collect.remote(run_id, mode, adapter, search_seconds, search_evals)
