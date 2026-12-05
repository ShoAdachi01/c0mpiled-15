"""Run or resume the two-cycle PowerPCB comparison on Modal."""

from __future__ import annotations

import json
import os
import re
import sys
import time
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
APP_NAME = "evolft-power-pcb-a100"
MODEL = "unsloth/gemma-4-E4B-it-unsloth-bnb-4bit"
TEACHER = "deepseek/deepseek-v4.1-flash-1017"
OPENROUTER = "https://openrouter.ai/api/v1"
PROVIDER = "primeintellect"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(APP_NAME, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ngspice")
    .uv_sync(str(ROOT), extras=["gpu"], extra_options="--no-dev")
    .env({"PYTHONPATH": "/opt/evolft/src", "POWER_PCB_BACKEND": "ngspice", "HF_HOME": "/data/hf"})
    .add_local_dir(ROOT / "src", remote_path="/opt/evolft/src")
)
openrouter_key = os.environ.get("OPENROUTER_API_KEY")
openrouter_secret = os.environ.get("POWERPCB_OPENROUTER_MODAL_SECRET")
if openrouter_secret:
    secrets = [modal.Secret.from_name(openrouter_secret, required_keys=["OPENROUTER_API_KEY"])]
else:
    secrets = [modal.Secret.from_dict({"OPENROUTER_API_KEY": openrouter_key})] if openrouter_key else []


def _provenance() -> str:
    paths = [Path(__file__), ROOT / "pyproject.toml", ROOT / "uv.lock", *sorted((ROOT / "src").rglob("*.py"))]
    digest = sha256()
    for path in paths:
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


@app.function(image=image, gpu="A100", cpu=4, memory=24576, timeout=7200, volumes={"/data": volume}, secrets=secrets)
def train(
    run_id: str,
    cycles: int,
    baseline_run_id: str = "",
    gpu_seconds: int = 0,
    evaluation_seconds: int = 0,
    api_limit_usd: str = "",
    first_grpo_seconds: int = 180,
    arm: str = "historical",
    rollout_limit: int = 56,
    revision: str = "",
    provenance: str = "",
    expected_gpu: str = "A100",
) -> dict:
    started = time.monotonic()
    import shutil

    import torch

    from evolft.advisor import OpenAICompatAdvisor
    from evolft.engine import ContinuousFTLoop
    from evolft.registry import load_task_spec
    from evolft.storage import RunStorage
    from evolft.trainer import build_trainer
    from evolft.types import RunConfig

    gpu = torch.cuda.get_device_properties(0)
    if expected_gpu not in gpu.name or not torch.cuda.is_bf16_supported():
        raise RuntimeError(f"Expected a BF16-capable {expected_gpu}, got {gpu.name}")
    if not shutil.which("ngspice"):
        raise RuntimeError("ngspice is missing from the image")
    print(f"GPU: {gpu.name}, {gpu.total_memory / 2**30:.1f} GiB, BF16; verifier: ngspice", flush=True)

    run_dir = Path("/data/runs") / run_id
    if baseline_run_id or arm != "historical":
        from power_pcb.experiment_supervisor import run_experiment

        baseline_dir = run_dir.parent / baseline_run_id if baseline_run_id else None
        result = run_experiment(
            run_dir if baseline_run_id else run_dir / arm,
            baseline_dir,
            gpu_seconds=gpu_seconds,
            evaluation_seconds=evaluation_seconds,
            api_limit=Decimal(api_limit_usd),
            first_grpo_seconds=first_grpo_seconds,
            started=started,
            rollout_limit=rollout_limit,
            arm=arm,
            model_revision=revision,
            provenance=provenance,
            gpu_name=gpu.name,
            checkpoint=volume.commit,
        )
        volume.commit()
        print(f"Comparison report: {json.dumps(result)}", flush=True)
        return result

    os.environ["POWER_PCB_SNAPSHOT_DIR"] = str(run_dir / "pcb_snapshots")

    class ModalRunStorage(RunStorage):
        def save_state(self, state):
            super().save_state(state)
            if state["current_generation"] == 0:
                volume.commit()

        def append_generation(self, record):
            super().append_generation(record)
            volume.commit()

    storage = ModalRunStorage(run_dir)
    routing_path = run_dir / "routing.json"
    routing = {"provider": PROVIDER, "model": TEACHER, "backend": "ngspice"}
    if routing_path.exists() and json.loads(routing_path.read_text()) != routing:
        raise ValueError("Resume requires the same teacher, provider, and verifier")
    routing_path.write_text(json.dumps(routing) + "\n")

    config = RunConfig(
        task="power_pcb",
        model_name=MODEL,
        trainer="grpo",
        generations=cycles,
        problems_per_gen=4,
        max_explore_rounds_per_cycle=2,
        max_steps_per_gen=2,
        num_generations=4,
        max_seq_length=4096,
        max_completion_length=1536,
        run_dir=str(run_dir),
        frontier_base_url=OPENROUTER,
        frontier_model=TEACHER,
        openrouter_distillation_provider=PROVIDER,
    )
    advisor = OpenAICompatAdvisor(
        config.frontier_base_url,
        config.frontier_model,
        os.environ["OPENROUTER_API_KEY"],
        timeout=180,
        openrouter_distillation_provider=config.openrouter_distillation_provider,
    )
    loop = ContinuousFTLoop(
        config=config,
        task=load_task_spec(config.task),
        trainer=build_trainer(config),
        storage=storage,
        advisor=advisor,
    )
    print(f"Starting {run_id}: {cycles} total cycles, teacher {TEACHER} via {PROVIDER}", flush=True)
    state = loop.run()
    volume.commit()
    print(f"Final state: {json.dumps(state)}", flush=True)
    return state


cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ngspice")
    .env({"PYTHONPATH": "/opt/evolft/src"})
    .add_local_dir(ROOT / "src", remote_path="/opt/evolft/src")
)


def _probe_result(path: Path, limit: str, status: str, **worker) -> dict:
    from power_pcb.experiment_supervisor import read_json, usage_report

    pairs = read_json(path / "teacher_probes.json").get("pairs", [])
    complete = [
        row for row in pairs if all(row[label]["status"] == "scored" for label in ("without_examples", "with_examples"))
    ]
    return {
        "status": "partial" if status == "completed" and len(complete) < 4 else status,
        "expected_pairs": 4,
        "completed_pairs": len(complete),
        "without_examples": sum(row["without_examples"]["passed"] for row in complete),
        "with_examples": sum(row["with_examples"]["passed"] for row in complete),
        "limit_usd": limit,
        "usage": usage_report(path / "teacher_usage.jsonl"),
        **worker,
    }


@app.function(image=cpu_image, cpu=2, timeout=120, volumes={"/data": volume}, secrets=secrets)
def teacher_probe(run_id: str, limit: str) -> dict:
    from power_pcb.experiment import make_teacher
    from power_pcb.experiment_examples import paired_probes, verified_examples
    from power_pcb.experiment_trace import write_json
    from power_pcb.task import PowerPcbTask

    started = time.monotonic()
    out = Path("/data/runs") / run_id / "teacher_probe"
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "worker_status.json", {"status": "running", "started_at_unix": time.time()})
    volume.commit()
    task = PowerPcbTask(backend="ngspice", snapshot_dir="")
    examples = verified_examples(task)
    teacher = make_teacher(Decimal(limit), out / "teacher_usage.jsonl")
    paired_probes(teacher, examples, out / "teacher_probes.json", checkpoint=volume.commit)
    elapsed = time.monotonic() - started
    result = _probe_result(out, limit, "completed", cpu_worker_seconds=elapsed)
    write_json(out / "worker_status.json", result)
    volume.commit()
    return result


@app.function(image=cpu_image, cpu=1, timeout=7200, volumes={"/data": volume})
def paired_trial(
    run_id: str,
    gpu_seconds: int,
    evaluation_seconds: int,
    api_limit_usd: str,
    first_grpo_seconds: int,
    rollout_limit: int,
    probe_api_limit_usd: str,
    revision: str,
    provenance: str,
) -> dict:
    from power_pcb.experiment_supervisor import paired_report, read_json, usage_report
    from power_pcb.experiment_trace import write_json

    started = time.monotonic()
    root = Path("/data/runs") / run_id
    root.mkdir(parents=True, exist_ok=False)
    submit = {}
    result = {}
    worker = train.with_options(gpu="H100", cpu=12, timeout=gpu_seconds)

    def launch(label, fn, *args):
        try:
            call = fn.spawn(*args)
        except Exception as exc:
            result[label] = {"invocation_status": "submission_failed", "error_type": type(exc).__name__}
        else:
            submit[label] = call
        write_json(root / "modal_calls.json", {name: call.object_id for name, call in submit.items()})
        volume.commit()

    for arm in ("frozen", "continual"):
        launch(
            arm,
            worker,
            run_id,
            1,
            "",
            gpu_seconds,
            evaluation_seconds,
            api_limit_usd,
            first_grpo_seconds,
            arm,
            rollout_limit,
            revision,
            provenance,
            "H100",
        )
    launch("teacher_probe", teacher_probe, run_id, probe_api_limit_usd)
    for label, call in submit.items():
        try:
            result[label] = call.get()
        except Exception as exc:
            volume.reload()
            out = root / label
            status = "timed_out" if isinstance(exc, (TimeoutError, modal.exception.FunctionTimeoutError)) else "failed"
            result[label] = {
                "invocation_status": status,
                "error_type": type(exc).__name__,
                "last_worker_receipt": read_json(out / "worker_status.json"),
            }
            if label == "teacher_probe":
                result[label].update(_probe_result(out, probe_api_limit_usd, status))
            else:
                result[label].update(
                    {
                        "candidate": read_json(out / "scores.json"),
                        "teacher": usage_report(out / "teacher_usage.jsonl"),
                        "evaluation_complete": False,
                    }
                )
    volume.reload()
    report = paired_report(
        {name: result[name] for name in ("frozen", "continual")},
        result["teacher_probe"],
        {name: call.object_id for name, call in submit.items()},
    )
    report["orchestrator_elapsed_seconds"] = time.monotonic() - started
    report["combined_openrouter_cap_usd"] = str(2 * Decimal(api_limit_usd) + Decimal(probe_api_limit_usd))
    write_json(root / "paired_report.json", report)
    volume.commit()
    print(f"Paired comparison: {report['status']}; see runs/{run_id}/paired_report.json", flush=True)
    return report


@app.local_entrypoint()
def main(
    run_id: str,
    cycles: int = 2,
    baseline_run_id: str = "",
    gpu_seconds: int = 0,
    evaluation_seconds: int = 0,
    api_limit_usd: str = "",
    first_grpo_seconds: int = 180,
    paired: bool = False,
    rollout_limit: int = 56,
    probe_api_limit_usd: str = "",
) -> None:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", run_id) or cycles < 1:
        raise ValueError("Expected a lowercase run ID and a positive total cycle count")
    if not secrets:
        raise RuntimeError("Set POWERPCB_OPENROUTER_MODAL_SECRET or OPENROUTER_API_KEY before launching the run")
    if paired or baseline_run_id:
        if baseline_run_id and (
            paired or run_id == baseline_run_id or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", baseline_run_id)
        ):
            raise ValueError("Use a distinct run ID for the experiment and a valid baseline run ID")
        if not 5 < evaluation_seconds < gpu_seconds - 5 or not 0 < first_grpo_seconds < gpu_seconds < 6900:
            raise ValueError("Supply GPU, evaluation, and first-update deadlines in seconds")
        if not api_limit_usd or not (limit := Decimal(api_limit_usd)).is_finite() or limit <= 0:
            raise ValueError("Supply a positive OpenRouter spend cap in USD")
        if rollout_limit < 32:
            raise ValueError("Supply at least 32 training verification slots per arm")
    elif gpu_seconds or evaluation_seconds or api_limit_usd or first_grpo_seconds != 180 or rollout_limit != 56:
        raise ValueError("Set --paired or --baseline-run-id to use experiment budget flags")
    if paired:
        if not probe_api_limit_usd or not (probe_limit := Decimal(probe_api_limit_usd)).is_finite() or probe_limit <= 0:
            raise ValueError("Supply a positive OpenRouter spend cap for the CPU teacher probes")
        sys.path.insert(0, str(ROOT / "src"))
        from power_pcb.model_snapshot import GEMMA_REVISION

        paired_trial.with_options(timeout=gpu_seconds + 300).remote(
            run_id,
            gpu_seconds,
            evaluation_seconds,
            api_limit_usd,
            first_grpo_seconds,
            rollout_limit,
            probe_api_limit_usd,
            GEMMA_REVISION,
            _provenance(),
        )
        return
    if probe_api_limit_usd:
        raise ValueError("CPU teacher probes require --paired")
    if baseline_run_id:
        sys.path.insert(0, str(ROOT / "src"))
        from power_pcb.model_snapshot import GEMMA_REVISION

        train.with_options(timeout=gpu_seconds).remote(
            run_id,
            cycles,
            baseline_run_id,
            gpu_seconds,
            evaluation_seconds,
            api_limit_usd,
            first_grpo_seconds,
            "historical",
            rollout_limit,
            GEMMA_REVISION,
            _provenance(),
        )
        return
    train.remote(run_id, cycles)
