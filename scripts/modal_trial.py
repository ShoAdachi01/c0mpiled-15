"""Run or resume the two-cycle PowerPCB comparison on Modal."""

from __future__ import annotations

import json
import os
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
secrets = [modal.Secret.from_dict({"OPENROUTER_API_KEY": openrouter_key})] if openrouter_key else []


@app.function(image=image, gpu="A100", cpu=4, memory=24576, timeout=7200,
              volumes={"/data": volume}, secrets=secrets)
def train(run_id: str, cycles: int) -> dict:
    import shutil

    import torch

    from evolft.advisor import OpenAICompatAdvisor
    from evolft.engine import ContinuousFTLoop
    from evolft.registry import load_task_spec
    from evolft.storage import RunStorage
    from evolft.trainer import build_trainer
    from evolft.types import RunConfig

    gpu = torch.cuda.get_device_properties(0)
    if "A100" not in gpu.name or not torch.cuda.is_bf16_supported():
        raise RuntimeError(f"Expected a BF16-capable A100, got {gpu.name}")
    if not shutil.which("ngspice"):
        raise RuntimeError("ngspice is missing from the image")
    print(f"GPU: {gpu.name}, {gpu.total_memory / 2**30:.1f} GiB, BF16; verifier: ngspice", flush=True)

    run_dir = Path("/data/runs") / run_id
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
        config.frontier_base_url, config.frontier_model, os.environ["OPENROUTER_API_KEY"],
        timeout=180, openrouter_distillation_provider=config.openrouter_distillation_provider,
    )
    loop = ContinuousFTLoop(
        config=config, task=load_task_spec(config.task), trainer=build_trainer(config),
        storage=storage, advisor=advisor,
    )
    print(f"Starting {run_id}: {cycles} total cycles, teacher {TEACHER} via {PROVIDER}", flush=True)
    state = loop.run()
    volume.commit()
    print(f"Final state: {json.dumps(state)}", flush=True)
    return state


@app.local_entrypoint()
def main(run_id: str, cycles: int = 2) -> None:
    import re

    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", run_id) or cycles < 1:
        raise ValueError("Expected a lowercase run ID and a positive total cycle count")
    if not openrouter_key:
        raise RuntimeError("Set OPENROUTER_API_KEY before launching the run")
    train.remote(run_id, cycles)
