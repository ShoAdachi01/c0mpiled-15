"""Run the preregistered PowerPCB training and answer-generation jobs."""

from __future__ import annotations

import json
import os
import re
import time
from contextlib import contextmanager, nullcontext
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import modal

ROOT = Path(__file__).resolve().parents[1]
TRAIN_TIMEOUT = 780
INFERENCE_TIMEOUT = 540
FRONTIER_TIMEOUT = 180
H100_CPU = 12
app = modal.App("powerpcb-one-shot-evaluation")
volume = modal.Volume.from_name("evolft-power-pcb-a100")
cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .env({"PYTHONPATH": "/opt/evolft/src"})
    .add_local_dir(ROOT / "src", remote_path="/opt/evolft/src")
)
gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ngspice")
    .uv_sync(str(ROOT), extras=["gpu"], extra_options="--no-dev")
    .env(
        {
            "PYTHONPATH": "/opt/evolft/src",
            "HF_HOME": "/data/hf",
            "UNSLOTH_COMPILE_DISABLE": "1",
            "UNSLOTH_DISABLE_FAST_GENERATION": "1",
        }
    )
    .add_local_dir(ROOT / "src", remote_path="/opt/evolft/src")
)
openrouter = os.getenv("OPENROUTER_API_KEY")
secret_name = os.getenv("POWERPCB_OPENROUTER_MODAL_SECRET")
secrets = (
    [modal.Secret.from_name(secret_name, required_keys=["OPENROUTER_API_KEY"])]
    if secret_name
    else [modal.Secret.from_dict({"OPENROUTER_API_KEY": openrouter})]
    if openrouter
    else []
)


def _out(run_id: str) -> Path:
    return Path("/data/one-shot") / run_id


def _read_file(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return None


def _source_digest() -> str:
    files = [Path(__file__), ROOT / "pyproject.toml", ROOT / "uv.lock"]
    files += sorted((ROOT / "src").rglob("*.py"))
    digest = sha256()
    for path in files:
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(b"\0")
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


class WorkerProgress:
    """Commit progress before work so killed workers leave durable evidence."""

    def __init__(self, run_id: str, job: dict):
        # A warm container may have mounted the Volume before another
        # function published its smoke adapter, checkpoint, or receipts.
        volume.reload()
        self.path = _out(run_id) / "telemetry" / job["key"] / f"{job['attempt_id']}.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            raise RuntimeError("Attempt ID has already been used")
        self.started = time.monotonic()
        self.record = {
            **job,
            "started_at": time.time(),
            "function_call_id": os.getenv("MODAL_FUNCTION_CALL_ID"),
            "task_id": os.getenv("MODAL_TASK_ID"),
            "events": [],
        }

    def publish(self, phase: str, status: str = "running", **details) -> None:
        from power_pcb.experiment_trace import write_json

        now = time.time()
        event = {"phase": phase, "status": status, "at": now, **details}
        self.record["events"].append(event)
        self.record.update(phase=phase, status=status, updated_at=now, worker_seconds=time.monotonic() - self.started)
        write_json(self.path, self.record)
        volume.commit()
        print(f"{self.record['key']}: {phase} ({status})", flush=True)

    @contextmanager
    def track(self):
        self.publish("startup")
        try:
            yield self
        except Exception as exc:
            self.publish(
                self.record["phase"],
                "timed_out" if isinstance(exc, TimeoutError) else "failed",
                error_type=type(exc).__name__,
            )
            raise
        else:
            self.publish("finish", "completed")


class AnswerStore:
    """Keep one durable attempt per case and rebuild the shard aggregate on resume."""

    def __init__(self, target: Path, specs: list[dict], identity: dict, **meta):
        self.target = target
        self.ids = [spec["spec_id"] for spec in specs]
        if len(self.ids) != len(set(self.ids)) or any(not re.fullmatch(r"[A-Za-z0-9_-]+", x) for x in self.ids):
            raise ValueError("Duplicate or unsafe specification IDs")
        self.meta = {**identity, **meta}
        previous = _read_file(target / "answers.json")
        if previous is not None and any(previous.get(key) != val for key, val in identity.items()):
            raise RuntimeError("Existing answers must use the same immutable worker configuration")
        self.started = time.monotonic()
        self.receipts_dir = target / "receipts"
        self.answers_dir = target / "answers"
        self.receipts_dir.mkdir(parents=True, exist_ok=True)
        self.answers_dir.mkdir(parents=True, exist_ok=True)
        self.receipts = {}
        self.answers = {}
        for spec_id in self.ids:
            receipt = _read_file(self.receipts_dir / f"{spec_id}.json")
            answer = _read_file(self.answers_dir / f"{spec_id}.json")
            if receipt:
                self.receipts[spec_id] = receipt
            if answer:
                self.answers[spec_id] = answer
                if not receipt:
                    raise RuntimeError(f"Stored answer for {spec_id} lacks a start receipt")
                if receipt["state"] == "started":
                    self._terminal_receipt(spec_id, answer, answer["finished_at"])
        if not self.receipts and previous and previous.get("answers"):
            raise RuntimeError("Existing answers predate per-case receipts; use a fresh run ID")
        self.flush()

    def flush(self, **meta) -> None:
        from power_pcb.experiment_trace import write_json

        self.meta.update(meta)
        write_json(
            self.target / "answers.json",
            {
                **self.meta,
                "n_expected": len(self.ids),
                "answers": [self.answers[key] for key in self.ids if key in self.answers],
                "receipts": [self.receipts[key] for key in self.ids if key in self.receipts],
                "worker_seconds": time.monotonic() - self.started,
            },
        )
        volume.commit()

    def begin(self, spec_id: str) -> None:
        from power_pcb.experiment_trace import write_json

        if spec_id not in self.ids or spec_id in self.receipts:
            raise RuntimeError(f"Case {spec_id} is outside this shard or already started")
        receipt = {"id": spec_id, "started_at": time.time(), "state": "started"}
        self.receipts[spec_id] = receipt
        write_json(self.receipts_dir / f"{spec_id}.json", receipt)
        self.flush()

    def _terminal_receipt(self, spec_id: str, answer: dict, finished_at: float) -> None:
        from power_pcb.experiment_trace import write_json

        receipt = self.receipts[spec_id]
        receipt.update(state="completed" if answer["completion"] is not None else "no_answer", finished_at=finished_at)
        if "error" in answer:
            receipt["error"] = answer["error"]
        write_json(self.receipts_dir / f"{spec_id}.json", receipt)

    def finish(self, answer: dict, **meta) -> None:
        from power_pcb.experiment_trace import write_json

        spec_id = answer["id"]
        if self.receipts[spec_id]["state"] != "started" or spec_id in self.answers:
            raise RuntimeError(f"Case {spec_id} already has an answer")
        answer = {**answer, "finished_at": time.time()}
        write_json(self.answers_dir / f"{spec_id}.json", answer)
        self.answers[spec_id] = answer
        self._terminal_receipt(spec_id, answer, answer["finished_at"])
        self.flush(**meta)


def _check_smoke(root: Path, job: dict) -> None:
    for name in ("training", "inference"):
        result = _read_file(root / "smoke" / f"{name}.json")
        if (
            not result
            or result.get("status") != "passed"
            or any(result.get(key) != job[key] for key in ("source_sha256", "revision", "protocol_sha256"))
        ):
            raise RuntimeError(f"Same-image {name} smoke has not passed for this source and protocol")


def _adapter_digest(trainer) -> str:
    import torch

    digest = sha256()
    for name, param in sorted(trainer.snapshot_champion().items()):
        digest.update(name.encode())
        digest.update(param.contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _trainer(system: str, revision: str | None):
    from evolft.trainer import build_trainer
    from evolft.types import RunConfig
    from power_pcb.model_snapshot import model_snapshot
    from power_pcb.one_shot.protocol import BASE_MODEL
    from power_pcb.task import PowerPcbTask

    config = RunConfig(
        task="power_pcb",
        trainer="grpo",
        model_name=model_snapshot(BASE_MODEL, revision) if revision else BASE_MODEL,
        max_seq_length=4096,
        max_completion_length=2048,
        lora_rank=32,
        seed=42,
    )
    task = PowerPcbTask(backend="ngspice", snapshot_dir="")
    task.system_prompt = system
    return task, build_trainer(config)


def _load_for_inference(system: str, revision: str | None, adapter: Path | None = None):
    _, trainer = _trainer(system, revision)
    if adapter and not adapter.is_dir():
        raise RuntimeError(f"Adapter directory is missing: {adapter.name}")
    trainer.load_or_init(champion_adapter_path=str(adapter) if adapter else None)
    trainer.model.get_base_model().set_attn_implementation("sdpa")
    return trainer


@app.function(image=gpu_image, gpu="A100", cpu=4, memory=24576, timeout=TRAIN_TIMEOUT, volumes={"/data": volume})
def smoke_train(run_id: str, system: str, deadline: float, job: dict) -> dict:
    from power_pcb.experiment_examples import verified_examples
    from power_pcb.experiment_trace import write_json

    with WorkerProgress(run_id, job).track() as progress:
        root = _out(run_id) / "smoke"
        prior = _read_file(root / "training.json")
        stamp = {key: job[key] for key in ("source_sha256", "revision", "protocol_sha256")}
        if prior and prior.get("status") == "passed" and all(prior.get(k) == v for k, v in stamp.items()):
            return prior
        root.mkdir(parents=True, exist_ok=True)
        progress.publish("model_load")
        task, trainer = _trainer(system, job["revision"])
        trainer.load_or_init()
        original = _adapter_digest(trainer)
        progress.publish("smoke_fixture")
        examples = verified_examples(task)
        progress.publish("sft_update")
        steps = trainer.train_sft_bridge(
            task,
            examples[:1],
            max_steps=1,
            learning_rate=0.00015,
            deadline=time.monotonic() + max(0, deadline - time.time() - 20),
        )
        digest = _adapter_digest(trainer)
        if steps != 1 or digest == original:
            raise RuntimeError("Smoke SFT did not change the LoRA weights")
        progress.publish("adapter_save")
        name = f"adapter-{job['attempt_id']}"
        trainer.save_adapter(root / name)
        result = {**stamp, "status": "passed", "adapter": name, "adapter_digest": digest, "updates": steps}
        write_json(root / "training.json", result)
        volume.commit()
        return result


@app.function(
    image=gpu_image, gpu="H100", cpu=H100_CPU, memory=24576, timeout=INFERENCE_TIMEOUT, volumes={"/data": volume}
)
def smoke_infer(run_id: str, system: str, job: dict) -> dict:
    from power_pcb.experiment_trace import write_json

    with WorkerProgress(run_id, job).track() as progress:
        root = _out(run_id) / "smoke"
        prior = _read_file(root / "inference.json")
        stamp = {key: job[key] for key in ("source_sha256", "revision", "protocol_sha256")}
        if prior and prior.get("status") == "passed" and all(prior.get(k) == v for k, v in stamp.items()):
            return prior
        trained = _read_file(root / "training.json")
        if not trained or any(trained.get(k) != v for k, v in stamp.items()):
            raise RuntimeError("Matching smoke adapter has not been published")
        progress.publish("model_load")
        trainer = _load_for_inference(system, job["revision"], root / trained["adapter"])
        if _adapter_digest(trainer) != trained["adapter_digest"]:
            raise RuntimeError("Smoke adapter changed after save and reload")
        probes = [
            [{"role": "user", "content": 'Reply only with the JSON object {"probe":1}.'}],
            [
                {
                    "role": "user",
                    "content": 'For this unrelated run check, reply only with the JSON object {"probe":2} and omit all extra text. The sole field must contain the integer 2.',
                }
            ],
        ]

        def parity(model_label: str) -> None:
            progress.publish("single_generation", model=model_label)
            single = [trainer.generate_batch([messages], max_new_tokens=32)[0] for messages in probes]
            progress.publish("batch_generation", model=model_label)
            batch = trainer.generate_batch(probes, max_new_tokens=32)
            if single != batch or trainer.tokenizer.padding_side != "left":
                raise RuntimeError(f"Single and batched {model_label} smoke outputs disagree or padding is not left")
            for index, completion in enumerate(batch, start=1):
                match = re.search(r"\{[^{}]+\}", completion)
                if not match or json.loads(match.group(0)) != {"probe": index}:
                    raise RuntimeError(f"{model_label} smoke output did not preserve the expected JSON")

        with trainer.model.disable_adapter():
            parity("base")
        parity("reloaded_adapter")
        result = {
            **stamp,
            "status": "passed",
            "adapter_digest": trained["adapter_digest"],
            "single_batch_parity": True,
            "padding_side": "left",
            "gpu": "H100",
            "attention": "sdpa",
        }
        write_json(root / "inference.json", result)
        volume.commit()
        return result


@app.function(image=gpu_image, gpu="A100", cpu=4, memory=24576, timeout=TRAIN_TIMEOUT, volumes={"/data": volume})
def train(run_id: str, system: str, dataset: str, deadline: float, job: dict) -> dict:
    from random import Random

    from power_pcb.experiment_trace import write_json

    with WorkerProgress(run_id, job).track() as progress:
        root = _out(run_id)
        if job["revision"]:
            _check_smoke(root, job)
        if time.time() >= deadline - 60:
            raise TimeoutError("SFT deadline is too close to load the model")
        out = root / "sft"
        dataset_hash = sha256(dataset.encode()).hexdigest()
        existing = _read_file(out / "training.json")
        if existing and existing.get("status") == "completed" and existing["dataset_sha256"] == dataset_hash:
            if existing.get("source_sha256") == job["source_sha256"] and existing.get("revision") == job["revision"]:
                return existing
        out.mkdir(parents=True, exist_ok=False)
        rows = [json.loads(line) for line in dataset.splitlines() if line.strip()]
        if len(rows) < 2 or len({r["id"] for r in rows}) != len(rows):
            raise ValueError("Use one independently verified example per training specification")
        started = time.monotonic()
        progress.publish("model_load")
        import torch

        task, trainer = _trainer(system, job["revision"])
        trainer.load_or_init()
        base_hash = _adapter_digest(trainer)
        rng = Random(42)
        first, second = rows.copy(), rows.copy()
        rng.shuffle(first)
        rng.shuffle(second)
        training_rows = first + second
        schedule = {len(first): "epoch-1", len(training_rows): "epoch-2"}
        checkpoints = []
        updates = 0

        def write_stats(status: str) -> dict:
            result = {
                "unique_specifications": len(rows),
                "optimizer_updates": updates,
                "dataset_sha256": dataset_hash,
                "source_sha256": job["source_sha256"],
                "revision": job["revision"],
                "base_lora_digest": base_hash,
                "checkpoints": checkpoints,
                "status": status,
                "learning_rate": 0.00015,
                "epochs_target": 2,
                "worker_seconds": time.monotonic() - started,
                "sft_seconds": time.monotonic() - train_started,
                "gpu": torch.cuda.get_device_name(0),
            }
            write_json(out / "training.json", result)
            volume.commit()
            return result

        def save_checkpoint(name: str) -> None:
            progress.publish("adapter_save", optimizer_updates=updates)
            trainer.save_adapter(out / name)
            checkpoints.append({"name": name, "updates": updates, "adapter_digest": _adapter_digest(trainer)})
            write_stats("running")
            progress.publish("sft_update", optimizer_updates=updates)

        def updated(step: int) -> None:
            nonlocal updates
            updates = step
            if step in schedule:
                save_checkpoint(schedule[step])
            elif step % 5 == 0:
                progress.publish("sft_update", optimizer_updates=step)

        monotonic_deadline = time.monotonic() + max(0, deadline - time.time() - 20)
        train_started = time.monotonic()
        progress.publish("sft_update", optimizer_updates=updates)
        trainer.train_sft_bridge(
            task,
            training_rows,
            max_steps=len(training_rows),
            learning_rate=0.00015,
            deadline=monotonic_deadline,
            on_update=updated,
        )
        if not updates:
            write_stats("failed")
            raise RuntimeError("SFT finished without any optimizer update")
        if not checkpoints or checkpoints[-1]["updates"] != updates:
            save_checkpoint("partial")
        return write_stats("completed")


def _messages(system: str, spec_data: dict, strict: bool) -> list[dict]:
    from power_pcb.benchmarks import format_spec_prompt
    from power_pcb.schema import PowerSpec

    spec = PowerSpec.from_dict(spec_data)
    if strict:
        from power_pcb.one_shot.protocol import format_one_shot_prompt

        prompt = format_one_shot_prompt(spec)
    else:
        prompt = format_spec_prompt(spec)
    return [{"role": "system", "content": system}, {"role": "user", "content": prompt}]


@app.function(
    image=gpu_image, gpu="H100", cpu=H100_CPU, memory=24576, timeout=INFERENCE_TIMEOUT, volumes={"/data": volume}
)
def generate(
    run_id: str,
    system: str,
    stage: str,
    specs: list[dict],
    adapter_name: str,
    expected_digest: str,
    deadline: float,
    shard: int,
    job: dict,
) -> dict:
    with WorkerProgress(run_id, job).track() as progress:
        root = _out(run_id)
        if job["revision"]:
            _check_smoke(root, job)
        target = root / stage / (adapter_name or "gemma-base")
        if shard >= 0:
            target /= f"part-{shard}"
        identity = {key: job[key] for key in ("revision", "source_sha256", "protocol_sha256")}
        store = AnswerStore(target, specs, {**identity, "adapter_digest": expected_digest or None})
        pending = [spec for spec in specs if spec["spec_id"] not in store.receipts]
        if not pending:
            return {"saved": len(store.answers), "unstarted": 0, "target": str(target)}
        if time.time() >= deadline - 60:
            raise TimeoutError("Generation deadline is too close to load the model")
        adapter = root / "sft" / adapter_name if adapter_name else None
        progress.publish("model_load")
        trainer = _load_for_inference(system, job["revision"], adapter)
        restored = _adapter_digest(trainer) if adapter else None
        if expected_digest and restored != expected_digest:
            raise RuntimeError(f"Restored LoRA tensors do not match the saved checkpoint {adapter_name}")
        last_seconds = 30.0
        for spec in pending:
            if time.time() + last_seconds + 8 >= deadline:
                raise TimeoutError("Insufficient time to generate the next unstarted case")
            spec_id = spec["spec_id"]
            messages = _messages(system, spec, strict=bool(job["revision"]))
            progress.publish("generation", case_id=spec_id)
            store.begin(spec_id)
            started = time.monotonic()
            with nullcontext() if adapter else trainer.model.disable_adapter():
                generated = trainer.generate_batch([messages], temperature=0.0, max_new_tokens=2048)
            if len(generated) != 1:
                raise RuntimeError("Expected one completion for the started case")
            last_seconds = time.monotonic() - started
            store.finish({"id": spec_id, "completion": generated[0]})
            progress.publish("answer_saved", case_id=spec_id, generation_seconds=last_seconds)
        return {
            "saved": len(store.answers),
            "unstarted": len(specs) - len(store.receipts),
            "target": str(target),
            "restored_digest": restored,
        }


def _existing_teacher_usage(ledger: Path) -> tuple[int, str, str]:
    from decimal import Decimal

    reserved = {}
    charged = {}
    if ledger.is_file():
        for line in ledger.read_text().splitlines():
            item = json.loads(line)
            if "reserved_usd" in item:
                reserved[item["call"]] = Decimal(item["reserved_usd"])
            if "cost_usd" in item:
                charged[item["call"]] = Decimal(item["cost_usd"])
    calls = max(reserved.keys() | charged.keys(), default=0)
    if any(call in reserved and cost > reserved[call] for call, cost in charged.items()):
        # The teacher closes admission on a charge above its per-call bound.
        calls = 27
    return (
        calls,
        str(sum(charged.values(), Decimal(0))),
        str(sum((cost for call, cost in reserved.items() if call not in charged), Decimal(0))),
    )


@app.function(image=cpu_image, cpu=2, memory=1024, timeout=FRONTIER_TIMEOUT, secrets=secrets, volumes={"/data": volume})
def frontier(run_id: str, system: str, specs: list[dict], deadline: float, job: dict) -> dict:
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from decimal import Decimal

    from power_pcb.experiment_budget import BudgetedTeacher
    from power_pcb.one_shot.protocol import FRONTIER_MODEL

    with WorkerProgress(run_id, job).track() as progress:
        target = _out(run_id) / "sealed" / "fixed-frontier"
        ledger = target / "usage.jsonl"
        previous_calls, previous_spent, previous_reserved = _existing_teacher_usage(ledger)
        identity = {key: job[key] for key in ("source_sha256", "protocol_sha256")}
        store = AnswerStore(
            target, specs, identity, cost_usd=previous_spent, unreconciled_reserved_usd=previous_reserved
        )
        pending = [spec for spec in specs if spec["spec_id"] not in store.receipts]
        if pending and deadline - time.time() < 80:
            raise TimeoutError("Insufficient time to dispatch Frontier one-shot conditions")
        teacher = BudgetedTeacher(
            "https://openrouter.ai/api/v1",
            FRONTIER_MODEL,
            os.environ["OPENROUTER_API_KEY"],
            timeout=75,
            openrouter_distillation_provider="primeintellect",
            limit=Decimal("0.150"),
            ledger=ledger,
        )
        teacher.calls, teacher.spent, teacher.reserved = (
            previous_calls,
            Decimal(previous_spent),
            Decimal(previous_reserved),
        )

        def answer(spec_id: str, messages: list[dict]) -> dict:
            try:
                completion, _ = teacher._complete(messages)
                return {"id": spec_id, "completion": completion}
            except (ValueError, RuntimeError, IndexError, KeyError, TypeError) as exc:
                error = "No completion text" if str(exc) == "No completion text" else type(exc).__name__
                return {"id": spec_id, "completion": None, "error": error}

        if pending:
            progress.publish("generation", cases=len(pending))
            with ThreadPoolExecutor(max_workers=12) as pool:
                futures = []
                for spec in pending:
                    if deadline - time.time() < 76:
                        break
                    messages = _messages(system, spec, strict=bool(job["revision"]))
                    store.begin(spec["spec_id"])
                    futures.append(pool.submit(answer, spec["spec_id"], messages))
                for future in as_completed(futures):
                    store.finish(
                        future.result(), cost_usd=str(teacher.spent), unreconciled_reserved_usd=str(teacher.reserved)
                    )
            progress.publish(
                "answers_saved",
                cases=len(store.answers),
                cost_usd=str(teacher.spent),
                unreconciled_reserved_usd=str(teacher.reserved),
            )
        unstarted = len(specs) - len(store.receipts)
        if unstarted:
            raise TimeoutError("Insufficient time to dispatch remaining Frontier cases")
        return {"attempted": len(store.receipts), "expected": len(specs), "target": str(target)}


def _cases_for_shard(specs: list[dict], shard: int, manifest: dict, *, final: bool) -> list[dict]:
    if shard < 0:
        raise ValueError("Gemma generation requires a shard index")
    if final and manifest.get("final_shards") is not None:
        shards = manifest["final_shards"]
        expected = {spec["spec_id"] for spec in specs}
        ids = [key for group in shards for key in group]
        if any(not 0 < len(group) <= 4 for group in shards) or len(ids) != len(expected) or set(ids) != expected:
            raise ValueError("Frozen final shards must cover every case once")
        if shard >= len(shards):
            raise ValueError("Invalid final evaluation shard")
        lookup = {spec["spec_id"]: spec for spec in specs}
        return [lookup[key] for key in shards[shard]]
    if shard >= (len(specs) + 3) // 4:
        raise ValueError("Invalid evaluation shard")
    return specs[shard * 4 : (shard + 1) * 4]


def _remaining(deadline: float, cap: int) -> int:
    seconds = min(cap, int(deadline - time.time()))
    if seconds < 1:
        raise TimeoutError("Worker deadline has passed")
    return seconds


def _frozen_cases(root: Path, name: str, expected: str) -> list[dict]:
    raw = (root / name).read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Frozen specifications have changed: {name}")
    return json.loads(raw)


def make_call(
    run_id: str,
    mode: str,
    protocol: str,
    deadline: float,
    adapter: str = "",
    digest: str = "",
    dataset: str = "",
    selection: str = "",
    shard: int = -1,
    attempt_id: str = "",
) -> tuple[modal.Function, tuple]:
    import sys
    from datetime import datetime

    sys.path.insert(0, str(ROOT / "src"))
    from power_pcb.benchmarks import get_audit_specs, get_holdout_specs
    from power_pcb.one_shot.protocol import BASE_MODEL

    slug = r"[a-z0-9][a-z0-9-]*"
    attempt_id = attempt_id or uuid4().hex
    if not re.fullmatch(slug, run_id) or not re.fullmatch(slug, attempt_id) or time.time() >= deadline:
        raise ValueError("Invalid run or attempt ID, or expired job deadline")
    if adapter and not re.fullmatch(slug, adapter):
        raise ValueError("Invalid adapter name")
    if bool(adapter) != bool(digest) or digest and not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("An adapter requires its exact SHA-256 digest")
    root = Path(protocol)
    if (window := _read_file(root / "execution-window.json")) is not None:
        cutoff = window["launch_cutoff"].replace("Z", "+00:00")
        if time.time() >= datetime.fromisoformat(cutoff).timestamp():
            raise TimeoutError("The run's submission cutoff has passed")
        report_deadline = window["report_deadline"].replace("Z", "+00:00")
        if deadline > datetime.fromisoformat(report_deadline).timestamp():
            raise ValueError("A worker deadline may not exceed the report deadline")
    manifest_bytes = (root / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    system = (root / "system-prompt.txt").read_text()
    if sha256(system.encode()).hexdigest() != manifest["system_prompt_sha256"]:
        raise ValueError("Frozen system prompt has changed")
    strict = manifest.get("protocol_version", 1) >= 2
    revision = manifest["base_and_sft"].get("revision")
    if strict:
        if manifest["base_and_sft"]["model"] != BASE_MODEL or (
            not isinstance(revision, str) or not re.fullmatch(r"[a-f0-9]{40}", revision)
        ):
            raise ValueError("Strict protocol requires the declared Gemma model and an exact revision")
        hashes = {
            **manifest["source_sha256"],
            **manifest["verifier_sha256"],
            "src/power_pcb/one_shot/protocol.py": manifest["protocol_sha256"],
        }
        for filename, expected in hashes.items():
            if sha256((ROOT / filename).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Frozen source has changed: {filename}")
    base_job = {
        "attempt_id": attempt_id,
        "source_sha256": _source_digest(),
        "revision": revision,
        "protocol_sha256": sha256(manifest_bytes).hexdigest(),
        "deadline": deadline,
    }

    def job(key: str, gpu: str | None, cpu: int) -> dict:
        return {**base_job, "key": key, "gpu": gpu, "cpu": cpu}

    if mode in {"smoke-train", "smoke-infer"}:
        if not strict:
            raise ValueError("Smoke requires a strict protocol with a model pinned to a revision")
        if mode == "smoke-train":
            return smoke_train.with_options(timeout=_remaining(deadline, TRAIN_TIMEOUT)), (
                run_id,
                system,
                deadline,
                job(mode, "A100", 4),
            )
        return smoke_infer.with_options(timeout=_remaining(deadline, INFERENCE_TIMEOUT)), (
            run_id,
            system,
            job(mode, "H100", H100_CPU),
        )
    if mode == "train":
        return train.with_options(timeout=_remaining(deadline, TRAIN_TIMEOUT)), (
            run_id,
            system,
            Path(dataset).read_text(),
            deadline,
            job("train", "A100", 4),
        )
    if mode == "dev":
        if strict:
            specs = _frozen_cases(root, "development-specs.json", manifest["development_specs_sha256"])
        else:
            specs = [s.to_dict() for s in get_holdout_specs() + get_audit_specs()]
        stage = "development"
    elif mode in {"base-final", "frontier-final", "sft-final"}:
        specs = _frozen_cases(root, "sealed-final-specs.json", manifest["sealed_specs_sha256"])
        stage = "sealed"
        if strict and (manifest["case_count"] != len(specs) or manifest["feasibility"]["verified"] != len(specs)):
            raise ValueError("Strict final set requires a verified passing witness for every case")
    else:
        raise ValueError(f"Unknown mode: {mode}")
    if mode == "sft-final" or strict and stage == "sealed":
        locked = _read_file(Path(selection) if selection else root / "adapter-selection.json")
        if not locked or not re.fullmatch(r"[a-f0-9]{64}", locked.get("digest", "")):
            raise ValueError("Final generation requires a locked development adapter selection")
        if mode == "sft-final" and (adapter, digest) != (locked["adapter"], locked["digest"]):
            raise ValueError("SFT final arguments must match the locked development choice")
    if mode == "frontier-final":
        if shard != -1 or adapter:
            raise ValueError("Frontier uses one worker with no adapter")
        if not secrets:
            raise ValueError("Missing external OpenRouter credentials")
        return frontier.with_options(timeout=_remaining(deadline, FRONTIER_TIMEOUT)), (
            run_id,
            system,
            specs,
            deadline,
            job("frontier-final", None, 2),
        )
    if mode == "base-final" and adapter:
        raise ValueError("Base final generation does not use a fitted adapter")
    if not strict and mode == "base-final" and shard >= 0:
        receipt = _read_file(Path(selection)) if selection else None
        if not receipt or shard not in receipt["known_unattempted_shards"]:
            raise ValueError("Legacy base shards require a receipt for cases never attempted")
    if strict or shard >= 0:
        specs = _cases_for_shard(specs, shard, manifest, final=stage == "sealed")
    key = f"dev-{adapter or 'gemma-base'}" if mode == "dev" else mode
    if shard >= 0:
        key += f"-part-{shard}"
    return generate.with_options(timeout=_remaining(deadline, INFERENCE_TIMEOUT)), (
        run_id,
        system,
        stage,
        specs,
        adapter,
        digest,
        deadline,
        shard,
        job(key, "H100", H100_CPU),
    )


@app.local_entrypoint()
def main(
    run_id: str,
    mode: str,
    protocol: str,
    deadline: float,
    adapter: str = "",
    digest: str = "",
    dataset: str = "",
    selection: str = "",
    shard: int = -1,
    attempt_id: str = "",
) -> None:
    modes = ("smoke-train", "smoke-infer") if mode == "smoke" else (mode,)
    attempt_id = attempt_id or uuid4().hex
    for step in modes:
        function, args = make_call(
            run_id, step, protocol, deadline, adapter, digest, dataset, selection, shard, attempt_id
        )
        print(json.dumps(function.remote(*args)), flush=True)
