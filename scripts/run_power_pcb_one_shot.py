"""Run and resume a sealed PowerPCB experiment with durable Modal call receipts."""

from __future__ import annotations

import argparse
import fcntl
import json
import re
import resource
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from shutil import copy2
from uuid import uuid4

from power_pcb.experiment_trace import write_json
from power_pcb.one_shot import results

REPO = Path(__file__).resolve().parents[1]
ACTIVE = {"submitted", "running"}
RETRYABLE = {"failed", "timed_out"}


@dataclass(frozen=True)
class Job:
    mode: str
    shard: int = -1
    adapter: str = ""
    digest: str = ""

    @property
    def key(self) -> str:
        name = self.mode
        if name == "dev":
            name += f"-{self.adapter or 'gemma-base'}"
        if self.shard >= 0:
            name += f"-part-{self.shard}"
        return name


def utc(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def check_sources(root: Path, manifest: dict) -> None:
    protocol = REPO / "src/power_pcb/one_shot/protocol.py"
    if sha256(protocol.read_bytes()).hexdigest() != manifest["protocol_sha256"]:
        raise RuntimeError("Run protocol changed since sealing")
    prompt = (root / "system-prompt.txt").read_bytes()
    if sha256(prompt).hexdigest() != manifest["system_prompt_sha256"]:
        raise RuntimeError("Run system prompt changed since sealing")
    results.development_specs_from_manifest(root, manifest)
    specs = results.specs_from_seal(root, manifest)
    ids = [name for shard in manifest["final_shards"] for name in shard]
    if len(ids) != len(set(ids)) or set(ids) != {spec.spec_id for spec in specs}:
        raise RuntimeError("Final shards must cover every frozen case exactly once")
    if manifest["feasibility"]["verified"] != len(specs) or manifest["case_count"] != len(specs):
        raise RuntimeError("Every final case needs a verified feasibility witness")


class Run:
    def __init__(self, root: Path, run_id: str, minutes: float, app, make_call, modal) -> None:
        self.root = root
        self.run_id = run_id
        self.app = app
        self.make_call = make_call
        self.modal = modal
        self.receipts = root / "calls"
        self.receipts.mkdir(exist_ok=True)
        self.window_path = root / "execution-window.json"
        self.plan_path = root / "job-plan.json"
        self.plan = read_json(self.plan_path) if self.plan_path.exists() else {}
        if self.window_path.exists():
            self.window = read_json(self.window_path)
            if self.window["run_id"] != run_id:
                raise RuntimeError("The saved window belongs to a different run ID")
        else:
            start = time.time()
            end = start + minutes * 60
            self.window = {
                "run_id": run_id,
                "started": utc(start),
                "launch_cutoff": utc(end - 180),
                "report_deadline": utc(end),
            }
            write_json(self.window_path, self.window)
        self.cutoff = datetime.fromisoformat(self.window["launch_cutoff"]).timestamp()
        self.deadline = datetime.fromisoformat(self.window["report_deadline"]).timestamp()
        self.announced = 0.0
        self.last_report = None
        self.remote_calls = {}

    def records(self) -> list[dict]:
        return [read_json(path) for path in sorted(self.receipts.glob("*.json"))]

    def refresh(self) -> None:
        def poll(row: dict):
            call_id = row["call_id"]
            try:
                call = self.remote_calls.get(call_id) or self.modal.FunctionCall.from_id(call_id)
                outcome = call.get(timeout=0)
            except self.modal.exception.FunctionTimeoutError as exc:
                return row | {"status": "timed_out", "error": str(exc)}
            except self.modal.exception.TimeoutError:
                return row
            except TimeoutError as exc:
                return row | {"status": "timed_out", "error": str(exc)}
            except Exception as exc:
                # An observer-side network error cannot justify a second generation.
                if type(exc).__module__.startswith(("grpc", "httpx", "aiohttp")) or type(exc).__name__ in {
                    "ConnectionError",
                    "DeadlineExceeded",
                    "ServiceUnavailable",
                    "InternalFailure",
                    "ClientClosed",
                    "InternalError",
                    "GRPCError",
                    "StreamTerminatedError",
                    "ServiceError",
                    "OutputExpiredError",
                    "AuthError",
                    "PermissionDeniedError",
                }:
                    return row
                return row | {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            return row | {"status": "completed", "result": outcome}

        rows = [row for row in self.records() if row["status"] in ACTIVE and row.get("call_id")]
        with ThreadPoolExecutor(max_workers=12) as pool:
            for before, after in zip(rows, pool.map(poll, rows), strict=True):
                if before != after:
                    write_json(self.receipts / f"{after['attempt_id']}.json", after | {"finished_at": utc(time.time())})

    def status(self, phase: str, *, force: bool = False) -> None:
        records = self.records()
        counts = dict(Counter(row["status"] for row in records))
        notice = (phase, counts)
        now = time.time()
        if force or notice != self.last_report or now - self.announced >= 120:
            submitted = {row["key"] for row in records}
            snapshot = {
                "run_id": self.run_id,
                "phase": phase,
                "calls": counts,
                "updated_at": utc(now),
                "unsubmitted": sorted(set(self.plan) - submitted),
                "started": self.window["started"],
                "report_deadline": self.window["report_deadline"],
            }
            write_json(self.root / "run-status.json", snapshot)
            print(json.dumps(snapshot, ensure_ascii=False), flush=True)
            self.announced = now
            self.last_report = notice

    def submit(self, job: Job) -> None:
        if time.time() >= self.cutoff:
            return
        attempt = f"{job.key}-{uuid4().hex[:12]}"
        receipt = self.receipts / f"{attempt}.json"
        issued = {
            "attempt_id": attempt,
            "job": asdict(job),
            "key": job.key,
            "queued_at": utc(time.time()),
            "app_id": self.app.app_id,
        }
        function, args = self.make_call(
            self.run_id,
            job.mode,
            str(self.root),
            int(self.deadline - 30),
            shard=job.shard,
            adapter=job.adapter,
            digest=job.digest,
            selection=str(self.root / "adapter-selection.json"),
            dataset=str(self.root / "sft-training.jsonl"),
            attempt_id=attempt,
        )
        write_json(receipt, issued | {"status": "submitting"})
        try:
            call = function.spawn(*args)
        except Exception as exc:
            # Spawn can fail after acceptance. Preserve the receipt and never blindly relaunch.
            write_json(receipt, issued | {"status": "submission_unconfirmed", "error": f"{type(exc).__name__}: {exc}"})
            return
        self.remote_calls[call.object_id] = call
        write_json(receipt, issued | {"status": "submitted", "call_id": call.object_id})

    def jobs(self, jobs: list[Job], phase: str, *, v2_retry: bool = False) -> bool:
        keys = {job.key for job in jobs}
        self.plan.update({job.key: asdict(job) for job in jobs})
        write_json(self.plan_path, self.plan)
        while time.time() < self.deadline - 25:
            self.refresh()
            rows = self.records()
            for job in jobs:
                attempts = [row for row in rows if row["key"] == job.key]
                if not attempts or (
                    v2_retry
                    and job.mode in {"dev", "base-final", "sft-final", "frontier-final"}
                    and len(attempts) == 1
                    and attempts[0]["status"] in RETRYABLE
                ):
                    self.submit(job)
            rows = [row for row in self.records() if row["key"] in keys]
            self.status(phase)
            if not any(row["status"] in ACTIVE for row in rows):
                return {row["key"] for row in rows if row["status"] == "completed"} == keys
            time.sleep(min(2, max(0, self.deadline - 25 - time.time())))
        return False

    def resource_report(self, billing: Path | None) -> dict:
        def inspect(row: dict) -> dict:
            try:
                telemetry = results._get(self.run_id, f"telemetry/{row['key']}/{row['attempt_id']}.json")
            except (OSError, RuntimeError, self.modal.exception.Error):
                telemetry = None
            return row | {"telemetry": telemetry}

        with ThreadPoolExecutor(max_workers=10) as pool:
            workers = list(pool.map(inspect, self.records()))
        seconds = {"gpu_by_type": {}, "cpu_core_seconds": 0.0}
        unmeasured = []
        for row in workers:
            telemetry = row["telemetry"]
            if not telemetry or "worker_seconds" not in telemetry:
                unmeasured.append(row["attempt_id"])
                continue
            duration = telemetry["worker_seconds"]
            seconds["cpu_core_seconds"] += duration * telemetry["cpu"]
            if gpu := telemetry.get("gpu"):
                seconds["gpu_by_type"][gpu] = seconds["gpu_by_type"].get(gpu, 0) + duration
            if telemetry["status"] == "running":
                unmeasured.append(row["attempt_id"])
        # Usage does not contain model answers and can be read while the seal is closed.
        usage = b""
        usage_available = True
        if any(row["key"] == "frontier-final" for row in workers):
            try:
                usage = results._read_volume(self.run_id, "sealed/fixed-frontier/usage.jsonl")
                usage_available = usage is not None
            except (OSError, self.modal.exception.Error):
                usage_available = False
        usage = usage or b""
        api_rows = [json.loads(line) for line in usage.splitlines()]
        charges = sum((Decimal(row["cost_usd"]) for row in api_rows if "cost_usd" in row), Decimal(0))
        unresolved = {row["call"] for row in api_rows if "reserved_usd" in row} - {
            row["call"] for row in api_rows if "cost_usd" in row
        }
        local = resource.getrusage(resource.RUSAGE_CHILDREN)
        report = {
            "wall_seconds": round(time.time() - datetime.fromisoformat(self.window["started"]).timestamp(), 3),
            "measured_resources": seconds,
            "attempts_without_terminal_measurement": unmeasured,
            "local_child_cpu_seconds_this_coordinator": round(local.ru_utime + local.ru_stime, 3),
            "attempts": workers,
            "openrouter_response_charges_usd": str(charges) if usage_available else None,
            "openrouter_unreconciled_requests": len(unresolved) if usage_available else None,
            "modal_billing": read_json(billing) if billing else None,
        }
        write_json(self.root / "resource-summary.json", report)
        return report


def prepare_training(root: Path, training_roots: list[Path]) -> dict:
    lock = root / "sft-training.jsonl"
    record = root / "training-selection.json"
    if lock.is_file() and record.is_file():
        metadata = read_json(record)
        if metadata["hash"] != sha256(lock.read_bytes()).hexdigest():
            raise RuntimeError("The frozen training dataset changed")
        return metadata

    target = root / "train-placement"
    if not (target / "search-completed.json").exists():
        staging = root / f".train-placement-{uuid4().hex}"
        subprocess.run(
            [
                sys.executable,
                str(REPO / "scripts/power_pcb_find_designs.py"),
                "--phase",
                "placement",
                "--protocol",
                str(root),
                "--out",
                str(staging),
                "--attempts",
                "400",
                "--seconds",
                "8",
            ],
            cwd=REPO,
            check=True,
            timeout=180,
        )
        write_json(staging / "search-completed.json", {"completed_at": utc(time.time())})
        staging.rename(target)
    return results.prepare(root, restrict_to_recorded=True, training_roots=tuple(training_roots))


def snapshot_sources(root: Path, manifest: dict) -> None:
    destination = root / "verifier-source"
    hashes = (
        manifest["source_sha256"]
        | manifest["verifier_sha256"]
        | {
            "src/power_pcb/one_shot/protocol.py": manifest["protocol_sha256"],
        }
    )
    for name, digest in hashes.items():
        path = destination / name
        if path.exists():
            if sha256(path.read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"The archived source changed: {name}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        copy2(REPO / name, path)
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"The run source changed while being archived: {name}")


def report_final(root: Path, run_id: str) -> dict:
    summary = results.final(root, run_id)
    print(
        json.dumps({"run_id": run_id, "models": summary["models"], "paired_gemma": summary["paired_gemma"]}), flush=True
    )
    return summary


def run_experiment(run: Run, manifest: dict, training_roots: list[Path]) -> str:
    root, run_id = run.root, run.run_id
    n_dev = len(results.development_specs_from_manifest(root, manifest))
    dev_shards = range((n_dev + 3) // 4)
    with ThreadPoolExecutor(max_workers=1) as pool:
        training = pool.submit(prepare_training, root, training_roots)
        if not run.jobs([Job("smoke-train")], "gpu_training_preflight"):
            return "training_preflight_incomplete"
        if not run.jobs([Job("smoke-infer")], "gpu_inference_preflight"):
            return "inference_preflight_incomplete"
        training.result(timeout=max(0, run.deadline - 30 - time.time()))

    # Base-model development and SFT are independent at this point.
    base_dev = [Job("dev", shard) for shard in dev_shards]
    run.jobs([Job("train"), *base_dev], "training_and_base_development", v2_retry=True)
    training_record = results._get(run_id, "sft/training.json")
    if not training_record or not training_record["checkpoints"]:
        return "training_incomplete"
    if any(row["key"].startswith("dev-") for row in run.records()):
        results.development(root, run_id, "gemma-base")
    dev = []
    for checkpoint in training_record["checkpoints"]:
        dev.extend(Job("dev", shard, checkpoint["name"], checkpoint["adapter_digest"]) for shard in dev_shards)
    run.jobs(dev, "adapter_development", v2_retry=True)
    for checkpoint in training_record["checkpoints"]:
        results.development(root, run_id, checkpoint["name"])
    try:
        choice = results.choose(root, run_id)
    except RuntimeError as exc:
        if str(exc) == "No SFT adapter passed reload and scored all development specifications":
            return "adapter_selection_incomplete"
        raise
    with ThreadPoolExecutor(max_workers=1) as pool:
        ablation = pool.submit(
            subprocess.run,
            [
                sys.executable,
                str(REPO / "scripts/power_pcb_placement_ablation.py"),
                "--root",
                str(root),
                "--model",
                choice["adapter"],
                "--attempts",
                "150",
                "--seconds",
                "3",
            ],
            cwd=REPO,
            timeout=max(1, run.deadline - time.time()),
        )
        shards = range(len(manifest["final_shards"]))
        finals = [
            Job("frontier-final"),
            *(Job("base-final", index) for index in shards),
            *(Job("sft-final", index, choice["adapter"], choice["digest"]) for index in shards),
        ]
        run.jobs(finals, "sealed_final_inference", v2_retry=True)
        summary = report_final(root, run_id)
        try:
            ablation_done = ablation.result().returncode == 0
        except subprocess.TimeoutExpired:
            ablation_done = False
    if not summary["fully_paired"]:
        return "final_evaluation_incomplete"
    return "completed" if ablation_done else "placement_ablation_incomplete"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run-id")
    parser.add_argument("--minutes", type=float, default=45)
    parser.add_argument("--training-root", type=Path, action="append", default=[])
    parser.add_argument("--billing-json", type=Path, help="Optional actual Modal billing export for this run")
    parser.add_argument("--check", action="store_true", help="Validate the seal and source locally")
    args = parser.parse_args()
    root = args.root.resolve()
    run_id = args.run_id or root.name
    if not re.fullmatch(r"[a-z0-9-]+", run_id) or not 5 <= args.minutes <= 180:
        parser.error("Use a lowercase run ID and a run window between 5 and 180 minutes")
    manifest = results.frozen_manifest(root)
    if not results.uses_strict_protocol(manifest):
        parser.error("Seal a new experiment before running the coordinator")
    check_sources(root, manifest)
    if args.check:
        print(json.dumps({"status": "verified", "run_id": run_id, "final_cases": manifest["case_count"]}))
        return

    import modal
    from modal_power_pcb_one_shot import app, make_call, secrets

    if not secrets:
        parser.error("Configure the OpenRouter Modal Secret or set OPENROUTER_API_KEY in the launch environment")

    with (root / ".coordinator.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run = Run(root, run_id, args.minutes, app, make_call, modal)
        snapshot_sources(root, manifest)
        state = "coordinator_interrupted"
        try:
            previous = root / "run-status.json"
            if previous.exists() and read_json(previous)["phase"] == "completed":
                state = "completed"
            elif time.time() >= run.deadline:
                run.refresh()
                state = "report_deadline_elapsed"
                selection = root / "adapter-selection.json"
                if selection.exists() and any(key.startswith("base-final") for key in run.plan):
                    summary = report_final(root, run_id)
                    adapter = read_json(selection)["adapter"]
                    if summary["fully_paired"]:
                        ablation = root / "placement-ablation" / adapter / "summary.json"
                        state = "completed" if ablation.is_file() else "placement_ablation_incomplete"
            else:
                with modal.enable_output(), app.run(detach=True):
                    state = run_experiment(run, manifest, [source.resolve() for source in args.training_root])
        finally:
            run.status(state, force=True)
            run.resource_report(args.billing_json)
        if state != "completed":
            raise SystemExit(state)


if __name__ == "__main__":
    main()
