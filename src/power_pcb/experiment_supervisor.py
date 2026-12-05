"""Supervise PowerPCB workers, persist deadlines, and compare equivalent runs."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path

from power_pcb.experiment_trace import write_json


def read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def _terminate(child: subprocess.Popen) -> None:
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    child.wait(timeout=5)


def _watch(child, trace_path: Path, deadlines: dict, *, fallback=False, progress=None) -> dict:
    last_progress = float("-inf")
    while child.poll() is None:
        now = time.monotonic()
        trace = read_json(trace_path)
        phases = {p["name"]: p["started"] for p in trace.get("phases", [])}
        first_grpo = trace.get("first_grpo_started")
        phase = next(reversed(phases), "process_startup")
        exceeded = None
        if now >= deadlines["total"]:
            exceeded = "total_gpu_budget"
        elif not fallback and now >= deadlines["training"] and "evaluation" not in phases:
            exceeded = "training_budget"
        elif "sft" in phases and now >= phases["sft"] + deadlines["sft"]:
            exceeded = "sft_budget"
        elif (
            first_grpo is not None
            and "grpo" in phases
            and not trace["grpo_updates"]
            and now >= first_grpo + deadlines["first_grpo"]
        ):
            exceeded = "first_grpo_update_timeout"
        status = {"phase": phase, "started": phases.get(phase), "at": now, "at_unix": time.time()}
        if exceeded:
            print(f"[power-pcb] stopping {phase}: {exceeded}", flush=True)
            _terminate(child)
            return status | {"reason": exceeded, "status": "timed_out"}
        if progress is not None and now - last_progress >= 15:
            progress(
                status
                | {
                    "status": "running",
                    "updates": {
                        "sft": trace.get("sft_updates", 0),
                        "grpo": trace.get("grpo_updates", 0),
                    },
                    "phase_transition_at_unix": trace.get("last_transition_at_unix"),
                }
            )
            last_progress = now
        time.sleep(0.25)
    trace = read_json(trace_path)
    completed = child.returncode == 0
    return {
        "reason": "completed" if completed else "worker_failed",
        "exit_code": child.returncode,
        "status": "completed" if completed else "failed",
        "phase": next(
            (phase["name"] for phase in reversed(trace.get("phases", []))),
            None,
        ),
        "at": time.monotonic(),
        "at_unix": time.time(),
        "error_type": trace.get("error_type"),
    }


def usage_report(path: Path) -> dict:
    rows = []
    malformed = 0
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                malformed += 1
    billed = {row["call"]: row for row in rows if "cost_usd" in row}
    started = {row["call"]: row for row in rows if "reserved_usd" in row}
    outstanding = started.keys() - billed.keys()
    cost = sum((Decimal(row["cost_usd"]) for row in billed.values()), Decimal(0))
    reserve = sum((Decimal(started[call]["reserved_usd"]) for call in outstanding), Decimal(0))
    return {
        "known_cost_usd": str(cost),
        "requests_started": len(started),
        "requests_billed": len(billed),
        "unreconciled_calls": sorted(outstanding),
        "unreconciled_reserved_usd": str(reserve),
        "malformed_ledger_records": malformed,
        "provider_request_ids": [row.get("id") for row in billed.values()],
    }


def _phase_seconds(trace, end: float, name: str) -> float:
    finished = trace.get("seconds", {}).get(name, 0.0)
    active = next((p["started"] for p in trace.get("phases", []) if p["name"] == name), end)
    return finished + max(0.0, end - active)


def _phase_summary(trace, end: float) -> dict:
    names = set(trace.get("seconds", {})) | {phase["name"] for phase in trace.get("phases", [])}
    return {name: round(_phase_seconds(trace, end, name), 3) for name in sorted(names)}


def run_experiment(
    run_dir: Path,
    baseline_dir: Path | None,
    *,
    gpu_seconds: int,
    evaluation_seconds: int,
    api_limit: Decimal,
    first_grpo_seconds: int,
    started: float,
    rollout_limit: int = 56,
    arm: str = "historical",
    model_revision: str = "",
    provenance: str = "",
    gpu_name: str = "",
    checkpoint: Callable[[], None] | None = None,
) -> dict:
    baseline = read_json(baseline_dir / "state.json") if baseline_dir is not None else {}
    if baseline_dir is not None and (not baseline or "baseline_score" not in baseline):
        raise ValueError("The referenced Modal baseline has no saved Holdout scores")
    run_dir.mkdir(parents=True, exist_ok=True)
    caps = {
        "gpu_seconds": gpu_seconds,
        "evaluation_seconds": evaluation_seconds,
        "api_limit_usd": str(api_limit),
        "first_grpo_seconds": first_grpo_seconds,
        "training_verifications": rollout_limit,
    }
    with (run_dir / "experiment_config.json").open("x", encoding="utf-8") as stream:
        json.dump(
            {
                "baseline_run_id": baseline_dir.name if baseline_dir else None,
                "arm": arm,
                "caps": caps,
                "provenance_sha256": provenance,
                "model_revision": model_revision,
                "gpu_name": gpu_name,
                "worker_started_at_unix": time.time() - (time.monotonic() - started),
            },
            stream,
        )

    def progress(data):
        write_json(run_dir / "worker_status.json", data)
        print(f"[power-pcb] {arm} {data['status']}: {data.get('phase')}", flush=True)
        if checkpoint is not None:
            checkpoint()

    training_seconds = gpu_seconds - evaluation_seconds
    deadlines = {
        "total": started + gpu_seconds - 5,
        "training": started + training_seconds - 5,
        "sft": training_seconds * 0.25,
        "first_grpo": first_grpo_seconds,
    }
    cmd = [
        sys.executable,
        "-m",
        "power_pcb.experiment",
        str(run_dir),
        "--api-limit",
        str(api_limit),
        "--training-seconds",
        str(training_seconds),
        "--rollout-limit",
        str(rollout_limit),
        "--arm",
        arm,
    ]
    trace_path = run_dir / "training_trace.json"
    eval_trace_path = run_dir / "evaluation_trace.json"
    env = dict(
        os.environ,
        UNSLOTH_COMPILE_DISABLE="1",
        UNSLOTH_DISABLE_FAST_GENERATION="1",
        POWER_PCB_MODEL_REVISION=model_revision,
    )

    def run_child(command, trace_file, *, evaluation_only=False):
        child = subprocess.Popen(command, start_new_session=True, env=env)
        try:
            return _watch(child, trace_file, deadlines, fallback=evaluation_only, progress=progress)
        finally:
            if child.poll() is None:
                _terminate(child)

    outcome = run_child(cmd, trace_path)
    progress(outcome)
    fallback = None
    candidate_checkpoint = next(
        (name for name in ("grpo", "sft") if (run_dir / f"{name}_checkpoint.json").is_file()), None
    )
    if (
        not (run_dir / "evaluation_context.json").exists()
        and (run_dir / "evaluation_examples.json").exists()
        and (candidate_checkpoint or arm == "frozen")
        and time.monotonic() < deadlines["total"]
    ):
        fallback_cmd = [*cmd, "--evaluate-only"]
        if candidate_checkpoint:
            fallback_cmd.extend(["--evaluate-adapter", str(run_dir / f"{candidate_checkpoint}_adapter")])
        fallback = run_child(fallback_cmd, eval_trace_path, evaluation_only=True)
    finished = time.monotonic()
    trace = read_json(trace_path)
    eval_trace = read_json(eval_trace_path)
    elapsed = finished - started
    evaluation = _phase_seconds(trace, outcome["at"], "evaluation")
    evaluation += _phase_seconds(eval_trace, finished, "evaluation")
    non_eval = max(0.0, elapsed - evaluation)
    sft_seconds = _phase_seconds(trace, outcome["at"], "sft")
    worker_status = fallback or outcome
    report = {
        "arm": arm,
        "caps": caps,
        "gpu_name": gpu_name,
        "provenance_sha256": provenance,
        "comparison_status": "unmatched_historical_baseline" if baseline else "awaiting_paired_arm",
        "candidate": read_json(run_dir / "scores.json"),
        "candidate_scored_adapter": read_json(run_dir / "evaluation_context.json").get("adapter"),
        "evaluation_complete": (run_dir / "evaluation_complete.json").exists(),
        "evaluation_protocol": read_json(run_dir / "evaluation_protocol.json"),
        "teacher": usage_report(run_dir / "teacher_usage.jsonl"),
        "updates": {"sft": trace.get("sft_updates", 0), "grpo": trace.get("grpo_updates", 0)},
        "training_outcome": read_json(run_dir / "training_outcome.json"),
        "verification_budget": read_json(run_dir / "verification_budget.json"),
        "gpu_limit_seconds": gpu_seconds,
        "api_limit_usd": str(api_limit),
        "timing": {
            "gpu_worker_elapsed_seconds": round(elapsed, 3),
            "evaluation_seconds": round(evaluation, 3),
            "sft_share_of_non_eval": round(sft_seconds / non_eval, 4) if non_eval else None,
            "sft_share_within_limit": 2 * sft_seconds <= non_eval,
            "phase_seconds": _phase_summary(trace, outcome["at"]),
            "fallback_phase_seconds": _phase_summary(eval_trace, finished),
            "scope": "Worker wall time includes failed phases. Modal charges and queue time are unavailable here.",
        },
        "worker": outcome,
        "fallback_evaluation": fallback,
    }
    if baseline:
        report["baseline_holdout"] = {
            "mean_score": baseline["champion_score"],
            "passed": round(baseline["champion_pass_rate"] * 6),
            "total": 6,
            "stage": "champion" if baseline.get("champion_adapter_path") else "gen0",
            "completed_cycles": baseline["current_generation"],
            "scope": "Historical scoreboard only",
        }
    write_json(run_dir / "comparison.json", report)
    progress(worker_status | {"evaluation_complete": report["evaluation_complete"]})
    return report


def paired_report(arms: dict, teacher: dict, calls: dict) -> dict:
    frozen, continual = arms["frozen"], arms["continual"]
    checks = {
        "same_caps": bool(frozen.get("caps")) and frozen.get("caps") == continual.get("caps"),
        "same_gpu": bool(frozen.get("gpu_name")) and frozen.get("gpu_name") == continual.get("gpu_name"),
        "same_source": bool(frozen.get("provenance_sha256"))
        and frozen.get("provenance_sha256") == continual.get("provenance_sha256"),
        "same_evaluation_protocol": bool(frozen.get("evaluation_protocol"))
        and frozen.get("evaluation_protocol") == continual.get("evaluation_protocol"),
        "both_scores_complete": bool(frozen.get("evaluation_complete") and continual.get("evaluation_complete")),
        "frozen_weights": frozen.get("candidate_scored_adapter") == "base"
        and frozen.get("updates") == {"sft": 0, "grpo": 0},
        "continual_ft_saved_and_scored": continual.get("candidate_scored_adapter") == "grpo_adapter"
        and all(continual.get("updates", {}).get(phase, 0) > 0 for phase in ("sft", "grpo")),
    }
    gpu_seconds = [arm.get("timing", {}).get("gpu_worker_elapsed_seconds") for arm in arms.values()]
    known = [
        Decimal(record.get("known_cost_usd", "0"))
        for record in (
            *(arm.get("teacher", {}) for arm in arms.values()),
            teacher.get("usage", {}),
        )
    ]
    result = {
        "status": "complete" if all(checks.values()) else "incomplete",
        "checks": checks,
        "arms": arms,
        "teacher_probes": teacher,
        "modal_calls": calls,
        "observed_gpu_worker_seconds_sum": sum(value for value in gpu_seconds if value is not None),
        "unobserved_gpu_workers": sum(value is None for value in gpu_seconds),
        "known_openrouter_cost_usd": str(sum(known, Decimal(0))),
    }
    if result["status"] == "complete":
        result["delta_continual_minus_frozen"] = {
            name: {
                key: round(continual["candidate"][name][key] - frozen["candidate"][name][key], 4)
                for key in ("mean_score", "passed")
            }
            for name in ("holdout", "ood")
        }
    return result
