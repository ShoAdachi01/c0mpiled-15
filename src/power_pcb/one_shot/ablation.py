"""Compare raw model answers, solver placement, and solver-only results on development cases."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import re
import time
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from uuid import uuid4

from evolft.types import Problem
from power_pcb.demo_evidence import measure_answer, summarize
from power_pcb.experiment_trace import write_json
from power_pcb.one_shot.protocol import STRICT_PROTOCOL_VERSION, format_one_shot_prompt
from power_pcb.one_shot.results import development_specs_from_manifest, frozen_manifest
from power_pcb.one_shot.search import _layout, _penalty, _search
from power_pcb.schema import OPTIONAL_COMPONENTS, REQUIRED_COMPONENTS, PowerSpec, load_design_object, parse_design_json
from power_pcb.scoring import evaluate_design


def place_model_circuit(
    spec: PowerSpec,
    completion: str | None,
    *,
    seed: int,
    attempts: int,
    seconds: float,
) -> tuple[dict, str | None]:
    """Search positions while keeping the model's chosen circuit and board fixed."""
    started = time.monotonic()
    raw = load_design_object(completion or "", strict=True)
    if raw is None:
        return {"attempted": 0, "reason": "no_model_json", "seconds": time.monotonic() - started}, None
    names = REQUIRED_COMPONENTS + (OPTIONAL_COMPONENTS if raw.get("snubber_enabled") is True else ())
    placeholder = {name: {"x_mm": 0, "y_mm": 0, "rot_deg": 0, "side": "top"} for name in names}
    circuit, reason = parse_design_json(json.dumps({**raw, "placements": placeholder}), strict=True)
    if circuit is None:
        return {"attempted": 0, "reason": reason, "seconds": time.monotonic() - started}, None

    rng = Random(f"{seed}:{spec.spec_id}")
    best = None
    attempted = 0
    for _ in range(attempts):
        if time.monotonic() - started >= seconds:
            break
        attempted += 1
        layout = _layout(spec, circuit, rng)
        remaining = seconds - (time.monotonic() - started)
        if layout is None or remaining <= 0:
            continue
        answer = json.dumps(layout.to_dict())
        result = evaluate_design(spec, answer, backend="ngspice", strict=True, timeout_s=min(8.0, remaining))
        merit = (_penalty(spec, result), -result.score)
        if best is None or result.passed or merit < best[0]:
            best = (merit, result, answer)
        if result.passed:
            break

    return {
        "attempted": attempted,
        "reason": best[1].reason if best else "no_placement",
        "seconds": time.monotonic() - started,
    }, best[2] if best else None


def compare_case(spec: PowerSpec, original: str | None, target: Path, seed: int, attempts: int, seconds: float) -> dict:
    problem = Problem(id=spec.spec_id, prompt=format_one_shot_prompt(spec), metadata={"power_spec": spec.to_dict()})
    placement, assisted = place_model_circuit(spec, original, seed=seed, attempts=attempts, seconds=seconds)
    solver, solved = _search(spec, [], seed, attempts, seconds)
    arms = {
        "model-only": (original, {"attempted": int(original is not None), "reason": "model_answer_unavailable"}),
        "model-with-placement-solver": (assisted, placement),
        "solver-only": (json.dumps(solved.to_dict()) if solved is not None else None, solver),
    }
    return {
        label: measure_answer(problem, answer, target / label / spec.spec_id, reason=record["reason"], strict=True)
        | {"search": record}
        for label, (answer, record) in arms.items()
    }


def run(root: Path, model: str, *, attempts: int, seconds: float, workers: int, seed: int) -> dict:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", model):
        raise ValueError("Invalid development model directory name")
    if min(attempts, workers) < 1 or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Attempts, seconds, and workers must be positive")
    manifest = frozen_manifest(root)
    if manifest.get("protocol_version") != STRICT_PROTOCOL_VERSION:
        raise ValueError("Placement comparison expects a strict evaluation run")
    src = root / "development" / model
    if not src.is_dir():
        raise FileNotFoundError(f"Development results are unavailable for {model}")
    specs = development_specs_from_manifest(root, manifest)
    answers = {}
    for spec in specs:
        answer = src / spec.spec_id / "answer.txt"
        answers[spec.spec_id] = answer.read_text() if answer.is_file() else None
    inputs_hash = sha256(json.dumps(answers, ensure_ascii=False).encode()).hexdigest()
    identity = {
        "model": model,
        "seed": seed,
        "solver_attempt_cap_per_case": attempts,
        "solver_second_cap_per_case": seconds,
        "manifest_sha256": sha256((root / "manifest.json").read_bytes()).hexdigest(),
        "answers_sha256": inputs_hash,
    }
    target = root / "placement-ablation" / model
    target.parent.mkdir(parents=True, exist_ok=True)
    lock = target.parent / f".{model}.lock"

    def existing() -> dict | None:
        summary = target / "summary.json"
        if not summary.is_file():
            return None
        record = json.loads(summary.read_text())
        if any(record.get(key) != wanted for key, wanted in identity.items()):
            raise ValueError(f"An ablation for {model} exists with different inputs or solver limits")
        return record

    with lock.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        if completed := existing():
            return completed
        if target.exists():
            target.rename(target.with_name(f".{target.name}-incomplete-{uuid4().hex}"))
    with TemporaryDirectory(dir=target.parent, prefix=f".{model}-") as sandbox:
        stage = Path(sandbox) / "report"
        stage.mkdir()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = [
                pool.submit(compare_case, spec, answers[spec.spec_id], stage, seed, attempts, seconds) for spec in specs
            ]
            cases = [job.result() for job in jobs]
        result = identity | {
            "development_arms": {label: summarize([case[label] for case in cases]) for label in cases[0]},
        }
        write_json(stage / "summary.json", result)
        with lock.open("a") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            if completed := existing():
                return completed
            stage.rename(target)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--attempts", type=int, default=200)
    parser.add_argument("--seconds", type=float, default=8)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=2026120531)
    args = parser.parse_args()
    result = run(
        args.root, args.model, attempts=args.attempts, seconds=args.seconds, workers=args.workers, seed=args.seed
    )
    print(json.dumps({label: arm["stages"] for label, arm in result["development_arms"].items()}, indent=2))


if __name__ == "__main__":
    main()
