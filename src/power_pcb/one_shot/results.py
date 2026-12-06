"""Verify training data, select one adapter on development data, and score sealed outputs."""

from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

from evolft.types import Problem
from power_pcb.benchmarks import format_spec_prompt, get_audit_specs, get_holdout_specs
from power_pcb.demo_evidence import measure_answer, summarize
from power_pcb.experiment_trace import write_json
from power_pcb.one_shot import REPO_ROOT
from power_pcb.one_shot.protocol import STRICT_PROTOCOL_VERSION, format_one_shot_prompt, near_training_spec
from power_pcb.schema import PowerSpec
from power_pcb.scoring import evaluate_design

VOLUME = "evolft-power-pcb-a100"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def frozen_manifest(root: Path) -> dict:
    manifest = json.loads((root / "manifest.json").read_text())
    repo = REPO_ROOT
    for name, digest in (manifest["verifier_sha256"] | manifest.get("source_sha256", {})).items():
        if sha256((repo / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Verifier file does not match the preregistration: {name}")
    ngspice = subprocess.check_output(["ngspice", "--version"], text=True).splitlines()[1].strip()
    if ngspice != manifest["ngspice"]:
        raise RuntimeError("The local ngspice version does not match preregistration")
    return manifest


def specs_from_seal(root: Path, manifest: dict) -> list[PowerSpec]:
    raw = (root / "sealed-final-specs.json").read_bytes()
    if sha256(raw).hexdigest() != manifest["sealed_specs_sha256"]:
        raise RuntimeError("The sealed evaluation set has changed")
    return [PowerSpec.from_dict(row) for row in json.loads(raw)]


def uses_strict_protocol(manifest: dict) -> bool:
    version = manifest.get("protocol_version", 1)
    if version not in (1, STRICT_PROTOCOL_VERSION):
        raise RuntimeError(f"Unsupported evaluation protocol {version}")
    return version == STRICT_PROTOCOL_VERSION


def development_specs_from_manifest(root: Path, manifest: dict) -> list[PowerSpec]:
    if not uses_strict_protocol(manifest):
        return get_holdout_specs() + get_audit_specs()
    raw = (root / "development-specs.json").read_bytes()
    if sha256(raw).hexdigest() != manifest["development_specs_sha256"]:
        raise RuntimeError("The frozen development set has changed")
    return [PowerSpec.from_dict(row) for row in json.loads(raw)]


def prepare(root: Path, restrict_to_recorded: bool = False, training_roots: tuple[Path, ...] = ()) -> dict:
    manifest = frozen_manifest(root)
    strict = uses_strict_protocol(manifest)
    excluded = development_specs_from_manifest(root, manifest) + specs_from_seal(root, manifest)
    located = []
    training_folders = ("train-placement", "train-initial", "train-expanded", "modal-search/expanded-modal")
    for folder in (source / name for source in (root, *training_roots) for name in training_folders):
        for path in sorted(folder.rglob("search.json")):
            report = json.loads(path.read_text())
            located.append((path.parent, report))

    def verify(item):
        folder, previous = item
        spec = PowerSpec.from_dict(json.loads((folder / "spec.json").read_text()))
        origin = folder.relative_to(root) if folder.is_relative_to(root) else folder
        result = {
            "id": spec.spec_id,
            "origin": str(origin),
            "search_passed": previous["passed"],
            "attempts": previous["attempted"],
            "search_seconds": previous["seconds"],
        }
        if not previous["passed"] or not (folder / "answer.txt").is_file():
            return result | {"verified": False, "reason": previous["reason"]}, None
        if any(near_training_spec(spec, target) for target in excluded):
            return result | {"verified": False, "reason": "too_close_to_development_or_final"}, None
        answer = (folder / "answer.txt").read_text()
        try:
            design = json.loads(answer)
        except json.JSONDecodeError:
            return result | {"verified": False, "reason": "invalid_saved_design_json"}, None
        completion = "```json\n" + json.dumps(design, ensure_ascii=False, separators=(",", ":")) + "\n```"
        replay = evaluate_design(spec, completion if strict else answer, backend="ngspice", strict=strict)
        if not replay.passed or replay.sim is None or replay.sim.backend != "ngspice":
            return result | {"verified": False, "reason": replay.reason}, None
        row = {
            "id": spec.spec_id,
            "prompt": (format_one_shot_prompt if strict else format_spec_prompt)(spec),
            "completion": completion,
        }
        return result | {
            "verified": True,
            "reason": "ok",
            "score": replay.score,
            "topology": design["topology"],
            "max_area_mm2": spec.max_area_mm2,
            "c_out_type": design["c_out_type"],
            "llm_proposals_received": previous.get("llm_proposals_received"),
        }, row

    checks = []
    entries = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for outcome, row in pool.map(verify, located):
            checks.append(outcome)
            if row is not None:
                entries.setdefault(row["id"], row)
    rows = [entries[key] for key in sorted(entries)]
    path = root / ("sft-training.jsonl" if restrict_to_recorded else "verified-training-pool.jsonl")
    serialized = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    if len(rows) < 2 and restrict_to_recorded:
        raise RuntimeError("SFT requires at least two independently verified training specifications")
    if restrict_to_recorded:
        if path.exists():
            if path.read_text() != serialized:
                raise RuntimeError("The frozen SFT dataset differs from the verified inputs")
        else:
            temporary = path.with_suffix(".jsonl.tmp")
            temporary.write_text(serialized)
            temporary.replace(path)
    else:
        path.write_text(serialized)
    record = {
        "training_specifications": len(rows),
        "hash": sha256(serialized.encode()).hexdigest(),
        "recorded_at": utc_now(),
        "checks": checks,
    }
    write_json(root / ("training-selection.json" if restrict_to_recorded else "training-pool.json"), record)
    return {"training_specifications": len(rows), "records_checked": len(checks), "sha256": record["hash"]}


def _read_volume(run_id: str, slug: str) -> bytes | None:
    import modal

    volume = modal.Volume.from_name(VOLUME)
    try:
        return b"".join(volume.read_file(f"one-shot/{run_id}/{slug}"))
    except FileNotFoundError:
        return None


def _get(run_id: str, slug: str) -> dict | None:
    data = _read_volume(run_id, slug)
    return json.loads(data) if data is not None else None


def _read_shard(run_id: str, path: str, ids: list[str], strict: bool) -> dict | None:
    output = _get(run_id, f"{path}/answers.json")
    if not strict:
        return output
    # Recovery after a worker died between committing a case and publishing its aggregate.
    from modal import Volume

    volume = Volume.from_name(VOLUME)
    answers = {row["id"]: row for row in (output or {}).get("answers", [])}
    receipts = {row["id"]: row for row in (output or {}).get("receipts", [])}
    if ids and all(key in answers for key in ids):
        return output
    for directory, records in (("answers", answers), ("receipts", receipts)):
        remote = f"one-shot/{run_id}/{path}/{directory}"
        try:
            files = {Path(row.path).stem for row in volume.listdir(remote)}
        except FileNotFoundError:
            continue
        for key in files.intersection(ids):
            if key not in records or (directory == "receipts" and records[key]["state"] == "started"):
                row = _get(run_id, f"{path}/{directory}/{key}.json")
                if row is not None:
                    records[key] = row
    if output is None and not (answers or receipts):
        return None
    if output is None:
        raise RuntimeError(f"Missing metadata for durable output at {path}")
    return output | {"answers": list(answers.values()), "receipts": list(receipts.values())}


def _merge(chunks: list[dict], *, strict: bool) -> dict:
    digests = {chunk.get("adapter_digest") for chunk in chunks}
    if len(digests) != 1:
        raise RuntimeError("Shards came from different checkpoint weights")
    answers = [row for chunk in chunks for row in chunk["answers"]]
    receipts = [row for chunk in chunks for row in chunk.get("receipts", [])]
    if strict and len({row["id"] for row in receipts}) != len(receipts):
        raise RuntimeError("Shards contain duplicate generation receipts")
    seconds = [chunk.get("worker_seconds", 0) for chunk in chunks]
    return {
        "answers": answers,
        "receipts": receipts,
        "adapter_digest": digests.pop(),
        "worker_seconds": sum(seconds),
        "shard_seconds": seconds,
    }


def assess(
    root: Path, label: str, output: dict, modelspecs: list[PowerSpec], folder: str, *, strict: bool = False
) -> dict:
    raw_answers = output.get("answers", [])
    answers = {row["id"]: row for row in raw_answers}
    if len(answers) != len(raw_answers):
        raise RuntimeError("A model answered one specification more than once")
    receipts = {row["id"]: row for row in output.get("receipts", [])}
    if (answers.keys() | receipts.keys()) - {spec.spec_id for spec in modelspecs}:
        raise RuntimeError("Model outputs contain an unknown specification")
    dir_path = root / folder / label
    rows = []
    for spec in modelspecs:
        answer = answers.get(spec.spec_id, {})
        completion = answer.get("completion")
        if completion is None and answer.get("error") == "No completion text":
            completion = ""
        receipt = receipts.get(spec.spec_id)
        error = answer.get("error", "")
        if receipt and completion is None and not error:
            error = receipt.get("error") or "generation_started_without_saved_answer"
        prompt = (format_one_shot_prompt if strict else format_spec_prompt)(spec)
        problem = Problem(id=spec.spec_id, prompt=prompt, metadata={"power_spec": spec.to_dict()})
        rows.append(measure_answer(problem, completion, dir_path / spec.spec_id, reason=error, strict=strict))
    meta = {k: output[k] for k in ("adapter_digest", "worker_seconds", "shard_seconds", "cost_usd") if k in output}
    result = (
        summarize(rows)
        | meta
        | {
            "unstarted": sum(row["status"] == "pending" for row in rows),
            "attempted_without_answer": sum(row["status"] == "no_answer" for row in rows),
        }
    )
    write_json(dir_path / "summary.json", result)
    return result


def development(root: Path, run_id: str, name: str) -> dict:
    manifest = frozen_manifest(root)
    strict = uses_strict_protocol(manifest)
    specs = development_specs_from_manifest(root, manifest)
    ids = [spec.spec_id for spec in specs]
    answers = _get(run_id, f"development/{name}/answers.json") if not strict else None
    parts = [
        value
        for index, offset in enumerate(range(0, len(ids), 4))
        if (value := _read_shard(run_id, f"development/{name}/part-{index}", ids[offset : offset + 4], strict))
        is not None
    ]
    if not answers and not parts:
        return {"stage": "waiting", "name": name}
    chunks = [answers, *parts] if answers else parts
    output = _merge(chunks, strict=strict)
    if not strict:
        merged = {row["id"]: row for row in reversed(output["answers"])}
        output["answers"] = list(merged.values())
    return assess(root, name, output, specs, "development", strict=strict)


def choose(root: Path, run_id: str) -> dict:
    manifest = frozen_manifest(root)
    strict = uses_strict_protocol(manifest)
    lock = root / "adapter-selection.json"
    if lock.exists():
        return json.loads(lock.read_text())
    training = _get(run_id, "sft/training.json")
    if training is None:
        raise RuntimeError("No training record yet")
    if training["dataset_sha256"] != sha256((root / "sft-training.jsonl").read_bytes()).hexdigest():
        raise RuntimeError("The fitted dataset does not match the locally locked dataset")
    choices = []
    for checkpoint in training["checkpoints"]:
        name = checkpoint["name"]
        if checkpoint["adapter_digest"] == training["base_lora_digest"]:
            continue
        path = root / "development" / name / "summary.json"
        if not path.is_file():
            continue
        dev = json.loads(path.read_text())
        if dev["scored"] != dev["total"] or dev.get("adapter_digest") != checkpoint["adapter_digest"]:
            continue
        merit = development_merit(dev, checkpoint["updates"], strict=strict)
        choices.append((merit, checkpoint))
    if not choices:
        raise RuntimeError("No SFT adapter passed reload and scored all development specifications")
    merit, chosen = max(choices, key=lambda x: x[0])
    result = {
        "adapter": chosen["name"],
        "digest": chosen["adapter_digest"],
        "optimizer_updates": chosen["updates"],
        "unique_specs": training["unique_specifications"],
        "training_worker_seconds": training["worker_seconds"],
        "development_merit": merit,
        "selected_at": utc_now(),
    }
    write_json(root / "training.json", training)
    with lock.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
    return result


def development_merit(dev: dict, updates: int, *, strict: bool) -> tuple:
    stages = dev["stages"]
    eligible = tuple(
        stages[name]
        for name in (
            "all_specs_passed",
            "ngspice_converged",
            "drc_passed",
            "valid_design_json",
        )
    )
    severity = ()
    if strict:
        drc = dev["drc_severity"]
        severity = tuple(
            -drc[key]
            for key in (
                "violation_count",
                "out_of_bounds_mm",
                "overlap_area_mm2",
                "clearance_shortfall_mm",
            )
        )
    return (*eligible, *severity, dev["mean_score"], -updates)


def final(root: Path, run_id: str) -> dict:
    manifest = frozen_manifest(root)
    strict = uses_strict_protocol(manifest)
    # Keep all sealed answer files unopened until the adapter is selected.
    lock = json.loads((root / "adapter-selection.json").read_text())
    specs = specs_from_seal(root, manifest)
    outputs = {}
    for label, remote in (
        ("gemma-base", "gemma-base"),
        ("gemma-sft", lock["adapter"]),
        ("fixed-frontier", "fixed-frontier"),
    ):
        ids = [spec.spec_id for spec in specs]
        if strict and label == "fixed-frontier":
            answers = _read_shard(run_id, f"sealed/{remote}", ids, strict=True)
        elif strict:
            answers = None
        else:
            answers = _get(run_id, f"sealed/{remote}/answers.json")
        if label in {"gemma-base", "gemma-sft"}:
            shard_ids = manifest["final_shards"] if strict else [ids[i : i + 4] for i in range(0, len(ids), 4)]
            parts = [
                value
                for index, keys in enumerate(shard_ids)
                if (value := _read_shard(run_id, f"sealed/{remote}/part-{index}", keys, strict)) is not None
            ]
            expected = lock["digest"] if label == "gemma-sft" else None
            if any(part.get("adapter_digest") != expected for part in parts):
                raise RuntimeError("A final shard came from a different checkpoint")
            if parts:
                chunks = [answers, *parts] if answers else parts
                answers = _merge(chunks, strict=strict)
        if answers is None:
            answers = {}
        if label == "gemma-sft" and answers and answers.get("adapter_digest") != lock["digest"]:
            raise RuntimeError("Final answers came from a different SFT adapter")
        outputs[label] = assess(root, label, answers, specs, "final", strict=strict)
        if label == "fixed-frontier":
            ledger = _read_volume(run_id, f"sealed/{remote}/usage.jsonl")
            if ledger is not None:
                (root / "final" / label / "usage.jsonl").write_bytes(ledger)
    left = outputs["gemma-base"]["problems"]
    right = outputs["gemma-sft"]["problems"]
    pairs = [(a, b) for a, b in zip(left, right, strict=True) if a["status"] == "scored" and b["status"] == "scored"]
    paired_base = summarize([a for a, _ in pairs])
    paired_sft = summarize([b for _, b in pairs])
    result = {
        "expected_each": len(specs),
        "fully_paired": all(summary["scored"] == len(specs) for summary in outputs.values()),
        "models": {
            label: {k: value for k, value in summary.items() if k != "problems"} for label, summary in outputs.items()
        },
        "paired_gemma": {
            "evaluated_both": len(pairs),
            "base_stages": paired_base["stages"],
            "sft_stages": paired_sft["stages"],
            "base_mean_score": paired_base["mean_score"],
            "sft_mean_score": paired_sft["mean_score"],
            "only_sft_passed": [b["problem_id"] for a, b in pairs if b["passed"] and not a["passed"]],
            "only_base_passed": [a["problem_id"] for a, b in pairs if a["passed"] and not b["passed"]],
        },
        "evaluated_at": utc_now(),
    }
    write_json(root / "final-summary.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "lock-training", "development", "select-adapter", "final"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run-id", default="pcb-20261205-v1")
    parser.add_argument("--name", default="gemma-base")
    parser.add_argument("--training-root", action="append", type=Path, default=[])
    args = parser.parse_args()
    if args.action in ("prepare", "lock-training"):
        result = prepare(
            args.root, restrict_to_recorded=args.action == "lock-training", training_roots=tuple(args.training_root)
        )
    elif args.action == "development":
        result = development(args.root, args.run_id, args.name)
        result = {k: value for k, value in result.items() if k != "problems"}
    elif args.action == "select-adapter":
        result = choose(args.root, args.run_id)
    else:
        result = final(args.root, args.run_id)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
