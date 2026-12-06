import importlib.util
import json
import time
from hashlib import sha256
from pathlib import Path

import pytest


@pytest.fixture
def worker(monkeypatch, tmp_path):
    pytest.importorskip("modal")
    path = Path(__file__).resolve().parents[1] / "scripts" / "modal_power_pcb_one_shot.py"
    spec = importlib.util.spec_from_file_location("power_pcb_one_shot_worker_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "_out", lambda run_id: tmp_path / run_id)
    monkeypatch.setattr(module.volume, "commit", lambda: None)
    monkeypatch.setattr(module.volume, "reload", lambda: None)
    return module


def test_answer_resume_keeps_first_saved_and_never_retries_started(worker, tmp_path):
    target = tmp_path / "run" / "answers"
    specs = [{"spec_id": key} for key in ("finished", "interrupted", "unstarted")]
    identity = {"source_sha256": "original"}
    store = worker.AnswerStore(target, specs, identity)
    store.begin("finished")
    store.finish({"id": "finished", "completion": "first answer"})
    store.begin("interrupted")

    resumed = worker.AnswerStore(target, specs, identity)
    assert set(resumed.receipts) == {"finished", "interrupted"}
    assert resumed.answers["finished"]["completion"] == "first answer"
    assert resumed.receipts["interrupted"]["state"] == "started"
    with pytest.raises(RuntimeError, match="already started"):
        resumed.begin("interrupted")
    with pytest.raises(RuntimeError, match="same immutable"):
        worker.AnswerStore(target, specs, {"source_sha256": "changed"})

    resumed.begin("unstarted")
    resumed.finish({"id": "unstarted", "completion": None, "error": "test error"})
    output = json.loads((target / "answers.json").read_text())
    assert [row["state"] for row in output["receipts"]] == ["completed", "started", "no_answer"]
    assert [row["id"] for row in output["answers"]] == ["finished", "unstarted"]


def test_answer_resume_reconciles_per_case_write_before_aggregate(worker, tmp_path):
    target = tmp_path / "run"
    specs = [{"spec_id": "case-1"}]
    store = worker.AnswerStore(target, specs, {})
    store.begin("case-1")
    (target / "answers" / "case-1.json").write_text(
        json.dumps(
            {
                "id": "case-1",
                "completion": "saved",
                "finished_at": 123.0,
            }
        )
    )

    resumed = worker.AnswerStore(target, specs, {})
    assert resumed.receipts["case-1"]["state"] == "completed"
    assert resumed.receipts["case-1"]["finished_at"] == 123.0
    assert resumed.answers["case-1"]["completion"] == "saved"


def test_frozen_shards_use_manifest_order_and_require_unique_complete_coverage(worker):
    specs = [{"spec_id": str(index)} for index in range(12)]
    shards = [[str(i + 3 * j) for j in range(4)] for i in range(3)]
    assert worker._cases_for_shard(specs, 1, {"final_shards": shards}, final=True) == specs[1::3]
    shards[0][0] = shards[1][0]
    with pytest.raises(ValueError, match="cover every case once"):
        worker._cases_for_shard(specs, 1, {"final_shards": shards}, final=True)


def test_progress_keeps_failed_phase_and_separates_timeouts(worker, tmp_path):
    job = {"key": "base-final-part-0", "attempt_id": "example", "gpu": "H100", "cpu": 12}
    with pytest.raises(TimeoutError):
        with worker.WorkerProgress("run", job).track() as progress:
            progress.publish("model_load")
            raise TimeoutError
    saved = json.loads((tmp_path / "run" / "telemetry" / job["key"] / "example.json").read_text())
    assert saved["status"] == "timed_out"
    assert saved["phase"] == "model_load"
    assert saved["worker_seconds"] >= 0
    assert [event["phase"] for event in saved["events"]] == ["startup", "model_load", "model_load"]


def test_make_call_builds_h100_generation_args_without_remote_execution(worker, tmp_path):
    system = b"example system"
    specs = json.dumps([{"spec_id": str(index)} for index in range(12)]).encode()
    (tmp_path / "system-prompt.txt").write_bytes(system)
    (tmp_path / "sealed-final-specs.json").write_bytes(specs)
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "base_and_sft": {},
                "system_prompt_sha256": sha256(system).hexdigest(),
                "sealed_specs_sha256": sha256(specs).hexdigest(),
            }
        )
    )
    deadline = time.time() + 300
    with pytest.raises(ValueError, match="never attempted"):
        worker.make_call("new-run", "base-final", str(tmp_path), deadline, shard=1)
    receipt = tmp_path / "base-unattempted.json"
    receipt.write_text(json.dumps({"known_unattempted_shards": [1]}))
    _, args = worker.make_call(
        "new-run", "base-final", str(tmp_path), deadline, shard=1, attempt_id="example", selection=str(receipt)
    )
    job = args[-1]
    assert job["gpu"] == "H100"
    assert job["attempt_id"] == "example"
    assert job["key"] == "base-final-part-1"
    assert len(args[3]) == 4


def test_strict_dispatch_checks_sources_development_and_selection(worker, tmp_path):
    from power_pcb.model_snapshot import GEMMA_REVISION
    from power_pcb.one_shot.protocol import BASE_MODEL

    system = b"example system"
    specs = json.dumps([{"spec_id": "case-1"}]).encode()
    (tmp_path / "system-prompt.txt").write_bytes(system)
    (tmp_path / "sealed-final-specs.json").write_bytes(specs)
    development = tmp_path / "development-specs.json"
    development.write_bytes(specs)
    protocol_path = worker.ROOT / "src/power_pcb/one_shot/protocol.py"
    manifest = {
        "protocol_version": 2,
        "base_and_sft": {"model": BASE_MODEL, "revision": GEMMA_REVISION},
        "source_sha256": {},
        "verifier_sha256": {},
        "protocol_sha256": sha256(protocol_path.read_bytes()).hexdigest(),
        "system_prompt_sha256": sha256(system).hexdigest(),
        "sealed_specs_sha256": sha256(specs).hexdigest(),
        "development_specs_sha256": sha256(specs).hexdigest(),
        "case_count": 1,
        "feasibility": {"verified": 1},
        "final_shards": [["case-1"]],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    deadline = time.time() + 300
    with pytest.raises(ValueError, match="locked development"):
        worker.make_call("run", "base-final", str(tmp_path), deadline, shard=0)
    (tmp_path / "adapter-selection.json").write_text(json.dumps({"adapter": "epoch", "digest": "a" * 64}))
    _, args = worker.make_call("run", "base-final", str(tmp_path), deadline, shard=0)
    assert args[3] == [{"spec_id": "case-1"}]
    assert args[-1]["revision"] == GEMMA_REVISION

    development.write_bytes(b"[]")
    with pytest.raises(ValueError, match="development-specs.json"):
        worker.make_call("run", "dev", str(tmp_path), deadline, shard=0)
    manifest["source_sha256"] = {"pyproject.toml": "bad-hash"}
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Frozen source has changed: pyproject.toml"):
        worker.make_call("run", "smoke-train", str(tmp_path), deadline)


def test_frontier_resume_accounts_for_previous_charges_and_unknown_reservations(worker, tmp_path):
    ledger = tmp_path / "usage.jsonl"
    ledger.write_text(
        '{"call":1,"reserved_usd":"0.007"}\n{"call":2,"reserved_usd":"0.008"}\n{"call":1,"cost_usd":"0.002"}\n'
    )
    assert worker._existing_teacher_usage(ledger) == (2, "0.002", "0.008")
