"""Regression checks for the sealed experiment coordinator."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from power_pcb.benchmarks import get_seed_specs


@pytest.fixture
def driver(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("run_power_pcb_one_shot")


def test_poll_pending_is_not_a_terminal_failure(driver, tmp_path):
    class PollTimeout(Exception):
        pass

    class WorkerTimeout(PollTimeout):
        pass

    def pending(**kwargs):
        assert kwargs == {"timeout": 0}
        raise PollTimeout

    def timed_out(**_kwargs):
        raise WorkerTimeout

    def done(**_kwargs):
        return {"saved": 4}

    calls = {"pending": pending, "timed_out": timed_out, "done": done}
    modal = SimpleNamespace(
        exception=SimpleNamespace(TimeoutError=PollTimeout, FunctionTimeoutError=WorkerTimeout),
        FunctionCall=SimpleNamespace(from_id=lambda key: SimpleNamespace(get=calls[key])),
    )
    run = driver.Run(tmp_path, "test-run", 45, None, None, modal)
    for key in calls:
        driver.write_json(
            run.receipts / f"{key}.json",
            {
                "key": key,
                "attempt_id": key,
                "call_id": key,
                "status": "submitted",
            },
        )

    run.refresh()

    assert {row["key"]: row["status"] for row in run.records()} == {
        "pending": "submitted",
        "timed_out": "timed_out",
        "done": "completed",
    }
    assert driver.read_json(run.receipts / "done.json")["result"] == {"saved": 4}
    assert driver.Run(tmp_path, "test-run", 180, None, None, modal).window == run.window


def test_uncertain_submission_is_not_relaunched(driver, tmp_path):
    app = SimpleNamespace(app_id="ap-offline")
    job = driver.Job("base-final", 0)
    calls = []

    def spawn(*args):
        calls.append(args)
        raise ConnectionError("Observer connection lost during submission")

    run = driver.Run(tmp_path, "test-run", 45, app, lambda *_a, **_kw: (SimpleNamespace(spawn=spawn), (job.key,)), None)
    assert not run.jobs([job], "test", v2_retry=True)
    assert not run.jobs([job], "resume", v2_retry=True)
    assert calls == [(job.key,)]
    assert run.records()[0]["status"] == "submission_unconfirmed"


def test_missing_result_distinguishes_started_from_unstarted(driver, tmp_path):
    specs = get_seed_specs()[:2]
    report = driver.results.assess(
        tmp_path,
        "gemma",
        {
            "receipts": [{"id": specs[0].spec_id, "state": "started"}],
        },
        specs,
        "final",
        strict=True,
    )

    assert report["unstarted"] == 1
    assert report["attempted_without_answer"] == 1
    assert report["problems"][0]["reason"] == "generation_started_without_saved_answer"
    assert report["scored"] == 0


def test_development_merit_uses_violation_magnitude_before_update_count(driver):
    def observation(overlap_area):
        return {
            "stages": {"all_specs_passed": 0, "ngspice_converged": 0, "drc_passed": 0, "valid_design_json": 2},
            "drc_severity": {
                "violation_count": 10,
                "out_of_bounds_mm": 1,
                "overlap_area_mm2": overlap_area,
                "clearance_shortfall_mm": 2,
            },
            "mean_score": 0.068,
        }

    early, later = observation(15), observation(5)
    rank = driver.results.development_merit
    assert rank(early, 52, strict=True) < rank(later, 104, strict=True)
    assert rank(early, 52, strict=False) > rank(later, 104, strict=False)
