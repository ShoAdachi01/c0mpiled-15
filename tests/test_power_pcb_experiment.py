import json
import shutil
from decimal import Decimal
from types import SimpleNamespace

import pytest

from evolft.advisor import OpenAICompatAdvisor, _FrontierRequestError
from power_pcb import experiment_supervisor
from power_pcb.experiment_budget import BudgetedTeacher
from power_pcb.experiment_examples import teacher_probes, verified_examples
from power_pcb.task import PowerPcbTask


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_experiment_examples_and_probe_splits():
    task = PowerPcbTask(backend="ngspice", snapshot_dir="")
    examples = verified_examples(task)
    probes = teacher_probes(task)
    excluded = {problem.prompt for problem in task.get_holdout() + task.get_audit()}
    assert len(examples) == 2 and len(probes) == 4
    assert excluded.isdisjoint(prompt for prompt, _ in examples)
    assert excluded.isdisjoint(problem.prompt for problem in probes)
    assert {prompt for prompt, _ in examples}.isdisjoint(problem.prompt for problem in probes)


def test_teacher_reserves_cost_and_records_actual_charge(monkeypatch, tmp_path):
    seen = []

    def post(self, body):
        seen.append(body)
        return {"id": "gen-test", "usage": {"cost": 0.00075}}

    monkeypatch.setattr(OpenAICompatAdvisor, "_post", post)
    log = tmp_path / "usage.jsonl"
    advisor = BudgetedTeacher(
        "https://openrouter.ai/api/v1",
        "test/model",
        "test-key",
        limit=Decimal("0.0046"),
        ledger=log,
    )
    body = {"messages": [{"role": "user", "content": "design"}], "provider": {}}
    advisor._post(body)
    with pytest.raises(_FrontierRequestError, match="budget exhausted"):
        advisor._post(body)
    assert len(seen) == 1
    assert seen[0]["max_tokens"] == 6144
    assert seen[0]["reasoning"] == {"effort": "low"}
    assert json.loads(log.read_text().splitlines()[1])["cost_usd"] == "0.00075"


def test_watchdog_records_the_active_grpo_phase(monkeypatch, tmp_path):
    trace = tmp_path / "trace.json"
    trace.write_text(
        json.dumps(
            {
                "first_grpo_started": 100,
                "grpo_updates": 0,
                "phases": [{"name": "grpo", "started": 100}, {"name": "grpo_backward", "started": 105}],
            }
        )
    )
    monkeypatch.setattr(experiment_supervisor.time, "monotonic", lambda: 110)
    killed = []
    monkeypatch.setattr(experiment_supervisor, "_terminate", killed.append)
    child = SimpleNamespace(poll=lambda: None)
    stopped = experiment_supervisor._watch(
        child,
        trace,
        {"total": 130, "training": 120, "first_grpo": 10, "sft": 5},
    )
    assert stopped["phase"] == "grpo_backward"
    assert stopped["reason"] == "first_grpo_update_timeout"
    assert stopped["status"] == "timed_out"
    assert killed == [child]


def test_paired_report_requires_saved_grpo_and_full_matched_scores():
    complete = {
        "caps": {"gpu_seconds": 1080},
        "gpu_name": "H100",
        "provenance_sha256": "sha",
        "evaluation_protocol": {"seed": 42},
        "evaluation_complete": True,
        "timing": {"gpu_worker_elapsed_seconds": 100},
        "teacher": {"known_cost_usd": "0.003"},
    }
    score = {"holdout": {"passed": 0, "mean_score": 0.05}, "ood": {"passed": 0, "mean_score": 0.1}}
    frozen = complete | {
        "candidate_scored_adapter": "base",
        "updates": {"sft": 0, "grpo": 0},
        "candidate": score,
    }
    sft_only = complete | {
        "candidate_scored_adapter": "sft_adapter",
        "updates": {"sft": 2, "grpo": 0},
        "candidate": score,
    }
    arms = {"frozen": frozen, "continual": sft_only}
    incomplete = experiment_supervisor.paired_report(arms, {}, {})
    assert incomplete["status"] == "incomplete"
    assert "delta_continual_minus_frozen" not in incomplete
    arms["continual"] = sft_only | {
        "candidate_scored_adapter": "grpo_adapter",
        "updates": {"sft": 2, "grpo": 1},
        "candidate": score | {"holdout": {"passed": 1, "mean_score": 0.1}},
    }
    result = experiment_supervisor.paired_report(arms, {"usage": {"known_cost_usd": "0.050"}}, {})
    assert result["status"] == "complete"
    assert result["known_openrouter_cost_usd"] == "0.056"
    assert result["observed_gpu_worker_seconds_sum"] == 200
    assert result["delta_continual_minus_frozen"]["holdout"] == {"passed": 1, "mean_score": 0.05}


def test_usage_ledger_keeps_uncertain_requests_separate(tmp_path):
    ledger = tmp_path / "usage.jsonl"
    ledger.write_text(
        '{"call": 1, "reserved_usd": "0.005"}\n'
        '{"call": 1, "id": "test", "cost_usd": "0.002"}\n'
        '{"call": 2, "reserved_usd": "0.005"}\n'
        '{"call": 2, "status": "unreconciled"}\n'
        '{"call":'
    )
    report = experiment_supervisor.usage_report(ledger)
    assert report["known_cost_usd"] == "0.002"
    assert report["unreconciled_calls"] == [2]
    assert report["malformed_ledger_records"] == 1


def test_partial_pair_is_persisted_before_calling_the_second_arm(monkeypatch, tmp_path):
    from evolft.types import Problem, VerifyResult
    from power_pcb import experiment_examples

    monkeypatch.setattr(experiment_examples, "teacher_probes", lambda task: [Problem(id="probe", prompt="probe")])
    out = tmp_path / "probes.json"
    teacher = SimpleNamespace()

    def answer(task, problem, shown, verify, retries):
        if shown:
            raise RuntimeError("Second call interrupted")
        return "first answer", VerifyResult(False, 0.0, "bad layout")

    teacher.answer = answer
    with pytest.raises(RuntimeError, match="interrupted"):
        experiment_examples.paired_probes(teacher, [("q", "a")], out)
    (pair,) = json.loads(out.read_text())["pairs"]
    assert pair["without_examples"]["completion"] == "first answer"
    assert pair["without_examples"]["status"] == "scored"
    assert pair["with_examples"]["status"] == "started"


def test_verification_quota_stops_all_training_callers(tmp_path):
    from power_pcb.experiment import SearchTask, VerificationLimitReached

    underlying = SimpleNamespace(verify=lambda prompt, completion, metadata: completion)
    report = tmp_path / "quota.json"
    task = SearchTask(underlying, 1, report)
    assert task.verify("prompt", "first", {}) == "first"
    with pytest.raises(VerificationLimitReached, match="budget exhausted"):
        task.verify("prompt", "second", {})
    assert json.loads(report.read_text()) == {"started": 1, "limit": 1}


def test_evaluation_saves_first_completion_before_later_generation_fails(monkeypatch, tmp_path):
    import subprocess

    from evolft.types import Problem, RunConfig
    from power_pcb import experiment
    from power_pcb.experiment_trace import TrainingTrace

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return " ".join(message["content"] for message in messages)

        def __call__(self, text):
            return {"input_ids": text.split()}

    def generate(batch, **kwargs):
        if batch[0][-1]["content"] == "second":
            raise RuntimeError("Generation crashed")
        return ["original completion"]

    def measure(problem, completion, case_directory):
        assert completion == "original completion"
        return {"status": "scored", "passed": False, "score": 0.02, "stages": {}}

    monkeypatch.setattr(experiment, "measure_answer", measure)
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: "ngspice test")
    task = SimpleNamespace(
        system_prompt="system",
        get_holdout=lambda: [Problem(id="a", prompt="first"), Problem(id="b", prompt="second")],
        get_audit=lambda: [],
    )
    trace = TrainingTrace(tmp_path / "trace.json")
    trainer = SimpleNamespace(tokenizer=Tokenizer(), generate_batch=generate)
    with pytest.raises(RuntimeError, match="Generation crashed"):
        experiment.evaluate(task, trainer, RunConfig(), trace, tmp_path, [], "base")

    first, second = (
        json.loads((tmp_path / "evaluation" / "holdout" / case / "receipt.json").read_text()) for case in ("a", "b")
    )
    assert first["status"] == "scored" and first["completion"] == "original completion"
    assert second["status"] == "started"
    assert json.loads((tmp_path / "scores.json").read_text())["holdout"]["unscored"] == 1
    assert not (tmp_path / "evaluation_complete.json").exists()


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_demo_waveform_reproduces_the_reported_measurements(tmp_path):
    import csv
    from dataclasses import replace

    from evolft.types import Problem
    from power_pcb.benchmarks import get_seed_specs
    from power_pcb.demo_evidence import measure_answer

    task = PowerPcbTask(backend="ngspice", snapshot_dir="")
    prompt, answer = verified_examples(task)[0]
    spec = replace(
        get_seed_specs()[0],
        spec_id="sft_l1_12v_5v_3a",
        max_transient_mv=220.0,
        v_ds_max_v=32.0,
        max_ripple_mv=45.0,
    )
    problem = Problem(id=spec.spec_id, prompt=prompt, metadata={"power_spec": spec.to_dict()})
    result = measure_answer(problem, answer, tmp_path)
    window = json.loads((tmp_path / "windows.json").read_text())
    with (tmp_path / "waveform.csv").open(newline="") as stream:
        samples = [(float(r["time_s"]), float(r["vout_v"])) for r in csv.DictReader(stream)]
    pre = [volts for time, volts in samples if time < window["step_s"]]
    after = [volts for time, volts in samples if time >= window["step_s"]]
    assert result["electrical"]["droop_mv"]["value"] == pytest.approx((sum(pre) / len(pre) - min(after)) * 1000)
    assert result["electrical"]["ripple_mvpp"]["value"] == pytest.approx((max(pre) - min(pre)) * 1000)
    assert "wrdata wave.dat" in (tmp_path / "circuit.cir").read_text()

    invalid = measure_answer(problem, "{}", tmp_path / "invalid")
    assert invalid["electrical_status"] == "not_measured"
    assert not (tmp_path / "invalid" / "waveform.csv").exists()

    design = json.loads(answer.splitlines()[1])
    design["board_w_mm"] = 300
    oversized = measure_answer(problem, json.dumps(design), tmp_path / "oversized")
    assert oversized["stages"]["json_valid"] is True
    assert oversized["stages"]["valid_design_json"] is False
    assert oversized["input_board_dimensions"]["board_w_mm"]["actual_mm"] == 300
    assert oversized["electrical_status"] == "not_measured"


def test_held_back_protocol_is_distinct_and_seeded():
    from power_pcb.benchmarks import get_audit_specs, get_holdout_specs, get_seed_specs
    from power_pcb.one_shot.protocol import final_specs, near_training_spec

    cases = final_specs()
    existing = get_seed_specs() + get_holdout_specs() + get_audit_specs()
    assert len(cases) == len({case.spec_id for case in cases}) == 12
    assert cases == final_specs()
    assert all(not near_training_spec(case, other) for case in cases for other in existing)
    assert all(not near_training_spec(case, other) for i, case in enumerate(cases) for other in cases[:i])
