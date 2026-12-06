from __future__ import annotations

import json
from pathlib import Path

import pytest
from toy_tasks import ArithmeticTask

from evolft.buffer import TrainingBuffer
from evolft.engine import ContinuousFTLoop
from evolft.storage import RunStorage
from evolft.trainer import MockTrainer
from evolft.types import GenerationRecord, RunConfig


def test_run_artifacts_round_trip_without_credentials(tmp_path: Path) -> None:
    storage = RunStorage(tmp_path)
    config = RunConfig(trainer="mock", run_dir=str(tmp_path), frontier_api_key="secret")
    buffer = TrainingBuffer(explore_progress={"cycle": 1, "explore_rounds": 2})
    record = GenerationRecord(
        generation=1,
        timestamp="2026-01-01",
        trainer_mode="mock",
        model_name="test",
        num_train_problems=0,
        train_mean_reward=0,
        train_pass_rate=0,
        champion_score_before=0.5,
        challenger_score=None,
        promoted=False,
        gate_reason="insufficient_training_data",
        top_failure_reasons=[("mismatch", 2)],
    )
    storage.save_config(config)
    storage.save_state({"current_generation": 1, "champion_score": 0.5})
    storage.save_buffer(buffer)
    storage.append_generation(record)
    storage.append_generation(record)
    storage.write_dashboard("<h1>Dashboard</h1>")

    assert {path.name for path in tmp_path.iterdir()} == {
        "config.json",
        "state.json",
        "buffer.json",
        "ledger.jsonl",
        "adapters",
        "dashboard.html",
    }
    assert storage.load_config().to_dict() == config.to_dict()
    assert "secret" not in storage.config_path.read_text()
    assert storage.load_state() == {"current_generation": 1, "champion_score": 0.5}
    assert storage.load_buffer() == buffer
    assert storage.load_generations() == [record]
    assert len(storage.ledger_path.read_text().splitlines()) == 1


def test_committed_cycle_can_replay_buffer_and_ledger_writes(tmp_path: Path, monkeypatch) -> None:
    storage = RunStorage(tmp_path)
    config = RunConfig(trainer="mock", generations=1)
    task = ArithmeticTask()
    save_buffer = storage.save_buffer

    def interrupt_after_commit(buffer):
        if storage.load_state()["current_generation"] == 1:
            raise OSError("interrupted after commit")
        save_buffer(buffer)

    with monkeypatch.context() as patch:
        patch.setattr(storage, "save_buffer", interrupt_after_commit)
        with pytest.raises(OSError, match="interrupted after commit"):
            ContinuousFTLoop(config, task, MockTrainer(config), storage).run()

    assert storage.load_state()["champion_gen"] == 1
    assert storage.load_buffer().last_consumed_cycle == 0
    assert storage.load_generations() == []

    state = ContinuousFTLoop(config, task, MockTrainer(config), storage).run()
    assert state["current_generation"] == 1
    assert storage.load_buffer().last_consumed_cycle == 1
    assert storage.load_buffer().explore_progress == {}
    assert storage.load_generations()[0].promoted

    adapter = tmp_path / state["champion_adapter_path"] / "mock_adapter.json"
    assert json.loads(adapter.read_text())["skill"] > 0.35
