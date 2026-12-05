from __future__ import annotations

from pathlib import Path

from evolft.dashboard import load_dashboard_payload, render_dashboard_html
from evolft.engine import ContinuousFTLoop
from evolft.storage import RunStorage
from evolft.tasks.json_extract import JsonExtractTask
from evolft.trainer import MockTrainer
from evolft.types import RunConfig


def test_dashboard_renders_champion_buffer_cycle_and_verification_failures(tmp_path: Path) -> None:
    config = RunConfig(trainer="mock", generations=2, frontier_api_key="test-secret")
    storage = RunStorage(tmp_path)
    ContinuousFTLoop(config, JsonExtractTask(), MockTrainer(config), storage).run()

    static = storage.dashboard_path.read_text()
    assert "<svg" in static
    for text in ("Champion holdout", "GRPO problems", "SFT examples", "Frontier passes", "promoted"):
        assert text in static
    assert "test-secret" not in static
    assert "/api/state" not in static
    assert "/api/state" in render_dashboard_html(tmp_path, live_poll=True)
    payload = load_dashboard_payload(tmp_path)
    assert set(payload) == {"config", "state", "generations", "buffer"}
    assert payload["state"]["current_generation"] == 2
    assert [row["generation"] for row in payload["generations"]] == [1, 2]
    assert payload["buffer"]["failure_reasons"]


def test_empty_dashboard_renders_placeholder(tmp_path: Path) -> None:
    html = render_dashboard_html(tmp_path)
    assert "Waiting for the first cycle." in html
    assert "No failures recorded." in html
