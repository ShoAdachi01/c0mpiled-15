"""Persistence for run checkpoints, the training buffer, and the dashboard."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from evolft.buffer import TrainingBuffer
from evolft.types import GenerationRecord, RunConfig


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    _atomic_write_text(
        path,
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
    )


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


class RunStorage:
    """Manages persistent artifacts in `run_dir` for resume and visualization."""

    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.adapters_dir = self.run_dir / "adapters"
        self.adapters_dir.mkdir(parents=True, exist_ok=True)

        self.config_path = self.run_dir / "config.json"
        self.state_path = self.run_dir / "state.json"
        self.ledger_path = self.run_dir / "ledger.jsonl"
        self.dashboard_path = self.run_dir / "dashboard.html"

        self.buffer_path = self.run_dir / "buffer.json"

    def save_config(self, config: RunConfig) -> None:
        _atomic_write_json(self.config_path, config.to_dict())

    def load_config(self) -> RunConfig | None:
        raw = _load_json(self.config_path)
        if raw is None:
            return None
        return RunConfig.from_dict(raw)

    def save_state(self, state: dict[str, Any]) -> None:
        _atomic_write_json(self.state_path, state)

    def load_state(self) -> dict[str, Any] | None:
        return _load_json(self.state_path)

    def save_buffer(self, buffer: TrainingBuffer) -> None:
        _atomic_write_json(self.buffer_path, buffer.to_dict())

    def load_buffer(self) -> TrainingBuffer:
        return TrainingBuffer.from_dict(_load_json(self.buffer_path) or {})

    def append_generation(self, record: GenerationRecord) -> None:
        previous = self.ledger_path.read_text(encoding="utf-8") if self.ledger_path.exists() else ""
        last_line = previous.strip().splitlines()[-1] if previous.strip() else None
        if last_line and int(json.loads(last_line)["generation"]) >= record.generation:
            return
        line = json.dumps(record.to_dict(), ensure_ascii=False) + "\n"
        _atomic_write_text(self.ledger_path, previous + line)

    def load_generations(self) -> list[GenerationRecord]:
        if not self.ledger_path.exists():
            return []
        records: list[GenerationRecord] = []
        for raw in self.ledger_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line:
                continue
            records.append(GenerationRecord.from_dict(json.loads(line)))
        return records

    def write_dashboard(self, html: str) -> Path:
        _atomic_write_text(self.dashboard_path, html)
        return self.dashboard_path
