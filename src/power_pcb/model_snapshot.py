"""Resolve the exact pinned Gemma weights and tokenizer before starting a worker."""

from __future__ import annotations

import json
from pathlib import Path

GEMMA_REVISION = "6f10b2aa522ba471321d8246fd71a3dfa8c5b9a2"


def model_snapshot(model: str, revision: str) -> str:
    """Get a complete immutable Hub snapshot and return its local path."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    def complete(path: Path) -> bool:
        if not (path / "config.json").is_file() or not (path / "tokenizer_config.json").is_file():
            return False
        if not any((path / name).is_file() for name in ("tokenizer.json", "tokenizer.model")):
            return False
        index = path / "model.safetensors.index.json"
        weights = (
            set(json.loads(index.read_text())["weight_map"].values()) if index.is_file() else {"model.safetensors"}
        )
        return bool(weights) and all((path / name).is_file() for name in weights)

    try:
        path = Path(snapshot_download(model, revision=revision, local_files_only=True))
        if path.name == revision and complete(path):
            return str(path)
    except LocalEntryNotFoundError:
        pass
    path = Path(
        snapshot_download(
            model,
            revision=revision,
            allow_patterns=["*.json", "*.safetensors", "*.model", "*.jinja"],
        )
    )
    if path.name != revision or not complete(path):
        raise RuntimeError("Model snapshot is incomplete or does not match the preregistered revision")
    return str(path)
