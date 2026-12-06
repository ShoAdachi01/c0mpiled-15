"""Remote entrypoint executed inside Google Colab VM."""

from __future__ import annotations

import importlib
import json
import os
import shutil
import sys
from pathlib import Path

_src_candidates = ["/content/evolft/src"]
if "__file__" in globals():
    _src_candidates.append(str(Path(__file__).resolve().parents[1] / "src"))
for _candidate in _src_candidates:
    if Path(_candidate).is_dir() and _candidate not in sys.path:
        sys.path.insert(0, _candidate)
importlib.invalidate_caches()

from evolft.cli import execute_run  # noqa: E402 - needs sys.path set above
from evolft.types import RunConfig  # noqa: E402


def main() -> None:
    cfg_path = Path(os.environ.get("EVOLFT_CONFIG_PATH", "/content/evolft_run_config.json"))
    config = RunConfig.from_dict(json.loads(cfg_path.read_text(encoding="utf-8")))
    run_dir = Path(config.run_dir)

    # Mirror checkpoints to Google Drive automatically when mounted
    drive_root = Path("/content/drive/MyDrive/evolft_runs")
    drive_mirror_dir: Path | None = None
    if Path("/content/drive/MyDrive").exists():
        drive_mirror_dir = drive_root / run_dir.name
        if not run_dir.exists() and drive_mirror_dir.exists():
            shutil.copytree(drive_mirror_dir, run_dir)
            print(f"[evolft-colab] Restored state from Drive: {drive_mirror_dir}")

    state = execute_run(config)
    print(f"[evolft-colab] Finished run. Final state: {json.dumps(state)}")

    if drive_mirror_dir is not None:
        drive_mirror_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(
            run_dir,
            drive_mirror_dir,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("_trl_*"),
        )
        print(f"[evolft-colab] Mirrored artifacts to Drive: {drive_mirror_dir}")


if __name__ == "__main__":
    main()
