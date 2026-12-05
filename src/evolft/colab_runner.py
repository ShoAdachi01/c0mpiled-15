"""Automated Google Colab GPU runner using google-colab-cli."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import uuid

from evolft.types import RunConfig

DEFAULT_ADC_TOKEN_PATH = Path.home() / ".config" / "colab-cli" / "adc_token.json"


def _colab_env_and_auth_flags() -> tuple[dict[str, str], list[str]]:
    env = dict(os.environ)
    auth_flags: list[str] = []
    if env.get("GOOGLE_APPLICATION_CREDENTIALS"):
        auth_flags = ["--auth=adc"]
    elif DEFAULT_ADC_TOKEN_PATH.exists():
        env["GOOGLE_APPLICATION_CREDENTIALS"] = str(DEFAULT_ADC_TOKEN_PATH)
        auth_flags = ["--auth=adc"]
    return env, auth_flags


def _run_colab_cmd(
    args: list[str],
    *,
    stream_output: bool = False,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    env, auth_flags = _colab_env_and_auth_flags()
    cmd = ["colab", *auth_flags, *args]
    if stream_output:
        return subprocess.run(
            cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            text=True,
            check=check,
        )
    return subprocess.run(
        cmd,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=check,
    )


def _package_workspace(repo_root: Path, out_tar: Path) -> None:
    include_paths = ["pyproject.toml", "README.md", "src", "scripts"]
    with tarfile.open(out_tar, "w:gz") as tf:
        for rel in include_paths:
            full = repo_root / rel
            if not full.exists():
                continue
            tf.add(
                full,
                arcname=rel,
                filter=lambda tarinfo: (
                    None
                    if "__pycache__" in tarinfo.name
                    or tarinfo.name.endswith(".pyc")
                    or "/.git" in tarinfo.name
                    else tarinfo
                ),
            )


def run_on_colab(
    config: RunConfig,
    *,
    repo_root: Path | None = None,
    gpu: str = "A100",
    high_mem: bool = False,
    session_name: str | None = None,
    keep_vm: bool = False,
    allow_gpu_fallback: bool = True,
) -> Path:
    """Provision a Colab GPU VM, run ContinuousFTLoop remotely, download artifacts, and stop VM."""
    if shutil.which("colab") is None:
        raise RuntimeError(
            "google-colab-cli (`colab`) not found on PATH. Install via `uv tool install google-colab-cli`."
        )

    root = (repo_root or Path.cwd()).resolve()
    local_run_dir = Path(config.run_dir).resolve()
    local_run_dir.mkdir(parents=True, exist_ok=True)
    run_name = local_run_dir.name or "default"

    session = session_name or f"evolft-{uuid.uuid4().hex[:6]}"
    session_created = False

    # Prepare remote config (store artifacts cleanly inside /content/evolft/runs/<run_name>)
    remote_config = RunConfig.from_dict(config.to_dict())
    remote_config.run_dir = f"/content/evolft/runs/{run_name}"
    task_path, separator, task_attr = config.task.rpartition(":")
    if separator and task_path.endswith(".py"):
        relative = Path(task_path).resolve().relative_to(root)
        remote_config.task = f"/content/evolft/{relative.as_posix()}:{task_attr}"
    remote_payload = remote_config.to_dict()
    is_power_pcb = "power_pcb" in remote_config.task
    if config.frontier_base_url:
        key = config.frontier_api_key or os.environ.get("OPENAI_API_KEY")
        if key:
            remote_payload["frontier_api_key"] = key

    with tempfile.TemporaryDirectory(prefix="evolft_colab_") as tmpdir_str:
        tmpdir = Path(tmpdir_str)
        src_tar = tmpdir / "evolft_src.tar.gz"
        cfg_json = tmpdir / "run_config.json"
        bootstrap_py = tmpdir / "colab_bootstrap.py"
        package_py = tmpdir / "colab_package.py"
        artifacts_tar = tmpdir / "evolft_artifacts.tar.gz"

        _package_workspace(root, src_tar)
        cfg_json.write_text(
            json.dumps(remote_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        bootstrap_py.write_text(
            f"""import importlib.util
import os
import shutil
import subprocess
import sys

def run(cmd):
    print(f"[colab-setup] $ {{' '.join(cmd)}}", flush=True)
    subprocess.run(cmd, check=True)

run(["nvidia-smi"])
if shutil.which("ngspice") is None and shutil.which("apt-get") is not None:
    subprocess.run(["apt-get", "-qq", "update"], check=False)
    subprocess.run(["apt-get", "-qq", "install", "-y", "ngspice"], check=False)
if {is_power_pcb!r} and shutil.which("ngspice") is None:
    raise RuntimeError("Colab power_pcb runs require ngspice on PATH. The bootstrap could not find it.")
os.makedirs("/content/evolft", exist_ok=True)
run(["tar", "-xzf", "/content/evolft_src.tar.gz", "-C", "/content/evolft"])

needed = ["unsloth", "trl", "datasets", "peft", "accelerate", "bitsandbytes"]
missing = [pkg for pkg in needed if importlib.util.find_spec(pkg) is None]
if missing:
    print(f"[colab-setup] Installing missing GPU deps: {{missing}}", flush=True)
    run([
        sys.executable, "-m", "pip", "install", "-q",
        "unsloth", "trl>=0.15.0", "datasets>=3.0.0",
        "peft>=0.14.0", "accelerate>=1.0.0", "bitsandbytes>=0.45.0"
    ])
else:
    print("[colab-setup] GPU dependencies already installed.", flush=True)

run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "/content/evolft"])
""",
            encoding="utf-8",
        )

        package_py.write_text(
            f"""import os
import tarfile

run_dir = {remote_config.run_dir!r}
out_tar = "/content/evolft_artifacts.tar.gz"
with tarfile.open(out_tar, "w:gz") as tf:
    for root, dirs, files in os.walk(run_dir):
        # Skip intermediate TRL trainer checkpoints to keep download crisp
        dirs[:] = [d for d in dirs if not d.startswith("_trl_")]
        for fn in files:
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, run_dir)
            tf.add(full, arcname=rel)
print(f"[colab-package] Packed {{out_tar}} ({{os.path.getsize(out_tar)}} bytes)", flush=True)
""",
            encoding="utf-8",
        )

        try:
            requested = (gpu or "A100").upper()
            fallback_order = [requested]
            if allow_gpu_fallback and requested != "CPU":
                fallback_order.extend(gpu for gpu in ("A100", "L4", "T4") if gpu != requested)

            last_err = ""
            for idx_gpu, cand_gpu in enumerate(fallback_order):
                try_session = session if idx_gpu == 0 else f"{session}-{cand_gpu.lower()}"
                new_args = ["new", "-s", try_session]
                if cand_gpu and cand_gpu.lower() != "cpu":
                    new_args.extend(["--gpu", cand_gpu])
                if high_mem:
                    new_args.append("--high-mem")

                print(f"[evolft] Provisioning Colab session '{try_session}' (gpu={cand_gpu})...")
                res = _run_colab_cmd(new_args, check=False)
                if res.returncode == 0:
                    session = try_session
                    session_created = True
                    break
                last_err = res.stderr or res.stdout or f"exit={res.returncode}"
                if idx_gpu + 1 < len(fallback_order):
                    print(f"[evolft] GPU '{cand_gpu}' unavailable ({last_err.strip()}); trying next fallback...")

            if not session_created:
                raise RuntimeError(
                    f"Failed to provision Colab session '{session}' across {fallback_order}:\n{last_err}"
                )
            print(f"[evolft] Session '{session}' ready. Uploading workspace...")

            _run_colab_cmd(["upload", "-s", session, str(src_tar), "/content/evolft_src.tar.gz"])
            _run_colab_cmd(["upload", "-s", session, str(cfg_json), "/content/evolft_run_config.json"])

            print("[evolft] Installing dependencies and setting up evolft on Colab VM...")
            _run_colab_cmd(
                ["exec", "-s", session, "--timeout", "0", "-f", str(bootstrap_py)],
                stream_output=True,
            )

            print("[evolft] Starting Continuous FT Loop on Colab GPU...")
            entrypoint = root / "scripts" / "colab_entrypoint.py"
            snapshot_dir = os.environ.get(
                "POWER_PCB_SNAPSHOT_DIR", f"{remote_config.run_dir}/pcb_snapshots"
            )
            backend_args = ["--env", "POWER_PCB_BACKEND=ngspice"] if is_power_pcb else []
            _run_colab_cmd(
                [
                    "exec",
                    "-s",
                    session,
                    "--timeout",
                    "0",
                    "--env",
                    "EVOLFT_CONFIG_PATH=/content/evolft_run_config.json",
                    "--env",
                    f"POWER_PCB_SNAPSHOT_DIR={snapshot_dir}",
                    *backend_args,
                    "-f",
                    str(entrypoint),
                ],
                stream_output=True,
            )

            print("[evolft] Packaging and downloading artifacts...")
            _run_colab_cmd(
                ["exec", "-s", session, "--timeout", "0", "-f", str(package_py)],
                stream_output=True,
            )
            _run_colab_cmd(
                ["download", "-s", session, "/content/evolft_artifacts.tar.gz", str(artifacts_tar)]
            )

            with tarfile.open(artifacts_tar, "r:gz") as tf:
                tf.extractall(local_run_dir, filter="data")

            print(f"[evolft] Artifacts downloaded to {local_run_dir}")
        finally:
            if session_created and not keep_vm:
                print(f"[evolft] Stopping Colab session '{session}' to release GPU credits...")
                stop_res = _run_colab_cmd(["stop", "-s", session], check=False)
                if stop_res.returncode != 0:
                    print(
                        f"[evolft] Warning: failed to stop session '{session}': "
                        f"{stop_res.stderr or stop_res.stdout}",
                        file=sys.stderr,
                    )

    return local_run_dir
