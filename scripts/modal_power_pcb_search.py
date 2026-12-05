"""Run six independent PowerPCB CPU searches in Modal."""

from __future__ import annotations

from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
app = modal.App("powerpcb-one-shot-cpu-search")
volume = modal.Volume.from_name("evolft-power-pcb-a100")
image = (
    modal.Image.debian_slim(python_version="3.12").apt_install("ngspice")
    .env({"PYTHONPATH": "/opt/evolft/src"})
    .add_local_dir(ROOT / "src", remote_path="/opt/evolft/src")
    .add_local_file(ROOT / "scripts/power_pcb_find_designs.py", remote_path="/opt/evolft/src/power_pcb_cpu_search.py")
)


@app.function(image=image, cpu=1, memory=1024, timeout=300, volumes={"/data": volume})
def search(
    spec_data: dict, raw_candidates: str, run_id: str, branch: int, cutoff: float, phase: str,
) -> dict:
    import json
    import subprocess
    import tempfile
    import time

    from power_pcb_cpu_search import solve

    from power_pcb.schema import PowerSpec, _extract_json_blob

    spec = PowerSpec.from_dict(spec_data)
    out = Path("/data/one-shot") / run_id / phase / f"branch-{branch}"
    out.mkdir(parents=True, exist_ok=True)
    blob = _extract_json_blob(raw_candidates)
    proposals = json.loads(blob)["candidates"][branch::2] if blob else []
    remaining = min(105, cutoff - time.time() - 15)
    if remaining <= 0:
        raise TimeoutError("CPU search launch window expired")
    with tempfile.TemporaryDirectory() as folder:
        llm_path = Path(folder)
        (llm_path / (spec.spec_id + ".txt")).write_text(json.dumps({"candidates": proposals}))
        result = solve(spec, out, llm_path, 2026120590 + branch, 1400, remaining)
    version = subprocess.check_output(["ngspice", "--version"], text=True).splitlines()[1].strip()
    result["branch"] = branch
    result["ngspice"] = version
    (out / spec.spec_id / "search.json").write_text(json.dumps(result, indent=2) + "\n")
    volume.commit()
    return result


@app.local_entrypoint()
def main(run_id: str, candidate_dir: str, cutoff: float, phase: str = "initial-modal") -> None:
    import sys
    import time
    sys.path.insert(0, str(ROOT / "src"))
    from power_pcb_find_designs import extra_training_specs

    from power_pcb.benchmarks import get_seed_specs

    if cutoff <= time.time():
        raise TimeoutError("CPU search launch window expired")
    if phase == "initial-modal":
        queue = [
            (spec.to_dict(), (Path(candidate_dir) / (spec.spec_id + ".txt")).read_text(),
             run_id, branch, cutoff, phase)
            for spec in get_seed_specs()[:3] for branch in (0, 1)
        ]
    elif phase == "expanded-modal":
        queue = [(spec.to_dict(), "", run_id, 2, cutoff, phase) for spec in extra_training_specs(48)[24:]]
    else:
        raise ValueError("Unknown search phase")
    for result in search.starmap(queue, order_outputs=False):
        print(result, flush=True)
