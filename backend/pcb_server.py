from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from power_pcb.task import PowerPcbTask

ROOT_DIR = Path(__file__).resolve().parent.parent
SNAPSHOT_DIR = ROOT_DIR / "runs" / "pcb_demo"
SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="evolft · PowerPCB Evolution Demo", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
    allow_methods=["GET"],
)
app.mount("/snapshots", StaticFiles(directory=str(SNAPSHOT_DIR)), name="snapshots")

# Hand-written example designs. They are scored by the simulator; they are not training results.
GENERATIONS: list[dict[str, Any]] = json.loads((Path(__file__).with_name("demo_generations.json")).read_text())


def evaluate_all() -> dict[str, Any]:
    task = PowerPcbTask(
        snapshot_dir=SNAPSHOT_DIR,
        snapshot_every_n=1,
        backend="auto",
        skip_sim_on_drc_fail=False,
    )
    problem = next(p for p in task.get_seeds() if p.id == "seed_l1_12v_5v_3a")
    spec = problem.metadata["power_spec"]
    p_out_w = spec["vout_target_v"] * spec["i_load_a"]

    results = []
    for stage, item in enumerate(GENERATIONS):
        design = item["design"]
        res = task.verify(
            problem.prompt, json.dumps(design), {**problem.metadata, "snapshot_tag": f"design_{stage + 1}"}
        )
        geom = res.details.get("geometry", {})
        sim = res.details.get("sim", {})
        snapshot = res.details.get("pcb_snapshot_svg")
        svg_url = f"/snapshots/{Path(snapshot).name}" if snapshot else ""
        results.append(
            {
                "gen": stage,
                "label": f"Design {stage + 1}",
                "title": item["title"],
                "change": item["change"],
                "passed": res.passed,
                "score": round(res.score, 4),
                "reason": res.reason,
                "svg_url": svg_url,
                "board_mm": f"{design['board_w_mm']:.0f} × {design['board_h_mm']:.0f} mm",
                "efficiency_pct": round(float(sim.get("efficiency", 0.0)) * 100, 2),
                "loss_w": round(float(sim.get("losses", {}).get("total_w", 0.0)), 3),
                "l_par_nh": round(float(geom.get("l_par_sw_nh", 0.0)), 1),
                "ripple_mv": round(float(sim.get("ripple_mv_pp", 0.0)), 1),
                "v_sw_peak_v": round(float(sim.get("v_sw_peak_v", 0.0)), 1),
                "transient_drop_mv": round(float(sim.get("transient_drop_mv", 0.0)), 1),
                "drc_violations": int(geom.get("num_violations", 0)),
                "design": design,
            }
        )

    return {
        "spec": {
            "name": spec["name"],
            "vin_v": spec["vin_v"],
            "vout_v": spec["vout_target_v"],
            "i_load_a": spec["i_load_a"],
            "p_out_w": p_out_w,
        },
        "generations": results,
    }


@cache
def cached_evolution() -> dict[str, Any]:
    """Run the demo evaluation once, on first request, and reuse it."""
    return evaluate_all()


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "generations": len(cached_evolution()["generations"])}


@app.get("/api/pcb/evolution")
def get_evolution() -> dict[str, Any]:
    return cached_evolution()
