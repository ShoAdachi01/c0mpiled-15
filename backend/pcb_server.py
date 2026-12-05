from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.gerber_parser import build_ti_pmp23340_svg
from backend.kicad_parser import parse_kicad_pcb
from power_pcb.task import PowerPcbTask

ROOT_DIR = Path(__file__).resolve().parent.parent
SNAPSHOT_DIR = ROOT_DIR / "runs" / "pcb_demo"
DC_PCB_PATH = ROOT_DIR / "runs" / "dc_pcb" / "atx48.kicad_pcb"
TI_GERBER_DIR = ROOT_DIR / "runs" / "dc_pcb" / "pmp23340" / "Gerber_NCdrills_IPC"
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

    dc_board = parse_kicad_pcb(DC_PCB_PATH) if DC_PCB_PATH.exists() else None

    # Pre-generate 5 progressive TI PMP23340 SVGs
    stage_svgs: dict[int, str] = {}
    if TI_GERBER_DIR.exists():
        for st in range(5):
            svg_file = SNAPSHOT_DIR / f"pmp23340_gen{st}.svg"
            svg_txt, _, _ = build_ti_pmp23340_svg(TI_GERBER_DIR, st, st == 4, 1.5 - st * 0.22)
            svg_file.write_text(svg_txt)
            stage_svgs[st] = f"/snapshots/{svg_file.name}"

    results = []
    for stage, item in enumerate(GENERATIONS):
        design = item["design"]
        res = task.verify(
            problem.prompt, json.dumps(design), {**problem.metadata, "snapshot_tag": f"design_{stage + 1}"}
        )
        geom = res.details.get("geometry", {})
        sim = res.details.get("sim", {})
        glb_path = SNAPSHOT_DIR / f"atx48_s{stage}.glb"
        glb_url = f"/snapshots/{glb_path.name}" if glb_path.exists() else "/snapshots/atx48_kicad.glb"
        results.append(
            {
                "gen": stage,
                "label": f"Design {stage + 1}",
                "title": item["title"],
                "change": item["change"],
                "passed": res.passed,
                "score": round(res.score, 4),
                "reason": res.reason,
                "glb_url": glb_url,
                "svg_url": stage_svgs.get(stage, ""),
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
        "dc_board": dc_board,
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
