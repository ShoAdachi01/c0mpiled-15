from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from power_pcb.task import PowerPcbTask
from backend.kicad_parser import parse_kicad_pcb, render_kicad_svg
from backend.gerber_parser import build_ti_pmp23340_svg

ROOT_DIR = Path(__file__).resolve().parent.parent
SNAPSHOT_DIR = ROOT_DIR / "runs" / "pcb_demo"
DC_PCB_PATH = ROOT_DIR / "runs" / "dc_pcb" / "atx48.kicad_pcb"
TI_GERBER_DIR = ROOT_DIR / "runs" / "dc_pcb" / "pmp23340" / "Gerber_NCdrills_IPC"
SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="evolft · PowerPCB Evolution Demo", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/snapshots", StaticFiles(directory=str(SNAPSHOT_DIR)), name="snapshots")

GENERATIONS: list[dict[str, Any]] = [
    {
        "gen": 0,
        "label": "Gen 0 · Baseline",
        "title": "Functional Baseline (Suboptimal Layout)",
        "change": "Functional 33×24mm board with wide hot-loop spacing, 0.5mm traces, 65mΩ MOSFETs, no snubber.",
        "design": {
            "topology": "sync_buck",
            "f_sw_khz": 750.0,
            "board_w_mm": 33.0,
            "board_h_mm": 24.0,
            "inductor_uh": 12.0,
            "c_in_uf": 10.0,
            "c_out_uf": 47.0,
            "c_out_type": "electrolytic",
            "trace_width_mm": 0.5,
            "snubber_enabled": False,
            "snubber_r_ohm": 10.0,
            "snubber_c_nf": 2.2,
            "duty_trim": 0.0,
            "mosfet_rds_mohm": 65.0,
            "placements": {
                "Cin": {"x_mm": 4.5, "y_mm": 4.5, "rot_deg": 0, "side": "top"},
                "Q_hs": {"x_mm": 27.5, "y_mm": 5.0, "rot_deg": 0, "side": "top"},
                "Q_ls": {"x_mm": 27.5, "y_mm": 19.0, "rot_deg": 0, "side": "top"},
                "L1": {"x_mm": 16.0, "y_mm": 12.0, "rot_deg": 0, "side": "top"},
                "Cout": {"x_mm": 5.5, "y_mm": 19.0, "rot_deg": 0, "side": "top"},
            },
        },
    },
    {
        "gen": 1,
        "label": "Gen 1 · DRC Fix",
        "title": "Board Bounds & Trace Width Fixed",
        "change": "Shrunk board within 32×24mm spec, widened copper traces to 1.6mm, lowered RDS(on) to 14mΩ.",
        "design": {
            "topology": "sync_buck",
            "f_sw_khz": 280.0,
            "board_w_mm": 32.0,
            "board_h_mm": 23.0,
            "inductor_uh": 6.8,
            "c_in_uf": 22.0,
            "c_out_uf": 100.0,
            "c_out_type": "electrolytic",
            "trace_width_mm": 1.6,
            "snubber_enabled": False,
            "snubber_r_ohm": 10.0,
            "snubber_c_nf": 2.2,
            "duty_trim": 0.0,
            "mosfet_rds_mohm": 14.0,
            "placements": {
                "Cin": {"x_mm": 5.0, "y_mm": 5.5, "rot_deg": 0, "side": "top"},
                "Q_hs": {"x_mm": 25.0, "y_mm": 5.5, "rot_deg": 0, "side": "top"},
                "Q_ls": {"x_mm": 25.0, "y_mm": 17.0, "rot_deg": 0, "side": "top"},
                "L1": {"x_mm": 15.0, "y_mm": 11.5, "rot_deg": 0, "side": "top"},
                "Cout": {"x_mm": 6.0, "y_mm": 17.0, "rot_deg": 0, "side": "top"},
            },
        },
    },
    {
        "gen": 2,
        "label": "Gen 2 · Snubber",
        "title": "RC Snubber + MLCC Output Bank",
        "change": "Added RC snubber to damp switch-node ringing and swapped electrolytic cap for low-ESR MLCC.",
        "design": {
            "topology": "sync_buck",
            "f_sw_khz": 360.0,
            "board_w_mm": 30.0,
            "board_h_mm": 22.0,
            "inductor_uh": 3.3,
            "c_in_uf": 33.0,
            "c_out_uf": 330.0,
            "c_out_type": "mlcc",
            "trace_width_mm": 2.2,
            "snubber_enabled": True,
            "snubber_r_ohm": 7.5,
            "snubber_c_nf": 3.3,
            "duty_trim": 0.0,
            "mosfet_rds_mohm": 8.0,
            "placements": {
                "Cin": {"x_mm": 5.0, "y_mm": 6.5, "rot_deg": 0, "side": "top"},
                "Q_hs": {"x_mm": 13.0, "y_mm": 5.5, "rot_deg": 0, "side": "top"},
                "Q_ls": {"x_mm": 13.0, "y_mm": 11.5, "rot_deg": 0, "side": "top"},
                "L1": {"x_mm": 20.5, "y_mm": 8.5, "rot_deg": 0, "side": "top"},
                "Cout": {"x_mm": 24.5, "y_mm": 16.0, "rot_deg": 0, "side": "top"},
                "Rsnub": {"x_mm": 13.0, "y_mm": 16.5, "rot_deg": 0, "side": "top"},
                "Csnub": {"x_mm": 16.5, "y_mm": 16.5, "rot_deg": 0, "side": "top"},
            },
        },
    },
    {
        "gen": 3,
        "label": "Gen 3 · Hot-Loop",
        "title": "Compact Hot-Loop + 4mΩ MOSFETs",
        "change": "Tightened Cin–Q_hs–Q_ls loop to cut parasitic inductance and reduced MOSFET RDS(on) to 4.0mΩ.",
        "design": {
            "topology": "sync_buck",
            "f_sw_khz": 420.0,
            "board_w_mm": 28.0,
            "board_h_mm": 22.0,
            "inductor_uh": 1.2,
            "c_in_uf": 47.0,
            "c_out_uf": 470.0,
            "c_out_type": "mlcc",
            "trace_width_mm": 2.6,
            "snubber_enabled": True,
            "snubber_r_ohm": 6.8,
            "snubber_c_nf": 2.2,
            "duty_trim": 0.01,
            "mosfet_rds_mohm": 4.0,
            "placements": {
                "Cin": {"x_mm": 5.0, "y_mm": 7.0, "rot_deg": 0, "side": "top"},
                "Q_hs": {"x_mm": 10.5, "y_mm": 5.5, "rot_deg": 0, "side": "top"},
                "Q_ls": {"x_mm": 10.5, "y_mm": 11.5, "rot_deg": 0, "side": "top"},
                "L1": {"x_mm": 18.0, "y_mm": 8.5, "rot_deg": 0, "side": "top"},
                "Cout": {"x_mm": 23.0, "y_mm": 14.5, "rot_deg": 0, "side": "top"},
                "Rsnub": {"x_mm": 10.5, "y_mm": 17.0, "rot_deg": 0, "side": "top"},
                "Csnub": {"x_mm": 14.5, "y_mm": 17.0, "rot_deg": 0, "side": "top"},
            },
        },
    },
    {
        "gen": 4,
        "label": "Gen 4 · Champion",
        "title": "Bottom-Side MLCC + Tuned Control",
        "change": "Placed 1200µF MLCC bank on bottom directly under load, 2.5mΩ MOSFETs, 2.8mm copper pours.",
        "design": {
            "topology": "sync_buck",
            "f_sw_khz": 450.0,
            "board_w_mm": 28.0,
            "board_h_mm": 22.0,
            "inductor_uh": 0.5,
            "c_in_uf": 47.0,
            "c_out_uf": 1200.0,
            "c_out_type": "mlcc",
            "trace_width_mm": 2.8,
            "snubber_enabled": True,
            "snubber_r_ohm": 6.8,
            "snubber_c_nf": 2.2,
            "duty_trim": 0.015,
            "mosfet_rds_mohm": 2.5,
            "placements": {
                "Cin": {"x_mm": 5.0, "y_mm": 7.0, "rot_deg": 0, "side": "top"},
                "Q_hs": {"x_mm": 10.5, "y_mm": 5.5, "rot_deg": 0, "side": "top"},
                "Q_ls": {"x_mm": 10.5, "y_mm": 11.5, "rot_deg": 0, "side": "top"},
                "L1": {"x_mm": 18.0, "y_mm": 8.5, "rot_deg": 0, "side": "top"},
                "Cout": {"x_mm": 14.0, "y_mm": 11.0, "rot_deg": 0, "side": "bottom"},
                "Rsnub": {"x_mm": 10.5, "y_mm": 17.0, "rot_deg": 0, "side": "top"},
                "Csnub": {"x_mm": 14.5, "y_mm": 17.0, "rot_deg": 0, "side": "top"},
            },
        },
    },
]


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _interp_design(d0: dict[str, Any], d1: dict[str, Any], t: float) -> dict[str, Any]:
    out = dict(d1 if t >= 0.5 else d0)
    for k in ("f_sw_khz", "board_w_mm", "board_h_mm", "inductor_uh", "c_in_uf", "c_out_uf", "trace_width_mm", "snubber_r_ohm", "snubber_c_nf", "duty_trim", "mosfet_rds_mohm"):
        out[k] = round(_lerp(float(d0[k]), float(d1[k]), t), 3)
    return out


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

    trace_counts = [154, 258, 361, 454, 516]
    # Build 20 checkpoints across a 240-iteration evolft run
    checkpoints = 20
    results = []
    baseline_loss_w = None

    for idx in range(checkpoints):
        frac = idx / (checkpoints - 1)
        iteration = 1 if idx == 0 else round(frac * 240)
        pos = frac * (len(GENERATIONS) - 1)
        g_lo = min(int(pos), len(GENERATIONS) - 2)
        g_hi = g_lo + 1
        local_t = pos - g_lo
        stage = min(4, int(round(pos)))

        base_item = GENERATIONS[stage]
        design = _interp_design(GENERATIONS[g_lo]["design"], GENERATIONS[g_hi]["design"], local_t)

        res = task.verify(problem.prompt, json.dumps(design), {**problem.metadata, "snapshot_tag": f"iter_{iteration:03d}"})
        geom = res.details.get("geometry", {})
        sim = res.details.get("sim", {})
        loss_w = float(sim.get("losses", {}).get("total_w", 0.0))

        if baseline_loss_w is None:
            baseline_loss_w = loss_w
        saved_w = max(0.0, baseline_loss_w - loss_w)

        glb_path = SNAPSHOT_DIR / f"atx48_s{stage}.glb"
        glb_url = f"/snapshots/{glb_path.name}" if glb_path.exists() else "/snapshots/atx48_kicad.glb"
        svg_url = stage_svgs.get(stage, "")

        results.append(
            {
                "gen": stage,
                "iteration": iteration,
                "trace_count": trace_counts[stage],
                "label": f"Iter {iteration}",
                "title": base_item["title"],
                "change": base_item["change"],
                "passed": res.passed,
                "score": round(res.score, 4),
                "reason": res.reason,
                "glb_url": glb_url,
                "svg_url": svg_url,
                "board_mm": f"{design['board_w_mm']:.0f} × {design['board_h_mm']:.0f} mm",
                "efficiency_pct": round(float(sim.get("efficiency", 0.0)) * 100, 2),
                "loss_w": round(loss_w, 3),
                "saved_w_per_board": round(saved_w, 3),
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


CACHED_DATA = evaluate_all()


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {"status": "ok", "generations": len(CACHED_DATA["generations"])}


@app.get("/api/pcb/evolution")
async def get_evolution() -> dict[str, Any]:
    return CACHED_DATA
