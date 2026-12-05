"""Generate sample PCB drawings (SVG + .kicad_pcb) and verify evolft TaskSpec integration."""

from __future__ import annotations

import json
from pathlib import Path

from power_pcb.task import PowerPcbTask


def main() -> None:
    task = PowerPcbTask(
        snapshot_dir=Path("runs/pcb_demo"),
        snapshot_every_n=1,
        backend="auto",
        skip_sim_on_drc_fail=False,
    )
    problem = next(p for p in task.get_holdout() if p.id == "holdout_l2_20v_5v_5a")

    gen0_naive = {
        "topology": "sync_buck",
        "f_sw_khz": 350.0,
        "board_w_mm": 31.0,
        "board_h_mm": 22.0,
        "inductor_uh": 6.8,
        "c_in_uf": 22.0,
        "c_out_uf": 100.0,
        "c_out_type": "electrolytic",
        "trace_width_mm": 1.4,
        "snubber_enabled": False,
        "snubber_r_ohm": 10.0,
        "snubber_c_nf": 2.2,
        "duty_trim": 0.0,
        "mosfet_rds_mohm": 14.0,
        "placements": {
            "Cin": {"x_mm": 4.5, "y_mm": 4.5, "rot_deg": 0, "side": "top"},
            "Q_hs": {"x_mm": 25.0, "y_mm": 4.5, "rot_deg": 0, "side": "top"},
            "Q_ls": {"x_mm": 25.0, "y_mm": 17.5, "rot_deg": 0, "side": "top"},
            "L1": {"x_mm": 14.5, "y_mm": 11.0, "rot_deg": 0, "side": "top"},
            "Cout": {"x_mm": 5.5, "y_mm": 16.5, "rot_deg": 0, "side": "top"},
        },
        "rationale": "Gen 0 naive wide placement without snubber.",
    }

    gen_n_evolved = {
        "topology": "sync_buck",
        "f_sw_khz": 500.0,
        "board_w_mm": 28.0,
        "board_h_mm": 20.0,
        "inductor_uh": 4.7,
        "c_in_uf": 22.0,
        "c_out_uf": 220.0,
        "c_out_type": "mlcc",
        "trace_width_mm": 2.6,
        "snubber_enabled": True,
        "snubber_r_ohm": 7.5,
        "snubber_c_nf": 3.3,
        "duty_trim": 0.0,
        "mosfet_rds_mohm": 5.5,
        "placements": {
            "Cin": {"x_mm": 4.5, "y_mm": 6.5, "rot_deg": 0, "side": "top"},
            "Q_hs": {"x_mm": 10.0, "y_mm": 5.0, "rot_deg": 0, "side": "top"},
            "Q_ls": {"x_mm": 10.0, "y_mm": 11.0, "rot_deg": 0, "side": "top"},
            "L1": {"x_mm": 18.5, "y_mm": 8.0, "rot_deg": 0, "side": "top"},
            "Cout": {"x_mm": 22.5, "y_mm": 15.5, "rot_deg": 0, "side": "top"},
            "Rsnub": {"x_mm": 10.0, "y_mm": 16.0, "rot_deg": 0, "side": "top"},
            "Csnub": {"x_mm": 13.5, "y_mm": 16.0, "rot_deg": 0, "side": "top"},
        },
        "rationale": "Gen N compact hot-loop + tuned RC snubber + MLCC bank.",
    }

    for label, payload in (("gen0_naive", gen0_naive), ("genN_evolved", gen_n_evolved)):
        result = task.verify(
            problem.prompt, json.dumps(payload), {**problem.metadata, "snapshot_tag": label}
        )
        geometry = result.details.get("geometry", {})
        sim = result.details.get("sim", {})
        svg_path = result.details.get("pcb_snapshot_svg", "no snapshot")
        print(
            f"[{label}] passed={result.passed} score={result.score:.4f} reason={result.reason} "
            f"L_par={geometry.get('l_par_sw_nh', -1):.1f}nH "
            f"Vsw_pk={sim.get('v_sw_peak_v', -1):.1f}V "
            f"eff={sim.get('efficiency', 0):.1%} "
            f"ripple={sim.get('ripple_mv_pp', -1):.1f}mVpp -> {svg_path}"
        )


if __name__ == "__main__":
    main()
