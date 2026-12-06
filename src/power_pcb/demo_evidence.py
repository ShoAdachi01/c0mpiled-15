"""Export PowerPCB results and the inputs needed to reproduce their measurements."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from evolft.types import Problem
from power_pcb.benchmarks import resolve_spec
from power_pcb.experiment_trace import write_json
from power_pcb.geometry import DRC_SEVERITY_FIELDS
from power_pcb.renderer import export_kicad_pcb, render_pcb_svg
from power_pcb.schema import PowerSpec, board_dimension_feedback, load_design_object
from power_pcb.scoring import evaluate_design


def measure_answer(
    problem: Problem, completion: str | None, path: Path, *, reason: str = "", strict: bool = False
) -> dict:
    path.mkdir(parents=True, exist_ok=True)
    frozen_spec = (problem.metadata or {}).get("power_spec")
    if strict and isinstance(frozen_spec, dict):
        spec = PowerSpec.from_dict(frozen_spec)
    else:
        spec = resolve_spec(problem.prompt, problem.metadata)
    write_json(path / "spec.json", spec.to_dict())
    (path / "prompt.txt").write_text(problem.prompt, encoding="utf-8")
    row: dict[str, Any] = {"problem_id": problem.id}
    if completion is None:
        row.update(status="pending" if not reason else "no_answer", reason=reason)
        write_json(path / "metrics.json", row)
        return row

    (path / "answer.txt").write_text(completion, encoding="utf-8")
    result = evaluate_design(spec, completion, backend="ngspice", artifacts_dir=path, strict=strict)
    geometry, design, sim = result.geometry, result.design, result.sim
    measurable = bool(sim and sim.converged and sim.backend == "ngspice")
    row.update(
        status="scored",
        reason=result.reason,
        score=result.score,
        passed=result.passed,
        stages={
            "valid_design_json": design is not None,
            "drc_passed": bool(geometry and geometry.drc_passed),
            "ngspice_converged": measurable,
            "all_specs_passed": result.passed,
        },
        drc_violations=[v.to_dict() for v in geometry.violations] if geometry else [],
        electrical_status="measured" if measurable else "not_measured",
    )
    if geometry and design:
        row["drc_severity"] = geometry.drc_severity()
        row["board"] = {
            "area_mm2": geometry.board_area_mm2,
            "cap_mm2": spec.max_area_mm2,
            "area_over_limit_mm2": geometry.board_area_mm2 - spec.max_area_mm2,
            "width_mm": design.board_w_mm,
            "height_mm": design.board_h_mm,
        }
        row["component_boxes"] = {name: box.to_dict() for name, box in geometry.boxes.items()}
        write_json(path / "design.json", design.to_dict())
        (path / "board.svg").write_text(render_pcb_svg(spec, result), encoding="utf-8")
        (path / "board.kicad_pcb").write_text(export_kicad_pcb(spec, design, geometry), encoding="utf-8")
    if measurable and sim is not None:
        values = {
            "droop_mv": (sim.transient_drop_mv, spec.max_transient_mv),
            "overshoot_mv": (sim.transient_overshoot_mv, spec.max_transient_mv),
            "ripple_mvpp": (sim.ripple_mv_pp, spec.max_ripple_mv),
            "vout_error_pct": (sim.vout_error_pct, 2.5),
            "switch_peak_v": (sim.v_sw_peak_v, spec.v_ds_max_v),
            "steady_state_error_pct": (sim.energy_balance_err_pct, 3.0),
            "estimated_efficiency_pct": (sim.efficiency * 100, spec.target_efficiency * 100),
        }
        row["electrical"] = {
            name: {"value": value, "limit": limit, "value_minus_limit": value - limit}
            for name, (value, limit) in values.items()
        }
        row["estimated_efficiency_label"] = "損失モデルによる推定効率"
    elif sim is not None:
        row["simulation_error"] = sim.error_message
    annotate_serialized_design(row, completion, spec, strict=strict)
    write_json(path / "metrics.json", row)
    return row


def annotate_serialized_design(row: dict, completion: str, spec: PowerSpec, *, strict: bool = False) -> None:
    """Distinguish JSON syntax from the verifier's numeric input constraints."""
    row["stages"]["json_valid"] = load_design_object(completion, strict=strict) is not None
    if not row["stages"]["valid_design_json"] and row["stages"]["json_valid"]:
        dims = board_dimension_feedback(spec, completion, strict=strict)
        row["input_board_dimensions"] = dims
        width = dims["board_w_mm"]["actual_mm"]
        height = dims["board_h_mm"]["actual_mm"]
        if width is not None and height is not None and width > 0 and height > 0:
            area = width * height
            row["board"] = {
                "area_mm2": area,
                "cap_mm2": spec.max_area_mm2,
                "area_over_limit_mm2": area - spec.max_area_mm2,
                "width_mm": width,
                "height_mm": height,
                "from_submitted_dimensions": True,
            }


def summarize(rows: list[dict]) -> dict:
    scored = [row for row in rows if row["status"] == "scored"]
    geometry = [row["drc_severity"] for row in scored if "drc_severity" in row]
    return {
        "attempted": sum(row["status"] != "pending" for row in rows),
        "scored": len(scored),
        "total": len(rows),
        "mean_score": round(sum(row["score"] for row in scored) / len(scored), 4) if scored else None,
        "stages": {
            stage: sum(row["stages"].get(stage, False) for row in scored)
            for stage in ("json_valid", "valid_design_json", "drc_passed", "ngspice_converged", "all_specs_passed")
        },
        "drc_severity": {metric: round(sum(row[metric] for row in geometry), 6) for metric in DRC_SEVERITY_FIELDS},
        "problems": rows,
    }
