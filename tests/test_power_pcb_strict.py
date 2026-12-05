import json
from dataclasses import replace

import pytest

from evolft.types import Problem
from power_pcb.benchmarks import format_spec_prompt, get_seed_specs
from power_pcb.demo_evidence import measure_answer, summarize
from power_pcb.geometry import analyze_pcb_geometry
from power_pcb.schema import PcbDesign, Placement, parse_design_json
from power_pcb.scoring import evaluate_design


@pytest.fixture
def design() -> PcbDesign:
    return PcbDesign(
        topology="sync_buck",
        f_sw_khz=500,
        board_w_mm=29,
        board_h_mm=20,
        inductor_uh=4.7,
        c_in_uf=22,
        c_out_uf=150,
        c_out_type="mlcc",
        trace_width_mm=2.4,
        placements={
            "Cin": Placement(5, 7),
            "Q_hs": Placement(10.5, 6),
            "Q_ls": Placement(10.5, 11.5),
            "L1": Placement(18.5, 9),
            "Cout": Placement(25, 14),
            "Rsnub": Placement(10.5, 16.5),
            "Csnub": Placement(14, 16.5),
        },
        snubber_enabled=True,
    )


def test_strict_requires_original_single_unambiguous_object(design: PcbDesign) -> None:
    raw = json.dumps(design.to_dict())
    assert parse_design_json(raw, strict=True) == (design, "")
    assert parse_design_json(f"```json\n{raw}\n```", strict=True) == (design, "")
    for invalid in (f"{raw}\n{raw}", f"I tried this:\n{raw}", raw.replace('"x_mm": 5', '"x_mm": 5, "x_mm": 7', 1)):
        assert parse_design_json(invalid, strict=True) == (None, "json_parse_error")
        assert parse_design_json(invalid)[0] is not None
    with pytest.raises(TypeError, match="original serialized completion"):
        evaluate_design(get_seed_specs()[0], design, strict=True)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda value: value["placements"].pop("Rsnub"), "missing_component:Rsnub"),
        (lambda value: value["placements"]["Cout"].update(rot_deg=45), "invalid_rotation:Cout"),
        (lambda value: value["placements"]["Cout"].update(side="TOP"), "invalid_side:Cout"),
        (lambda value: value["placements"]["Cin"].update(x_mm="5"), "invalid_number:placements.Cin.x_mm"),
        (lambda value: value["placements"]["Cin"].pop("rot_deg"), "invalid_placement_fields:Cin"),
        (lambda value: value.pop("trace_width_mm"), "missing_field:trace_width_mm"),
        (lambda value: value.update(snubber_enabled="false"), "invalid_boolean:snubber_enabled"),
    ],
)
def test_strict_rejects_legacy_implicit_inputs(design: PcbDesign, change, reason: str) -> None:
    transformed = design.to_dict()
    change(transformed)
    raw = json.dumps(transformed)
    assert parse_design_json(raw, strict=True) == (None, reason)
    assert parse_design_json(raw)[0] is not None


def test_strict_permits_omitting_disabled_snubber_placements(design: PcbDesign) -> None:
    value = design.to_dict()
    value["snubber_enabled"] = False
    for name in ("Rsnub", "Csnub"):
        del value["placements"][name]
    parsed, reason = parse_design_json(json.dumps(value), strict=True)
    assert not reason and parsed is not None
    assert set(parsed.placements) == set(value["placements"])


def test_drc_severity_records_boundaries_overlap_and_clearance(design: PcbDesign) -> None:
    spec = get_seed_specs()[0]
    original = analyze_pcb_geometry(spec, design)
    design.placements["Cin"].x_mm = 0
    design.placements["Cout"] = design.placements["L1"]
    high, low = original.boxes["Q_hs"], original.boxes["Q_ls"]
    design.placements["Q_ls"].y_mm = high.y1 + low.h_mm / 2 + 0.2
    geometry = analyze_pcb_geometry(spec, design)
    assert not geometry.drc_passed
    by_code = {item.code: item for item in geometry.violations}
    assert by_code["drc_out_of_bounds"].measurements["left_protrusion_mm"] > 0.5
    overlap = next(item for item in geometry.violations if item.components == ["L1", "Cout"])
    assert overlap.measurements["overlap_area_mm2"] > 0
    clearance = next(item for item in geometry.violations if item.components == ["Q_hs", "Q_ls"])
    assert clearance.measurements["clearance_shortfall_mm"] == pytest.approx(spec.min_clearance_mm - 0.2)
    totals = geometry.drc_severity()
    assert totals["violation_count"] == len(geometry.violations)
    assert totals["overlap_area_mm2"] >= overlap.measurements["overlap_area_mm2"] - 1e-6


def test_evidence_uses_frozen_specs_and_aggregates_severity(design: PcbDesign, tmp_path) -> None:
    spec = replace(get_seed_specs()[0], board_max_w_mm=28.75)
    problem = Problem(id=spec.spec_id, prompt=format_spec_prompt(spec), metadata={"power_spec": spec.to_dict()})
    valid = json.dumps(design.to_dict())
    measured = measure_answer(problem, valid, tmp_path / "valid", strict=True)
    malformed = measure_answer(problem, f"{valid}\n{valid}", tmp_path / "invalid", strict=True)

    assert measured["reason"] == "drc_board_oversize"
    assert measured["drc_severity"]["board_oversize_mm"] == pytest.approx(0.25)
    assert malformed["stages"]["json_valid"] is False
    combined = summarize([measured, malformed])
    assert combined["drc_severity"] == measured["drc_severity"]
    assert combined["stages"]["valid_design_json"] == 1
