"""Data schemas, component physics catalog, and robust JSON parsing for Power PCB design."""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from typing import Any, Literal

TopologyType = Literal["sync_buck", "interleaved_2phase_buck", "two_stage_buck"]
CapType = Literal["mlcc", "polymer", "electrolytic"]
BOARD_MIN_MM = 8.0
BOARD_MAX_MM = 100.0


@dataclass(frozen=True)
class CapTechSpec:
    """Physical parameters per capacitor dielectric technology."""

    esr_mohm_per_100uf: float
    esl_nh: float
    energy_density_mj_per_mm2: float  # higher = smaller footprint
    min_w_mm: float
    min_h_mm: float


CAP_CATALOG: dict[str, CapTechSpec] = {
    "mlcc": CapTechSpec(
        esr_mohm_per_100uf=3.0,
        esl_nh=0.6,
        energy_density_mj_per_mm2=0.35,
        min_w_mm=2.5,
        min_h_mm=1.6,
    ),
    "polymer": CapTechSpec(
        esr_mohm_per_100uf=12.0,
        esl_nh=1.8,
        energy_density_mj_per_mm2=0.70,
        min_w_mm=4.0,
        min_h_mm=3.0,
    ),
    "electrolytic": CapTechSpec(
        esr_mohm_per_100uf=45.0,
        esl_nh=4.5,
        energy_density_mj_per_mm2=1.10,
        min_w_mm=5.0,
        min_h_mm=5.0,
    ),
}


@dataclass
class PowerSpec:
    """Target electrical & PCB physical specification for a DC-DC power module."""

    spec_id: str
    name: str
    vin_v: float
    vout_target_v: float
    i_load_a: float
    i_step_low_a: float
    i_step_high_a: float
    max_ripple_mv: float
    max_transient_mv: float
    target_efficiency: float
    max_area_mm2: float
    v_ds_max_v: float
    board_max_w_mm: float = 40.0
    board_max_h_mm: float = 30.0
    min_clearance_mm: float = 0.6
    copper_oz: float = 2.0
    base_parasitic_nh: float = 2.0
    difficulty: Literal["L1", "L2", "L3", "AUDIT"] = "L1"
    description: str = ""

    @property
    def p_out_w(self) -> float:
        return self.vout_target_v * self.i_load_a

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PowerSpec:
        valid = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in valid})


@dataclass
class Placement:
    """2D physical placement of one component on the PCB."""

    x_mm: float
    y_mm: float
    rot_deg: int = 0
    side: Literal["top", "bottom"] = "top"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


REQUIRED_COMPONENTS = ("Cin", "Q_hs", "Q_ls", "L1", "Cout")
OPTIONAL_COMPONENTS = ("Rsnub", "Csnub")


@dataclass
class PcbDesign:
    """Structured power-stage circuit + 2D PCB layout proposed by an LLM."""

    topology: TopologyType
    f_sw_khz: float
    board_w_mm: float
    board_h_mm: float
    inductor_uh: float
    c_in_uf: float
    c_out_uf: float
    c_out_type: CapType
    trace_width_mm: float
    placements: dict[str, Placement]
    snubber_enabled: bool = False
    snubber_r_ohm: float = 10.0
    snubber_c_nf: float = 2.2
    duty_trim: float = 0.0
    mosfet_rds_mohm: float = 8.0
    rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["placements"] = {k: v.to_dict() for k, v in self.placements.items()}
        return data


def _extract_json_blob(text: str) -> str | None:
    """Extract the first valid JSON object from raw LLM completion text."""
    if not text or not text.strip():
        return None
    # Prefer fenced ```json ... ``` block if present
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    for candidate in fenced:
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            continue
    # Fallback: balanced-brace scan
    start = text.find("{")
    while start != -1:
        depth = 0
        in_str = False
        escape = False
        for i in range(start, len(text)):
            ch = text[i]
            if escape:
                escape = False
                continue
            if ch == "\\" and in_str:
                escape = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if not in_str:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        snippet = text[start : i + 1]
                        try:
                            json.loads(snippet)
                            return snippet
                        except json.JSONDecodeError:
                            break
        start = text.find("{", start + 1)
    return None


def _as_finite_float(val: Any, name: str) -> float:
    try:
        out = float(val)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Field '{name}' must be numeric") from exc
    if not math.isfinite(out):
        raise ValueError(f"Field '{name}' must be finite")
    return out


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON object key")
    return obj


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON constant: {value}")


def load_design_object(completion: str, *, strict: bool = False) -> dict[str, Any] | None:
    """Read a legacy extracted object or an entire one-shot JSON completion."""
    try:
        if strict:
            text = completion.strip()
            fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
            blob = fenced[1] if fenced else text
            raw = json.loads(blob, object_pairs_hook=_unique_json_object, parse_constant=_reject_json_constant)
        else:
            blob = _extract_json_blob(completion)
            raw = json.loads(blob) if blob is not None else None
    except (ValueError, RecursionError):
        return None
    return raw if isinstance(raw, dict) else None


def board_dimension_feedback(spec: PowerSpec, completion: str, *, strict: bool = False) -> dict[str, Any]:
    """Report submitted dimensions even if physical bounds prevented full parsing."""
    raw = load_design_object(completion, strict=strict) or {}
    fields = {}
    for name, maximum in (("board_w_mm", spec.board_max_w_mm), ("board_h_mm", spec.board_max_h_mm)):
        try:
            actual = _as_finite_float(raw.get(name), name)
        except ValueError:
            actual = None
        fields[name] = {
            "actual_mm": actual,
            "min_mm": BOARD_MIN_MM,
            "max_mm": min(BOARD_MAX_MM, maximum),
        }
    return fields


_PLACEMENT_FIELDS = {"x_mm", "y_mm", "rot_deg", "side"}
_DESIGN_FIELDS = set(PcbDesign.__dataclass_fields__)
_STRICT_NUMERIC_FIELDS = _DESIGN_FIELDS - {"topology", "c_out_type", "placements", "snubber_enabled", "rationale"}


def _strict_design_error(raw: dict[str, Any]) -> str:
    missing = sorted((_DESIGN_FIELDS - {"rationale"}) - raw.keys())
    if missing:
        return f"missing_field:{missing[0]}"
    unexpected = sorted(raw.keys() - _DESIGN_FIELDS)
    if unexpected:
        return f"unexpected_field:{unexpected[0]}"
    if raw["topology"] not in ("sync_buck", "interleaved_2phase_buck", "two_stage_buck"):
        return "invalid_topology"
    if raw["c_out_type"] not in tuple(CAP_CATALOG):
        return "invalid_cap_type"
    if type(raw["snubber_enabled"]) is not bool:
        return "invalid_boolean:snubber_enabled"
    if "rationale" in raw and not isinstance(raw["rationale"], str):
        return "invalid_string:rationale"
    for field in sorted(_STRICT_NUMERIC_FIELDS):
        if type(raw[field]) not in (int, float):
            return f"invalid_number:{field}"

    placements = raw["placements"]
    if not isinstance(placements, dict):
        return "missing_placements"
    required = REQUIRED_COMPONENTS + (OPTIONAL_COMPONENTS if raw["snubber_enabled"] else ())
    for name in required:
        if name not in placements:
            return f"missing_component:{name}"
    for name, placement in placements.items():
        if name not in REQUIRED_COMPONENTS + OPTIONAL_COMPONENTS:
            return f"unexpected_component:{name}"
        if not isinstance(placement, dict) or placement.keys() != _PLACEMENT_FIELDS:
            return f"invalid_placement_fields:{name}"
        if type(placement["rot_deg"]) not in (int, float) or placement["rot_deg"] not in (0, 90, 180, 270):
            return f"invalid_rotation:{name}"
        if placement["side"] not in ("top", "bottom"):
            return f"invalid_side:{name}"
        for field in ("x_mm", "y_mm"):
            if type(placement[field]) not in (int, float):
                return f"invalid_number:placements.{name}.{field}"
    return ""


def parse_design_json(completion: str, *, strict: bool = False) -> tuple[PcbDesign | None, str]:
    """Parse and validate an LLM completion into a PcbDesign.

    Returns `(design, error_code)`. `error_code == ""` indicates success.
    """
    raw = load_design_object(completion, strict=strict)
    if raw is None:
        return None, "json_parse_error"
    if strict and (error := _strict_design_error(raw)):
        return None, error

    try:
        topology = str(raw.get("topology", "sync_buck")).strip().lower()
        if topology not in ("sync_buck", "interleaved_2phase_buck", "two_stage_buck"):
            return None, "invalid_topology"

        c_out_type = str(raw.get("c_out_type", "mlcc")).strip().lower()
        if c_out_type not in CAP_CATALOG:
            return None, "invalid_cap_type"

        f_sw_khz = _as_finite_float(raw["f_sw_khz"], "f_sw_khz")
        board_w_mm = _as_finite_float(raw["board_w_mm"], "board_w_mm")
        board_h_mm = _as_finite_float(raw["board_h_mm"], "board_h_mm")
        inductor_uh = _as_finite_float(raw["inductor_uh"], "inductor_uh")
        c_in_uf = _as_finite_float(raw["c_in_uf"], "c_in_uf")
        c_out_uf = _as_finite_float(raw["c_out_uf"], "c_out_uf")
        trace_width_mm = _as_finite_float(raw.get("trace_width_mm", 2.0), "trace_width_mm")
        snubber_enabled = bool(raw.get("snubber_enabled", False))
        snubber_r_ohm = _as_finite_float(raw.get("snubber_r_ohm", 10.0), "snubber_r_ohm")
        snubber_c_nf = _as_finite_float(raw.get("snubber_c_nf", 2.2), "snubber_c_nf")
        duty_trim = _as_finite_float(raw.get("duty_trim", 0.0), "duty_trim")
        mosfet_rds_mohm = _as_finite_float(raw.get("mosfet_rds_mohm", 8.0), "mosfet_rds_mohm")
        rationale = raw.get("rationale", "") if strict else str(raw.get("rationale", ""))[:400]

        # Physical sanity bounds (prevents non-physical hacks / NaN explosions)
        if not (50.0 <= f_sw_khz <= 3000.0):
            return None, "param_out_of_range:f_sw_khz"
        if not (BOARD_MIN_MM <= board_w_mm <= BOARD_MAX_MM and BOARD_MIN_MM <= board_h_mm <= BOARD_MAX_MM):
            return None, "param_out_of_range:board_size"
        if not (0.22 <= inductor_uh <= 220.0):
            return None, "param_out_of_range:inductor_uh"
        if not (1.0 <= c_in_uf <= 1000.0 and 4.7 <= c_out_uf <= 4700.0):
            return None, "param_out_of_range:capacitance"
        if not (0.3 <= trace_width_mm <= 10.0):
            return None, "param_out_of_range:trace_width_mm"
        if not (0.5 <= snubber_r_ohm <= 500.0 and 0.1 <= snubber_c_nf <= 100.0):
            return None, "param_out_of_range:snubber"
        if not (-0.15 <= duty_trim <= 0.15):
            return None, "param_out_of_range:duty_trim"
        if not (1.5 <= mosfet_rds_mohm <= 80.0):
            return None, "param_out_of_range:mosfet_rds_mohm"

        raw_placements = raw.get("placements")
        if not isinstance(raw_placements, dict):
            return None, "missing_placements"

        placements: dict[str, Placement] = {}
        for comp in REQUIRED_COMPONENTS + OPTIONAL_COMPONENTS:
            p = raw_placements.get(comp)
            if not isinstance(p, dict):
                if comp in REQUIRED_COMPONENTS:
                    return None, f"missing_component:{comp}"
                continue
            rot = int(p.get("rot_deg", 0)) % 360
            if rot not in (0, 90, 180, 270):
                rot = (round(rot / 90) * 90) % 360
            side = str(p.get("side", "top")).strip().lower()
            if side not in ("top", "bottom"):
                side = "top"
            placements[comp] = Placement(
                x_mm=_as_finite_float(p["x_mm"], f"placements.{comp}.x_mm"),
                y_mm=_as_finite_float(p["y_mm"], f"placements.{comp}.y_mm"),
                rot_deg=rot,
                side=side,  # type: ignore[arg-type]
            )

        if snubber_enabled and not strict:
            # Default snubber placement near Q_ls if omitted
            qls = placements["Q_ls"]
            if "Rsnub" not in placements:
                placements["Rsnub"] = Placement(x_mm=qls.x_mm + 4.0, y_mm=qls.y_mm, rot_deg=0)
            if "Csnub" not in placements:
                placements["Csnub"] = Placement(x_mm=qls.x_mm + 4.0, y_mm=qls.y_mm + 2.5, rot_deg=0)

        return (
            PcbDesign(
                topology=topology,  # type: ignore[arg-type]
                f_sw_khz=f_sw_khz,
                board_w_mm=board_w_mm,
                board_h_mm=board_h_mm,
                inductor_uh=inductor_uh,
                c_in_uf=c_in_uf,
                c_out_uf=c_out_uf,
                c_out_type=c_out_type,  # type: ignore[arg-type]
                trace_width_mm=trace_width_mm,
                placements=placements,
                snubber_enabled=snubber_enabled,
                snubber_r_ohm=snubber_r_ohm,
                snubber_c_nf=snubber_c_nf,
                duty_trim=duty_trim,
                mosfet_rds_mohm=mosfet_rds_mohm,
                rationale=rationale,
            ),
            "",
        )
    except (KeyError, TypeError, ValueError):
        return None, "json_schema_error"
