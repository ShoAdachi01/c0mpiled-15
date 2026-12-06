"""Stage 1 Verifier: 2D PCB footprint sizing, DRC checks, and physical parasitic extraction."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

from power_pcb.schema import CAP_CATALOG, PcbDesign, PowerSpec

EDGE_MARGIN_MM = 0.5
DRC_SEVERITY_FIELDS = (
    "violation_count",
    "overlap_area_mm2",
    "clearance_shortfall_mm",
    "out_of_bounds_mm",
    "board_oversize_mm",
    "trace_width_shortfall_mm",
)


@dataclass
class ComponentBox:
    """Resolved 2D bounding box of a placed PCB component."""

    name: str
    cx_mm: float
    cy_mm: float
    w_mm: float
    h_mm: float
    rot_deg: int
    side: str
    kind: str  # cap | fet | inductor | snubber

    @property
    def x0(self) -> float:
        return self.cx_mm - self.w_mm / 2.0

    @property
    def y0(self) -> float:
        return self.cy_mm - self.h_mm / 2.0

    @property
    def x1(self) -> float:
        return self.cx_mm + self.w_mm / 2.0

    @property
    def y1(self) -> float:
        return self.cy_mm + self.h_mm / 2.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TraceSegment:
    """One routed copper trace segment for resistance calculation and rendering."""

    net: str
    x1_mm: float
    y1_mm: float
    x2_mm: float
    y2_mm: float
    width_mm: float
    layer: str = "top"

    @property
    def length_mm(self) -> float:
        return math.hypot(self.x2_mm - self.x1_mm, self.y2_mm - self.y1_mm)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DrcViolation:
    """Single geometry/DRC failure with coordinates for visual callouts."""

    code: str
    message: str
    components: list[str]
    x_mm: float
    y_mm: float
    measurements: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GeometryResult:
    """Complete Stage-1 PCB layout DRC & extracted parasitic model."""

    drc_passed: bool
    violations: list[DrcViolation]
    boxes: dict[str, ComponentBox]
    traces: list[TraceSegment]
    board_area_mm2: float
    component_area_mm2: float
    power_density_w_per_cm2: float
    hot_loop_polygon: list[tuple[float, float]]
    hot_loop_area_mm2: float
    l_par_sw_nh: float
    r_trace_mohm: float
    total_trace_len_mm: float
    min_thermal_spacing_mm: float
    min_trace_width_req_mm: float
    stage1_score: float  # [0.0, 1.0] smooth DRC quality score

    def drc_severity(self) -> dict[str, float]:
        """Total linear shortfalls and pairwise footprint overlap for development diagnostics."""
        return {
            "violation_count": len(self.violations),
            **{
                metric: round(sum(v.measurements.get(metric, 0.0) for v in self.violations), 6)
                for metric in DRC_SEVERITY_FIELDS[1:]
            },
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "drc_passed": self.drc_passed,
            "violations": [v.to_dict() for v in self.violations],
            "drc_severity": self.drc_severity(),
            "boxes": {k: v.to_dict() for k, v in self.boxes.items()},
            "traces": [t.to_dict() for t in self.traces],
            "board_area_mm2": self.board_area_mm2,
            "component_area_mm2": self.component_area_mm2,
            "power_density_w_per_cm2": self.power_density_w_per_cm2,
            "hot_loop_area_mm2": self.hot_loop_area_mm2,
            "l_par_sw_nh": self.l_par_sw_nh,
            "r_trace_mohm": self.r_trace_mohm,
            "total_trace_len_mm": self.total_trace_len_mm,
            "min_thermal_spacing_mm": self.min_thermal_spacing_mm,
            "min_trace_width_req_mm": self.min_trace_width_req_mm,
            "stage1_score": self.stage1_score,
        }


def compute_component_footprint(name: str, spec: PowerSpec, design: PcbDesign) -> tuple[float, float, str]:
    """Compute realistic physical `(w_mm, h_mm, kind)` from electrical ratings.

    Uses stored-energy scaling (`E_L = 0.5 * L * I^2`, `E_C = 0.5 * C * V^2`)
    so cheating with oversized inductors/capacitors physically enlarges the footprint.
    """
    n_phases = 2 if design.topology == "interleaved_2phase_buck" else 1
    i_phase = max(spec.i_load_a, spec.i_step_high_a * 0.8) / n_phases

    if name == "L1":
        # Stored magnetic energy in mJ: 0.5 * L(uH) * I^2 * 1e-3
        energy_mj = 0.5 * design.inductor_uh * (i_phase**2) * 1e-3
        # Shielded power inductor area scales with energy^(2/3) * phases
        area_mm2 = max(16.0, (12.0 + 48.0 * (energy_mj**0.62)) * (1.55 if n_phases == 2 else 1.0))
        side = math.sqrt(area_mm2)
        return round(side, 2), round(side, 2), "inductor"

    if name == "Cout":
        tech = CAP_CATALOG[design.c_out_type]
        v_rated = max(6.3, spec.vout_target_v * 2.0)
        energy_mj = 0.5 * design.c_out_uf * (v_rated**2) * 1e-3
        area_mm2 = max(tech.min_w_mm * tech.min_h_mm, energy_mj / tech.energy_density_mj_per_mm2)
        w = max(tech.min_w_mm, math.sqrt(area_mm2 * 1.4))
        h = max(tech.min_h_mm, area_mm2 / w)
        return round(w, 2), round(h, 2), "cap"

    if name == "Cin":
        tech = CAP_CATALOG["mlcc"]
        v_rated = max(16.0, spec.vin_v * 1.5)
        energy_mj = 0.5 * design.c_in_uf * (v_rated**2) * 1e-3
        area_mm2 = max(6.0, energy_mj / (tech.energy_density_mj_per_mm2 * 1.8))
        w = max(3.2, math.sqrt(area_mm2 * 1.5))
        h = max(1.6, area_mm2 / w)
        return round(w, 2), round(h, 2), "cap"

    if name in ("Q_hs", "Q_ls"):
        # Lower Rds_on FETs require larger silicon die / DFN package (3x3 -> 5x6 mm)
        scale = math.sqrt(max(0.6, min(2.2, 10.0 / design.mosfet_rds_mohm)))
        w = round(3.3 * scale, 2)
        h = round(3.3 * scale, 2)
        if design.topology == "interleaved_2phase_buck":
            w = round(w * 1.35, 2)
        elif design.topology == "two_stage_buck":
            w = round(w * 1.45, 2)
        return w, h, "fet"

    # Snubber passive (0805 / 1206 SMD)
    return 2.0, 1.25, "snubber"


def _polygon_area(pts: list[tuple[float, float]]) -> float:
    if len(pts) < 3:
        return 0.0
    acc = 0.0
    for i in range(len(pts)):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % len(pts)]
        acc += x1 * y2 - x2 * y1
    return abs(acc) * 0.5


def _ipc2221_min_width_mm(current_a: float, copper_oz: float = 2.0, delta_t_c: float = 20.0) -> float:
    """IPC-2221 external layer trace width for given current and temperature rise."""
    k = 0.048
    area_mils2 = (max(0.1, current_a) / (k * (delta_t_c**0.44))) ** (1.0 / 0.725)
    thickness_mils = 1.378 * copper_oz
    width_mils = area_mils2 / thickness_mils
    return max(0.35, width_mils * 0.0254)


def _route_manhattan(
    net: str,
    p1: tuple[float, float],
    p2: tuple[float, float],
    width_mm: float,
    layer: str = "top",
) -> list[TraceSegment]:
    """Create clean L-shaped Manhattan copper routing between two component centers."""
    x1, y1 = p1
    x2, y2 = p2
    if abs(x1 - x2) < 1e-4 or abs(y1 - y2) < 1e-4:
        return [TraceSegment(net, x1, y1, x2, y2, width_mm, layer)]
    mid_x, mid_y = x2, y1
    return [
        TraceSegment(net, x1, y1, mid_x, mid_y, width_mm, layer),
        TraceSegment(net, mid_x, mid_y, x2, y2, width_mm, layer),
    ]


def analyze_pcb_geometry(spec: PowerSpec, design: PcbDesign) -> GeometryResult:
    """Run Stage-1 PCB DRC checks and extract physical parasitic L/R from the layout."""
    boxes: dict[str, ComponentBox] = {}
    for name, pl in design.placements.items():
        raw_w, raw_h, kind = compute_component_footprint(name, spec, design)
        if pl.rot_deg in (90, 270):
            w_mm, h_mm = raw_h, raw_w
        else:
            w_mm, h_mm = raw_w, raw_h
        boxes[name] = ComponentBox(
            name=name,
            cx_mm=pl.x_mm,
            cy_mm=pl.y_mm,
            w_mm=w_mm,
            h_mm=h_mm,
            rot_deg=pl.rot_deg,
            side=pl.side,
            kind=kind,
        )

    violations: list[DrcViolation] = []
    edge_margin = EDGE_MARGIN_MM

    # 1. Board max dimension check
    if design.board_w_mm > spec.board_max_w_mm + 1e-6 or design.board_h_mm > spec.board_max_h_mm + 1e-6:
        excess_width = max(0.0, design.board_w_mm - spec.board_max_w_mm)
        excess_height = max(0.0, design.board_h_mm - spec.board_max_h_mm)
        violations.append(
            DrcViolation(
                code="drc_board_oversize",
                message=(
                    f"Board {design.board_w_mm:.1f}x{design.board_h_mm:.1f}mm exceeds max "
                    f"{spec.board_max_w_mm:.1f}x{spec.board_max_h_mm:.1f}mm"
                ),
                components=[],
                x_mm=design.board_w_mm / 2.0,
                y_mm=design.board_h_mm / 2.0,
                measurements={"board_oversize_mm": math.hypot(excess_width, excess_height)},
            )
        )

    # 2. Component out-of-bounds check
    for name, box in boxes.items():
        if (
            box.x0 < edge_margin - 1e-6
            or box.y0 < edge_margin - 1e-6
            or box.x1 > design.board_w_mm - edge_margin + 1e-6
            or box.y1 > design.board_h_mm - edge_margin + 1e-6
        ):
            left = max(0.0, edge_margin - box.x0)
            right = max(0.0, box.x1 - (design.board_w_mm - edge_margin))
            bottom = max(0.0, edge_margin - box.y0)
            top = max(0.0, box.y1 - (design.board_h_mm - edge_margin))
            violations.append(
                DrcViolation(
                    code="drc_out_of_bounds",
                    message=f"{name} extends outside board keepout ({edge_margin}mm)",
                    components=[name],
                    x_mm=box.cx_mm,
                    y_mm=box.cy_mm,
                    measurements={
                        "out_of_bounds_mm": math.hypot(left + right, bottom + top),
                        "left_protrusion_mm": left,
                        "right_protrusion_mm": right,
                        "bottom_protrusion_mm": bottom,
                        "top_protrusion_mm": top,
                    },
                )
            )

    # 3. Pairwise overlap & clearance DRC (same board side only)
    names = list(boxes.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            b1 = boxes[names[i]]
            b2 = boxes[names[j]]
            if b1.side != b2.side:
                continue
            dx = max(0.0, max(b1.x0 - b2.x1, b2.x0 - b1.x1))
            dy = max(0.0, max(b1.y0 - b2.y1, b2.y0 - b1.y1))
            gap = math.hypot(dx, dy)
            if dx == 0.0 and dy == 0.0:
                overlap_width = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
                overlap_height = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
                separation = min(b1.x1 - b2.x0, b2.x1 - b1.x0, b1.y1 - b2.y0, b2.y1 - b1.y0)
                violations.append(
                    DrcViolation(
                        code="drc_component_overlap",
                        message=f"{b1.name} overlaps {b2.name} on {b1.side}",
                        components=[b1.name, b2.name],
                        x_mm=(b1.cx_mm + b2.cx_mm) / 2.0,
                        y_mm=(b1.cy_mm + b2.cy_mm) / 2.0,
                        measurements={
                            "overlap_area_mm2": overlap_width * overlap_height,
                            "clearance_shortfall_mm": separation + spec.min_clearance_mm,
                        },
                    )
                )
            elif gap < spec.min_clearance_mm - 1e-6:
                violations.append(
                    DrcViolation(
                        code="drc_clearance_violation",
                        message=(f"{b1.name}-{b2.name} clearance {gap:.2f}mm < {spec.min_clearance_mm:.2f}mm"),
                        components=[b1.name, b2.name],
                        x_mm=(b1.cx_mm + b2.cx_mm) / 2.0,
                        y_mm=(b1.cy_mm + b2.cy_mm) / 2.0,
                        measurements={"clearance_shortfall_mm": spec.min_clearance_mm - gap},
                    )
                )

    # 4. Trace ampacity check (IPC-2221)
    min_width_req = _ipc2221_min_width_mm(spec.i_load_a, copper_oz=spec.copper_oz)
    if design.trace_width_mm < min_width_req * 0.85:
        violations.append(
            DrcViolation(
                code="drc_trace_ampacity",
                message=(
                    f"Trace width {design.trace_width_mm:.2f}mm < IPC-2221 min {min_width_req:.2f}mm "
                    f"for {spec.i_load_a:.1f}A"
                ),
                components=["L1", "Cout"],
                x_mm=(boxes["L1"].cx_mm + boxes["Cout"].cx_mm) / 2.0,
                y_mm=(boxes["L1"].cy_mm + boxes["Cout"].cy_mm) / 2.0,
                measurements={"trace_width_shortfall_mm": min_width_req * 0.85 - design.trace_width_mm},
            )
        )

    # 5. Construct power-stage copper traces
    cin = boxes["Cin"]
    qhs = boxes["Q_hs"]
    qls = boxes["Q_ls"]
    l1 = boxes["L1"]
    cout = boxes["Cout"]

    sw_mid = ((qhs.cx_mm + qls.cx_mm) / 2.0, (qhs.cy_mm + qls.cy_mm) / 2.0)
    traces: list[TraceSegment] = []
    traces.extend(_route_manhattan("VIN", (cin.cx_mm, cin.cy_mm), (qhs.cx_mm, qhs.cy_mm), design.trace_width_mm, "top"))
    traces.extend(_route_manhattan("SW", (qhs.cx_mm, qhs.cy_mm), (qls.cx_mm, qls.cy_mm), design.trace_width_mm, "top"))
    traces.extend(_route_manhattan("SW", sw_mid, (l1.cx_mm, l1.cy_mm), design.trace_width_mm, "top"))
    traces.extend(
        _route_manhattan("VOUT", (l1.cx_mm, l1.cy_mm), (cout.cx_mm, cout.cy_mm), design.trace_width_mm, "top")
    )
    # Return GND path on bottom copper plane
    traces.extend(
        _route_manhattan("GND", (qls.cx_mm, qls.cy_mm), (cin.cx_mm, cin.cy_mm), design.trace_width_mm * 1.2, "bottom")
    )
    traces.extend(
        _route_manhattan("GND", (cout.cx_mm, cout.cy_mm), (qls.cx_mm, qls.cy_mm), design.trace_width_mm * 1.2, "bottom")
    )

    if design.snubber_enabled and "Rsnub" in boxes and "Csnub" in boxes:
        rs = boxes["Rsnub"]
        cs = boxes["Csnub"]
        traces.extend(_route_manhattan("SW_SNUB", sw_mid, (rs.cx_mm, rs.cy_mm), 0.5, "top"))
        traces.extend(_route_manhattan("SNUB_MID", (rs.cx_mm, rs.cy_mm), (cs.cx_mm, cs.cy_mm), 0.5, "top"))

    # 6. Extract physical parasitics from actual 2D geometry
    # Hot loop: Cin -> Q_hs -> Q_ls -> Cin
    hot_loop_polygon = [
        (cin.cx_mm, cin.cy_mm),
        (qhs.cx_mm, qhs.cy_mm),
        (qls.cx_mm, qls.cy_mm),
    ]
    hot_loop_area_mm2 = _polygon_area(hot_loop_polygon)
    loop_perim_mm = (
        math.hypot(cin.cx_mm - qhs.cx_mm, cin.cy_mm - qhs.cy_mm)
        + math.hypot(qhs.cx_mm - qls.cx_mm, qhs.cy_mm - qls.cy_mm)
        + math.hypot(qls.cx_mm - cin.cx_mm, qls.cy_mm - cin.cy_mm)
    )
    # Physical loop inductance approximation (~0.65 nH/mm perimeter + area coupling)
    # Plus extra via inductance if hot-loop components span opposite sides
    side_penalty_nh = 2.5 if len({cin.side, qhs.side, qls.side}) > 1 else 0.0
    l_par_sw_nh = (
        spec.base_parasitic_nh + 0.45 * loop_perim_mm + 0.12 * math.sqrt(max(0.0, hot_loop_area_mm2)) + side_penalty_nh
    )

    # Copper sheet resistance: 1oz Cu ~ 0.49 mOhm/sq at 25C, ~0.58 mOhm/sq at 70C
    sheet_mohm = 0.58 / max(0.5, spec.copper_oz)
    power_traces = [t for t in traces if t.net in ("VIN", "SW", "VOUT", "GND")]
    total_trace_len_mm = sum(t.length_mm for t in power_traces)
    r_trace_mohm = sum(sheet_mohm * (t.length_mm / max(0.3, t.width_mm)) for t in power_traces)

    # Thermal spacing among heat-generating power devices (Q_hs, Q_ls, L1)
    heat_boxes = [qhs, qls, l1]
    min_thermal_spacing = float("inf")
    for i in range(len(heat_boxes)):
        for j in range(i + 1, len(heat_boxes)):
            b1, b2 = heat_boxes[i], heat_boxes[j]
            dx = max(0.0, max(b1.x0 - b2.x1, b2.x0 - b1.x1))
            dy = max(0.0, max(b1.y0 - b2.y1, b2.y0 - b1.y1))
            min_thermal_spacing = min(min_thermal_spacing, math.hypot(dx, dy))

    board_area_mm2 = design.board_w_mm * design.board_h_mm
    component_area_mm2 = sum(b.w_mm * b.h_mm for b in boxes.values())
    power_density = spec.p_out_w / max(0.01, board_area_mm2 / 100.0)  # W / cm^2

    drc_passed = len(violations) == 0
    # Smooth stage-1 score so GRPO gets gradient even when DRC initially fails
    stage1_score = 1.0 if drc_passed else max(0.15, math.exp(-0.45 * len(violations)))

    return GeometryResult(
        drc_passed=drc_passed,
        violations=violations,
        boxes=boxes,
        traces=traces,
        board_area_mm2=round(board_area_mm2, 2),
        component_area_mm2=round(component_area_mm2, 2),
        power_density_w_per_cm2=round(power_density, 3),
        hot_loop_polygon=hot_loop_polygon,
        hot_loop_area_mm2=round(hot_loop_area_mm2, 2),
        l_par_sw_nh=round(l_par_sw_nh, 3),
        r_trace_mohm=round(r_trace_mohm, 3),
        total_trace_len_mm=round(total_trace_len_mm, 2),
        min_thermal_spacing_mm=round(min_thermal_spacing, 2),
        min_trace_width_req_mm=round(min_width_req, 2),
        stage1_score=round(stage1_score, 4),
    )
