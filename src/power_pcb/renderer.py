"""Actual PCB Drawing Renderer (SVG + KiCad .kicad_pcb) and Periodic Snapshot Logger."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from html import escape
from pathlib import Path
from typing import Any

from power_pcb.geometry import ComponentBox, GeometryResult
from power_pcb.schema import PcbDesign, PowerSpec
from power_pcb.scoring import EvaluationOutput


def _fmt(v: float) -> str:
    return f"{v:.2f}"


def _render_component_svg(
    box: ComponentBox,
    ox: float,
    oy: float,
    scale: float,
    design: PcbDesign,
) -> list[str]:
    """Render one component footprint with pads, body, polarity dot, and silkscreen."""
    x = ox + box.x0 * scale
    y = oy + box.y0 * scale
    w = box.w_mm * scale
    h = box.h_mm * scale
    cx = ox + box.cx_mm * scale
    cy = oy + box.cy_mm * scale

    is_bottom = box.side == "bottom"
    opacity = "0.78" if is_bottom else "0.96"
    silk_color = "#7dd3fc" if is_bottom else "#f8fafc"

    if box.kind == "inductor":
        body_fill = "#262b36"
        val_txt = f"{design.inductor_uh:.1f}uH"
    elif box.kind == "fet":
        body_fill = "#181c24"
        val_txt = f"{design.mosfet_rds_mohm:.0f}mΩ"
    elif box.kind == "cap":
        body_fill = "#7c5c3e" if (box.name == "Cin" or design.c_out_type == "mlcc") else "#334155"
        val_txt = f"{design.c_in_uf:.0f}uF" if box.name == "Cin" else f"{design.c_out_uf:.0f}uF"
    else:
        body_fill = "#1e293b"
        val_txt = f"{design.snubber_r_ohm:.0f}Ω" if box.name == "Rsnub" else f"{design.snubber_c_nf:.1f}nF"

    out: list[str] = [f'<g opacity="{opacity}">']

    # Gold ENIG SMD pads on left & right edges
    pad_w = max(4.0, w * 0.18)
    pad_h = max(4.0, h * 0.72)
    pad_y = cy - pad_h / 2.0
    out.append(
        f'<rect x="{_fmt(x - 1.5)}" y="{_fmt(pad_y)}" width="{_fmt(pad_w)}" height="{_fmt(pad_h)}" '
        f'rx="1.5" fill="#eab308" stroke="#ca8a04" stroke-width="0.8"/>'
    )
    out.append(
        f'<rect x="{_fmt(x + w - pad_w + 1.5)}" y="{_fmt(pad_y)}" width="{_fmt(pad_w)}" height="{_fmt(pad_h)}" '
        f'rx="1.5" fill="#eab308" stroke="#ca8a04" stroke-width="0.8"/>'
    )

    # Component package body + silkscreen courtyard
    out.append(
        f'<rect x="{_fmt(x)}" y="{_fmt(y)}" width="{_fmt(w)}" height="{_fmt(h)}" '
        f'rx="2.5" fill="{body_fill}" stroke="{silk_color}" stroke-width="1.2"/>'
    )

    # Pin-1 / polarity marker dot for FETs & Inductors
    if box.kind in ("fet", "inductor"):
        out.append(f'<circle cx="{_fmt(x + 5.5)}" cy="{_fmt(y + 5.5)}" r="2.2" fill="#facc15"/>')

    # RefDes + electrical value
    font_ref = max(9, min(12, int(min(w, h) * 0.30)))
    font_val = max(7, min(10, int(min(w, h) * 0.22)))
    side_tag = " [B]" if is_bottom else ""
    out.append(
        f'<text x="{_fmt(cx)}" y="{_fmt(cy - 1.5)}" text-anchor="middle" '
        f'fill="#ffffff" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" '
        f'font-size="{font_ref}" font-weight="700">{escape(box.name)}{side_tag}</text>'
    )
    out.append(
        f'<text x="{_fmt(cx)}" y="{_fmt(cy + font_val + 1.0)}" text-anchor="middle" '
        f'fill="#cbd5e1" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" '
        f'font-size="{font_val}">{escape(val_txt)}</text>'
    )
    out.append("</g>")
    return out


def _render_waveform_svg(
    eval_out: EvaluationOutput, spec: PowerSpec, x0: float, y0: float, w: float, h: float
) -> list[str]:
    """Render SPICE Vout transient waveform panel."""
    out: list[str] = []
    out.append(
        f'<rect x="{_fmt(x0)}" y="{_fmt(y0)}" width="{_fmt(w)}" height="{_fmt(h)}" '
        f'rx="6" fill="#0f172a" stroke="#334155" stroke-width="1"/>'
    )
    out.append(
        f'<text x="{_fmt(x0 + 10)}" y="{_fmt(y0 + 18)}" fill="#e2e8f0" '
        f'font-family="system-ui,-apple-system,sans-serif" font-size="11" font-weight="600">'
        f"Vout Waveform (Steady + Step Load)</text>"
    )

    sim = eval_out.sim
    if sim is None or not sim.converged or len(sim.waveform_t_us) < 4:
        out.append(
            f'<text x="{_fmt(x0 + w / 2)}" y="{_fmt(y0 + h / 2 + 4)}" text-anchor="middle" '
            f'fill="#94a3b8" font-family="system-ui,sans-serif" font-size="11">'
            f"No SPICE waveform (stopped at {escape(eval_out.stage_reached)})</text>"
        )
        return out

    pad_l, pad_r, pad_t, pad_b = 44.0, 14.0, 28.0, 22.0
    pw = w - pad_l - pad_r
    ph = h - pad_t - pad_b
    px0 = x0 + pad_l
    py0 = y0 + pad_t

    ts = sim.waveform_t_us
    vs = sim.waveform_vout_v
    t_min, t_max = min(ts), max(ts)
    v_lo = min(min(vs), spec.vout_target_v * 0.96)
    v_hi = max(max(vs), spec.vout_target_v * 1.04)
    if v_hi - v_lo < 0.02:
        v_lo -= 0.02
        v_hi += 0.02

    def sx(t: float) -> float:
        return px0 + (t - t_min) / max(1e-9, t_max - t_min) * pw

    def sy(v: float) -> float:
        return py0 + ph - (v - v_lo) / max(1e-9, v_hi - v_lo) * ph

    # Target Vout dashed line
    ty = sy(spec.vout_target_v)
    out.append(
        f'<line x1="{_fmt(px0)}" y1="{_fmt(ty)}" x2="{_fmt(px0 + pw)}" y2="{_fmt(ty)}" '
        f'stroke="#22c55e" stroke-width="1" stroke-dasharray="4 3" opacity="0.8"/>'
    )
    # Axis bounds
    out.append(
        f'<text x="{_fmt(px0 - 4)}" y="{_fmt(py0 + 6)}" text-anchor="end" fill="#94a3b8" '
        f'font-family="ui-monospace,monospace" font-size="9">{v_hi:.2f}V</text>'
    )
    out.append(
        f'<text x="{_fmt(px0 - 4)}" y="{_fmt(py0 + ph)}" text-anchor="end" fill="#94a3b8" '
        f'font-family="ui-monospace,monospace" font-size="9">{v_lo:.2f}V</text>'
    )
    out.append(
        f'<text x="{_fmt(px0 + pw)}" y="{_fmt(y0 + h - 6)}" text-anchor="end" fill="#94a3b8" '
        f'font-family="ui-monospace,monospace" font-size="9">{t_max - t_min:.1f} us</text>'
    )

    # Step load transition marker
    if sim.waveform_iload_a:
        il0 = sim.waveform_iload_a[0]
        step_idx = next((i for i, il in enumerate(sim.waveform_iload_a) if il > il0 * 1.05), None)
        if step_idx is not None:
            stx = sx(ts[step_idx])
            out.append(
                f'<line x1="{_fmt(stx)}" y1="{_fmt(py0)}" x2="{_fmt(stx)}" y2="{_fmt(py0 + ph)}" '
                f'stroke="#f59e0b" stroke-width="1" stroke-dasharray="3 2" opacity="0.8"/>'
            )
            out.append(
                f'<text x="{_fmt(stx + 3)}" y="{_fmt(py0 + 10)}" fill="#f59e0b" '
                f'font-family="system-ui,sans-serif" font-size="8.5">STEP LOAD</text>'
            )

    pts = " ".join(f"{sx(t):.1f},{sy(v):.1f}" for t, v in zip(ts, vs))
    out.append(f'<polyline points="{pts}" fill="none" stroke="#38bdf8" stroke-width="1.8"/>')
    return out


def _render_loss_bar_svg(eval_out: EvaluationOutput, x0: float, y0: float, w: float, h: float) -> list[str]:
    """Render stacked power-loss breakdown bar."""
    out: list[str] = [
        f'<rect x="{_fmt(x0)}" y="{_fmt(y0)}" width="{_fmt(w)}" height="{_fmt(h)}" '
        f'rx="6" fill="#0f172a" stroke="#334155" stroke-width="1"/>',
        f'<text x="{_fmt(x0 + 10)}" y="{_fmt(y0 + 18)}" fill="#e2e8f0" '
        f'font-family="system-ui,sans-serif" font-size="11" font-weight="600">'
        f"Power Loss Breakdown</text>",
    ]
    sim = eval_out.sim
    if sim is None or not sim.converged or sim.losses.total_w <= 1e-6:
        return out

    items = [
        ("Cond", sim.losses.conduction_w, "#3b82f6"),
        ("Sw", sim.losses.switching_w, "#f97316"),
        ("DCR", sim.losses.dcr_w, "#a855f7"),
        ("Trace", sim.losses.trace_w, "#14b8a6"),
        ("Snub", sim.losses.snubber_w, "#ef4444"),
    ]
    total = sim.losses.total_w
    bar_x = x0 + 12.0
    bar_y = y0 + 28.0
    bar_w = w - 24.0
    bar_h = 16.0
    cur_x = bar_x
    for _, val, color in items:
        seg_w = (val / total) * bar_w
        if seg_w > 0.5:
            out.append(
                f'<rect x="{_fmt(cur_x)}" y="{_fmt(bar_y)}" width="{_fmt(seg_w)}" height="{_fmt(bar_h)}" '
                f'fill="{color}"/>'
            )
            cur_x += seg_w

    # Legend row
    lx = bar_x
    ly = bar_y + 30.0
    for label, val, color in items:
        out.append(f'<rect x="{_fmt(lx)}" y="{_fmt(ly - 8)}" width="8" height="8" rx="1.5" fill="{color}"/>')
        out.append(
            f'<text x="{_fmt(lx + 11)}" y="{_fmt(ly)}" fill="#cbd5e1" '
            f'font-family="ui-monospace,monospace" font-size="9">{label}:{val:.2f}W</text>'
        )
        lx += bar_w / 5.0
    return out


def render_pcb_svg(
    spec: PowerSpec,
    eval_out: EvaluationOutput,
    *,
    title: str | None = None,
) -> str:
    """Render a complete, high-resolution PCB layout drawing + SPICE telemetry SVG."""
    W, H = 1020, 560
    left_w = 570
    margin = 48.0
    design = eval_out.design
    geom = eval_out.geometry
    sim = eval_out.sim

    header_title = title or f"{spec.name}  ({spec.spec_id})"
    status_color = "#10b981" if eval_out.passed else "#ef4444"
    status_label = "PASS" if eval_out.passed else f"FAIL: {eval_out.reason}"

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        f'<rect width="{W}" height="{H}" fill="#020617"/>',
        # Header bar
        f'<rect x="12" y="10" width="{W - 24}" height="44" rx="8" fill="#0f172a" stroke="#1e293b"/>',
        f'<text x="26" y="37" fill="#f8fafc" font-family="system-ui,-apple-system,sans-serif" '
        f'font-size="15" font-weight="700">{escape(header_title)}</text>',
        f'<rect x="{W - 295}" y="19" width="175" height="26" rx="13" fill="{status_color}" opacity="0.18" '
        f'stroke="{status_color}" stroke-width="1"/>',
        f'<text x="{W - 207}" y="36" text-anchor="middle" fill="{status_color}" '
        f'font-family="ui-monospace,monospace" font-size="11" font-weight="700">{escape(status_label[:22])}</text>',
        f'<text x="{W - 26}" y="38" text-anchor="end" fill="#f8fafc" '
        f'font-family="ui-monospace,monospace" font-size="16" font-weight="800">'
        f"Score {eval_out.score:.3f}</text>",
    ]

    # Left pane: PCB Canvas
    parts.append(
        f'<rect x="12" y="64" width="{left_w - 16}" height="{H - 76}" rx="8" fill="#0b1120" stroke="#1e293b"/>'
    )

    if design is not None and geom is not None:
        avail_w = (left_w - 16) - 2 * margin
        avail_h = (H - 76) - 2 * margin - 26
        scale = min(avail_w / max(1.0, design.board_w_mm), avail_h / max(1.0, design.board_h_mm))
        bw_px = design.board_w_mm * scale
        bh_px = design.board_h_mm * scale
        ox = 12 + ((left_w - 16) - bw_px) / 2.0
        oy = 64 + ((H - 76) - 24 - bh_px) / 2.0 + 6

        # Soldermask substrate
        parts.append(
            f'<rect x="{_fmt(ox)}" y="{_fmt(oy)}" width="{_fmt(bw_px)}" height="{_fmt(bh_px)}" '
            f'rx="4" fill="#0b3d2c" stroke="#facc15" stroke-width="2"/>'
        )
        # 5mm major grid
        gx = 5.0
        while gx < design.board_w_mm:
            px = ox + gx * scale
            parts.append(
                f'<line x1="{_fmt(px)}" y1="{_fmt(oy)}" x2="{_fmt(px)}" y2="{_fmt(oy + bh_px)}" '
                f'stroke="#14532d" stroke-width="0.8"/>'
            )
            gx += 5.0
        gy = 5.0
        while gy < design.board_h_mm:
            py = oy + gy * scale
            parts.append(
                f'<line x1="{_fmt(ox)}" y1="{_fmt(py)}" x2="{_fmt(ox + bw_px)}" y2="{_fmt(py)}" '
                f'stroke="#14532d" stroke-width="0.8"/>'
            )
            gy += 5.0

        # Hot-loop polygon highlight
        hl_pts = " ".join(f"{ox + px * scale:.1f},{oy + py * scale:.1f}" for px, py in geom.hot_loop_polygon)
        parts.append(
            f'<polygon points="{hl_pts}" fill="#f59e0b" fill-opacity="0.22" '
            f'stroke="#fbbf24" stroke-width="1.5" stroke-dasharray="5 3"/>'
        )

        # Bottom copper traces (blue), then Top copper traces (red)
        for layer, color, op in (("bottom", "#3b82f6", "0.55"), ("top", "#ef4444", "0.82")):
            for seg in geom.traces:
                if seg.layer != layer:
                    continue
                sw_px = max(2.0, seg.width_mm * scale)
                parts.append(
                    f'<line x1="{_fmt(ox + seg.x1_mm * scale)}" y1="{_fmt(oy + seg.y1_mm * scale)}" '
                    f'x2="{_fmt(ox + seg.x2_mm * scale)}" y2="{_fmt(oy + seg.y2_mm * scale)}" '
                    f'stroke="{color}" stroke-width="{_fmt(sw_px)}" stroke-linecap="round" opacity="{op}"/>'
                )

        # Components (bottom first, then top)
        for side in ("bottom", "top"):
            for box in geom.boxes.values():
                if box.side == side:
                    parts.extend(_render_component_svg(box, ox, oy, scale, design))

        # Thermal / GND vias on hot-loop vertices
        for vx, vy in geom.hot_loop_polygon:
            parts.append(
                f'<circle cx="{_fmt(ox + vx * scale)}" cy="{_fmt(oy + vy * scale)}" '
                f'r="3.2" fill="#020617" stroke="#eab308" stroke-width="1.4"/>'
            )

        # DRC violation red callouts
        for viol in geom.violations[:6]:
            vx = ox + max(0.0, min(design.board_w_mm, viol.x_mm)) * scale
            vy = oy + max(0.0, min(design.board_h_mm, viol.y_mm)) * scale
            parts.append(
                f'<circle cx="{_fmt(vx)}" cy="{_fmt(vy)}" r="12" fill="none" '
                f'stroke="#f43f5e" stroke-width="2" stroke-dasharray="3 2"/>'
            )

        # Dimension annotations
        parts.append(
            f'<text x="{_fmt(ox + bw_px / 2)}" y="{_fmt(oy - 10)}" text-anchor="middle" '
            f'fill="#fde047" font-family="ui-monospace,monospace" font-size="11">'
            f"← {design.board_w_mm:.1f} mm →</text>"
        )
        parts.append(
            f'<text x="{_fmt(ox - 12)}" y="{_fmt(oy + bh_px / 2)}" text-anchor="middle" '
            f'transform="rotate(-90 {_fmt(ox - 12)} {_fmt(oy + bh_px / 2)})" '
            f'fill="#fde047" font-family="ui-monospace,monospace" font-size="11">'
            f"← {design.board_h_mm:.1f} mm →</text>"
        )

        # PCB Legend footer
        parts.append(
            f'<text x="26" y="{H - 22}" fill="#94a3b8" font-family="ui-monospace,monospace" font-size="10">'
            f"Topology: {escape(design.topology)} | f_sw: {design.f_sw_khz:.0f}kHz | "
            f"HotLoop: {geom.hot_loop_area_mm2:.1f}mm² (L_par={geom.l_par_sw_nh:.1f}nH) | "
            f"R_trace={geom.r_trace_mohm:.1f}mΩ</text>"
        )
    else:
        parts.append(
            f'<text x="{left_w / 2}" y="{H / 2}" text-anchor="middle" fill="#94a3b8" '
            f'font-family="system-ui,sans-serif" font-size="13">Invalid Design JSON ({escape(eval_out.reason)})</text>'
        )

    # Right pane: KPI cards + Waveform + Loss Breakdown
    rx = left_w + 8
    rw = W - rx - 12

    kpis: list[tuple[str, str, str, bool]] = []
    if sim and sim.converged and geom:
        kpis = [
            (
                "損失モデルによる推定効率",
                f"{sim.efficiency * 100:.1f}%",
                f"target >= {spec.target_efficiency * 100:.0f}%",
                sim.efficiency >= spec.target_efficiency,
            ),
            (
                "Ripple (pp)",
                f"{sim.ripple_mv_pp:.1f} mVpp",
                f"max {spec.max_ripple_mv:.0f} mV",
                sim.ripple_mv_pp <= spec.max_ripple_mv,
            ),
            (
                "Step |ΔV| (max)",
                f"{max(sim.transient_drop_mv, sim.transient_overshoot_mv):.1f} mV",
                f"max {spec.max_transient_mv:.0f} mV",
                max(sim.transient_drop_mv, sim.transient_overshoot_mv) <= spec.max_transient_mv,
            ),
            (
                "Vsw Peak",
                f"{sim.v_sw_peak_v:.1f} V",
                f"Vds_max {spec.v_ds_max_v:.0f} V",
                sim.v_sw_peak_v <= spec.v_ds_max_v,
            ),
            (
                "Board Area",
                f"{geom.board_area_mm2:.0f} mm²",
                f"max {spec.max_area_mm2:.0f} mm²",
                geom.board_area_mm2 <= spec.max_area_mm2,
            ),
            (
                "Power Density",
                f"{geom.power_density_w_per_cm2:.1f} W/cm²",
                f"Pout {spec.p_out_w:.1f} W",
                geom.drc_passed,
            ),
        ]
    elif geom:
        kpis = [
            (
                "DRC",
                "PASS" if geom.drc_passed else f"{len(geom.violations)} errs",
                f"stage={eval_out.stage_reached}",
                geom.drc_passed,
            ),
            (
                "Board Area",
                f"{geom.board_area_mm2:.0f} mm²",
                f"max {spec.max_area_mm2:.0f} mm²",
                geom.board_area_mm2 <= spec.max_area_mm2,
            ),
            ("Hot Loop", f"{geom.hot_loop_area_mm2:.1f} mm²", f"L_par {geom.l_par_sw_nh:.1f} nH", True),
            ("Trace R", f"{geom.r_trace_mohm:.1f} mΩ", f"len {geom.total_trace_len_mm:.1f} mm", True),
        ]

    cols = 2
    cw = (rw - 10) / cols
    ch = 58.0
    for idx, (label, val, sub, ok) in enumerate(kpis):
        col = idx % cols
        row = idx // cols
        cx0 = rx + col * (cw + 10)
        cy0 = 64 + row * (ch + 8)
        accent = "#10b981" if ok else "#f43f5e"
        parts.append(
            f'<rect x="{_fmt(cx0)}" y="{_fmt(cy0)}" width="{_fmt(cw)}" height="{_fmt(ch)}" '
            f'rx="6" fill="#0f172a" stroke="#1e293b"/>'
        )
        parts.append(
            f'<rect x="{_fmt(cx0)}" y="{_fmt(cy0)}" width="3.5" height="{_fmt(ch)}" rx="1.5" fill="{accent}"/>'
        )
        parts.append(
            f'<text x="{_fmt(cx0 + 12)}" y="{_fmt(cy0 + 17)}" fill="#94a3b8" '
            f'font-family="system-ui,sans-serif" font-size="10">{escape(label)}</text>'
        )
        parts.append(
            f'<text x="{_fmt(cx0 + 12)}" y="{_fmt(cy0 + 37)}" fill="#f8fafc" '
            f'font-family="ui-monospace,monospace" font-size="16" font-weight="700">{escape(val)}</text>'
        )
        parts.append(
            f'<text x="{_fmt(cx0 + 12)}" y="{_fmt(cy0 + 51)}" fill="#64748b" '
            f'font-family="ui-monospace,monospace" font-size="9">{escape(sub)}</text>'
        )

    parts.extend(_render_waveform_svg(eval_out, spec, rx, 266, rw, 178))
    parts.extend(_render_loss_bar_svg(eval_out, rx, 454, rw, 94))
    parts.append("</svg>")
    return "\n".join(parts)


def export_kicad_pcb(spec: PowerSpec, design: PcbDesign, geom: GeometryResult) -> str:
    """Export a valid KiCad 8 `.kicad_pcb` S-expression file for the designed power PCB."""
    nets = ["", "VIN", "SW", "VOUT", "GND", "SW_SNUB", "SNUB_MID"]
    net_ids = {name: i for i, name in enumerate(nets)}

    lines = [
        '(kicad_pcb (version 20240108) (generator "power_pcb_evolft")',
        "  (general (thickness 1.6))",
        '  (paper "A4")',
        "  (layers",
        '    (0 "F.Cu" signal)',
        '    (31 "B.Cu" signal)',
        '    (36 "B.SilkS" user "B.Silkscreen")',
        '    (37 "F.SilkS" user "F.Silkscreen")',
        '    (44 "Edge.Cuts" user)',
        '    (46 "B.CrtYd" user "B.Courtyard")',
        '    (47 "F.CrtYd" user "F.Courtyard")',
        "  )",
    ]
    for name, nid in net_ids.items():
        lines.append(f'  (net {nid} "{name}")')

    # Board outline on Edge.Cuts
    w, h = design.board_w_mm, design.board_h_mm
    edges = [((0, 0), (w, 0)), ((w, 0), (w, h)), ((w, h), (0, h)), ((0, h), (0, 0))]
    for (x1, y1), (x2, y2) in edges:
        lines.append(
            f"  (gr_line (start {x1:.3f} {y1:.3f}) (end {x2:.3f} {y2:.3f}) "
            f'(layer "Edge.Cuts") (stroke (width 0.15) (type solid)))'
        )

    # Footprints
    for box in geom.boxes.values():
        cu_layer = "F.Cu" if box.side == "top" else "B.Cu"
        silk_layer = "F.SilkS" if box.side == "top" else "B.SilkS"
        crtyd_layer = "F.CrtYd" if box.side == "top" else "B.CrtYd"
        hw, hh = box.w_mm / 2.0, box.h_mm / 2.0
        pad_w = max(0.6, box.w_mm * 0.22)
        pad_h = max(0.6, box.h_mm * 0.72)
        lines.extend(
            [
                f'  (footprint "PowerPCB:{box.kind}_{box.name}" (layer "{cu_layer}")',
                f"    (at {box.cx_mm:.3f} {box.cy_mm:.3f} {box.rot_deg})",
                f'    (fp_text reference "{box.name}" (at 0 0) (layer "{silk_layer}") '
                f"(effects (font (size 0.9 0.9) (thickness 0.15))))",
                f"    (fp_rect (start {-hw:.3f} {-hh:.3f}) (end {hw:.3f} {hh:.3f}) "
                f'(layer "{crtyd_layer}") (stroke (width 0.12) (type solid)))',
                f'    (pad "1" smd rect (at {-hw + pad_w / 2:.3f} 0) (size {pad_w:.3f} {pad_h:.3f}) '
                f'(layers "{cu_layer}"))',
                f'    (pad "2" smd rect (at {hw - pad_w / 2:.3f} 0) (size {pad_w:.3f} {pad_h:.3f}) '
                f'(layers "{cu_layer}"))',
                "  )",
            ]
        )

    # Copper traces
    for seg in geom.traces:
        layer = "F.Cu" if seg.layer == "top" else "B.Cu"
        nid = net_ids.get(seg.net, 0)
        lines.append(
            f"  (segment (start {seg.x1_mm:.3f} {seg.y1_mm:.3f}) (end {seg.x2_mm:.3f} {seg.y2_mm:.3f}) "
            f'(width {seg.width_mm:.3f}) (layer "{layer}") (net {nid}))'
        )

    # Hot-loop GND vias
    for vx, vy in geom.hot_loop_polygon:
        lines.append(
            f'  (via (at {vx:.3f} {vy:.3f}) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net {net_ids["GND"]}))'
        )

    lines.append(")")
    return "\n".join(lines) + "\n"


@dataclass
class SnapshotLogger:
    """Periodically saves SVG PCB drawings, `.kicad_pcb` files, and an HTML gallery."""

    snapshot_dir: Path
    every_n: int = 10
    save_on_new_best: bool = True
    _counter: int = 0
    _best_scores: dict[str, float] = field(default_factory=dict)
    _records: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.snapshot_dir = Path(self.snapshot_dir)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)

    def maybe_log(
        self,
        spec: PowerSpec,
        eval_out: EvaluationOutput,
        *,
        tag: str = "",
        force: bool = False,
    ) -> Path | None:
        """Save PCB SVG + `.kicad_pcb` when triggered periodically or on new best score."""
        self._counter += 1
        if eval_out.design is None or eval_out.geometry is None:
            return None

        prev_best = self._best_scores.get(spec.spec_id, -1.0)
        is_new_best = eval_out.score > prev_best + 1e-4
        should_save = (
            force or (self.save_on_new_best and is_new_best) or (self.every_n > 0 and self._counter % self.every_n == 0)
        )
        if not should_save:
            return None

        if is_new_best:
            self._best_scores[spec.spec_id] = eval_out.score

        prefix = f"step{self._counter:04d}_{spec.spec_id}"
        if tag:
            prefix = f"{tag}_{prefix}"

        svg_path = self.snapshot_dir / f"{prefix}.svg"
        kicad_path = self.snapshot_dir / f"{prefix}.kicad_pcb"

        title = f"{tag + ' | ' if tag else ''}Step {self._counter} — {spec.name}"
        svg_path.write_text(render_pcb_svg(spec, eval_out, title=title), encoding="utf-8")
        kicad_path.write_text(export_kicad_pcb(spec, eval_out.design, eval_out.geometry), encoding="utf-8")

        self._records.append(
            {
                "step": self._counter,
                "tag": tag,
                "spec_id": spec.spec_id,
                "score": eval_out.score,
                "passed": eval_out.passed,
                "reason": eval_out.reason,
                "svg": svg_path.name,
                "kicad_pcb": kicad_path.name,
                "is_new_best": is_new_best,
            }
        )
        self._write_gallery()
        return svg_path

    def _write_gallery(self) -> None:
        meta_path = self.snapshot_dir / "snapshots.json"
        meta_path.write_text(json.dumps(self._records, indent=2), encoding="utf-8")

        cards: list[str] = []
        for rec in reversed(self._records[-40:]):
            badge = "BEST" if rec["is_new_best"] else f"Step {rec['step']}"
            cards.append(
                f'<div class="card">'
                f'<div class="meta"><b>{escape(badge)}</b> · {escape(rec["spec_id"])} · '
                f"Score: <b>{rec['score']:.3f}</b> ({escape(rec['reason'])}) · "
                f'<a href="{escape(rec["kicad_pcb"])}" download>Download .kicad_pcb</a></div>'
                f'<img src="{escape(rec["svg"])}" loading="lazy"/>'
                f"</div>"
            )
        html = (
            "<!doctype html><html><head><meta charset='utf-8'/>"
            "<title>PowerPCB Evolution Gallery</title>"
            "<style>body{background:#020617;color:#e2e8f0;font-family:system-ui,sans-serif;margin:20px}"
            ".card{background:#0f172a;border:1px solid #1e293b;border-radius:10px;padding:12px;margin-bottom:18px}"
            ".meta{font-size:13px;margin-bottom:8px;color:#cbd5e1} a{color:#38bdf8}"
            "img{width:100%;max-width:1020px;border-radius:6px;display:block}</style></head><body>"
            "<h1>PowerPCB Evolution Gallery (Latest First)</h1>" + "\n".join(cards) + "</body></html>"
        )
        (self.snapshot_dir / "index.html").write_text(html, encoding="utf-8")
