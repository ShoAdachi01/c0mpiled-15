from __future__ import annotations

import re
from pathlib import Path
from typing import Any


def _extract_blocks(text: str, prefix: str) -> list[str]:
    """Extract balanced top-level S-expression blocks starting with prefix."""
    blocks: list[str] = []
    idx = 0
    n = len(text)
    plen = len(prefix)
    while idx < n:
        pos = text.find(prefix, idx)
        if pos == -1:
            break
        depth = 0
        i = pos
        while i < n:
            ch = text[i]
            if ch == '(':
                depth += 1
            elif ch == ')':
                depth -= 1
                if depth == 0:
                    blocks.append(text[pos : i + 1])
                    idx = i + 1
                    break
            i += 1
        else:
            break
    return blocks


def parse_kicad_pcb(path: Path) -> dict[str, Any]:
    text = path.read_text(errors="ignore")

    # 1. Copper segments
    segments: list[dict[str, Any]] = []
    seg_re = re.compile(
        r"\(segment\s+\(start\s+([-\d.]+)\s+([-\d.]+)\)\s+\(end\s+([-\d.]+)\s+([-\d.]+)\)\s+\(width\s+([-\d.]+)\)\s+\(layer\s+\"([^\"]+)\""
    )
    for m in seg_re.finditer(text):
        segments.append(
            {
                "x1": float(m.group(1)),
                "y1": float(m.group(2)),
                "x2": float(m.group(3)),
                "y2": float(m.group(4)),
                "w": float(m.group(5)),
                "layer": m.group(6),
            }
        )

    # 2. Vias
    vias: list[dict[str, Any]] = []
    via_re = re.compile(r"\(via\s+\(at\s+([-\d.]+)\s+([-\d.]+)\)\s+\(size\s+([-\d.]+)\)\s+\(drill\s+([-\d.]+)\)")
    for m in via_re.finditer(text):
        vias.append(
            {
                "x": float(m.group(1)),
                "y": float(m.group(2)),
                "size": float(m.group(3)),
                "drill": float(m.group(4)),
            }
        )

    # 3. Footprints
    footprints: list[dict[str, Any]] = []
    fp_blocks = _extract_blocks(text, "(footprint ")
    xs: list[float] = []
    ys: list[float] = []

    for blk in fp_blocks:
        hm = re.match(r'\(footprint\s+"([^"]+)"', blk)
        fp_name = hm.group(1) if hm else "unknown"
        lm = re.search(r'\(layer\s+"([^"]+)"\)', blk)
        layer = lm.group(1) if lm else "F.Cu"
        am = re.search(r"\n\s*\(at\s+([-\d.]+)\s+([-\d.]+)(?:\s+([-\d.]+))?\)", blk)
        if not am:
            continue
        fx, fy = float(am.group(1)), float(am.group(2))
        frot = float(am.group(3) or 0.0)
        xs.append(fx)
        ys.append(fy)

        rm = re.search(r'\(fp_text\s+reference\s+"([^"]+)"', blk)
        if not rm:
            rm = re.search(r'\(property\s+"Reference"\s+"([^"]+)"', blk)
        ref = rm.group(1) if rm else ""

        # Compute footprint size from pads
        pads = re.findall(
            r"\(pad\s+\"[^\"]*\"\s+\w+\s+\w+\s+\(at\s+([-\d.]+)\s+([-\d.]+)(?:\s+[-\d.]+)?\)\s+\(size\s+([-\d.]+)\s+([-\d.]+)\)",
            blk,
        )
        if pads:
            pxs = [float(p[0]) for p in pads]
            pys = [float(p[1]) for p in pads]
            pws = [float(p[2]) for p in pads]
            phs = [float(p[3]) for p in pads]
            w_mm = max(1.2, (max(pxs) - min(pxs)) + max(pws))
            h_mm = max(1.2, (max(pys) - min(pys)) + max(phs))
        else:
            w_mm, h_mm = 3.0, 3.0

        # Clamp outliers and classify component height/type
        w_mm = min(w_mm, 24.0)
        h_mm = min(h_mm, 24.0)
        low_fp = fp_name.lower()
        if ref.startswith("L") or "inductor" in low_fp or "choke" in low_fp:
            kind = "inductor"
            z_mm = 6.5
        elif ref.startswith("T") or "transformer" in low_fp:
            kind = "transformer"
            z_mm = 11.0
        elif ref.startswith("J") or "conn" in low_fp or "atx" in low_fp or "terminal" in low_fp:
            kind = "connector"
            z_mm = 9.0
        elif ref.startswith("C") and (w_mm > 5.0 or "cp_" in low_fp or "radial" in low_fp):
            kind = "cap_elec"
            z_mm = 8.5
        elif ref.startswith("Q") or ref.startswith("U") or ref.startswith("D"):
            kind = "ic"
            z_mm = 1.8
        else:
            kind = "smd"
            z_mm = 1.1

        footprints.append(
            {
                "ref": ref,
                "fp": fp_name,
                "x": fx,
                "y": fy,
                "rot": frot,
                "layer": layer,
                "w": round(w_mm, 2),
                "h": round(h_mm, 2),
                "z": z_mm,
                "kind": kind,
            }
        )

    # 4. Edge.Cuts bounding box (fallback to footprints + margin)
    edge_pts = re.findall(
        r"\(gr_(?:line|rect)\s+\(start\s+([-\d.]+)\s+([-\d.]+)\)\s+\(end\s+([-\d.]+)\s+([-\d.]+)\)[^)]*\(layer\s+\"Edge\.Cuts\"\)",
        text,
    )
    if edge_pts:
        exs = [float(p[0]) for p in edge_pts] + [float(p[2]) for p in edge_pts]
        eys = [float(p[1]) for p in edge_pts] + [float(p[3]) for p in edge_pts]
        min_x, max_x = min(exs), max(exs)
        min_y, max_y = min(eys), max(eys)
    elif xs and ys:
        min_x, max_x = min(xs) - 8.0, max(xs) + 8.0
        min_y, max_y = min(ys) - 8.0, max(ys) + 8.0
    else:
        min_x, max_x, min_y, max_y = 0.0, 100.0, 0.0, 80.0

    cx = (min_x + max_x) / 2.0
    cy = (min_y + max_y) / 2.0
    board_w = round(max_x - min_x, 2)
    board_h = round(max_y - min_y, 2)

    # Center all coordinates around (0, 0)
    for fp in footprints:
        fp["x"] = round(fp["x"] - cx, 2)
        fp["y"] = round(fp["y"] - cy, 2)
    for seg in segments:
        seg["x1"] = round(seg["x1"] - cx, 2)
        seg["y1"] = round(seg["y1"] - cy, 2)
        seg["x2"] = round(seg["x2"] - cx, 2)
        seg["y2"] = round(seg["y2"] - cy, 2)
    for v in vias:
        v["x"] = round(v["x"] - cx, 2)
        v["y"] = round(v["y"] - cy, 2)

    return {
        "source": path.name,
        "board_w_mm": board_w,
        "board_h_mm": board_h,
        "footprints": footprints,
        "segments": segments,
        "vias": vias,
    }


def render_kicad_svg(board: dict[str, Any], gen: int, passed: bool, loss_w: float) -> str:
    """Render a crisp 2D CAD SVG directly from parsed KiCad PCB geometry."""
    w = board["board_w_mm"]
    h = board["board_h_mm"]
    pad = 6.0
    vx = -w / 2.0 - pad
    vy = -h / 2.0 - pad
    vw = w + pad * 2
    vh = h + pad * 2

    heat = min(1.0, max(0.0, (loss_w - 0.5) / 1.3))
    spread = 1.0 + max(0.0, (4 - gen) / 4.0) * 0.08  # Gen 0 slightly wider loop -> Gen 4 tight
    trace_mult = 0.78 + gen * 0.22
    top_trace_col = "#1e8449" if passed else ("#d97706" if heat > 0.5 else "#27ae60")
    hot_ic_fill = "#ea580c" if (not passed and heat > 0.55) else "#27272a"

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{vx:.2f} {vy:.2f} {vw:.2f} {vh:.2f}" style="background:#eeeeec">',
        f'<rect x="{-w/2:.2f}" y="{-h/2:.2f}" width="{w:.2f}" height="{h:.2f}" rx="1.5" fill="#0e3b22" stroke="#d4af37" stroke-width="0.45"/>',
    ]

    for seg in board["segments"]:
        tw = max(0.22, seg["w"] * trace_mult)
        col = "#166534" if seg["layer"].startswith("B.") else top_trace_col
        lines.append(
            f'<line x1="{seg["x1"]*spread:.2f}" y1="{seg["y1"]*spread:.2f}" x2="{seg["x2"]*spread:.2f}" y2="{seg["y2"]*spread:.2f}" stroke="{col}" stroke-width="{tw:.2f}" stroke-linecap="round" opacity="0.88"/>'
        )

    for v in board["vias"]:
        lines.append(
            f'<circle cx="{v["x"]*spread:.2f}" cy="{v["y"]*spread:.2f}" r="0.45" fill="#e5b83b"/><circle cx="{v["x"]*spread:.2f}" cy="{v["y"]*spread:.2f}" r="0.2" fill="#0a0f0d"/>'
        )

    for fp in board["footprints"]:
        fw = max(1.0, fp["w"])
        fh = max(1.0, fp["h"])
        x0 = -fw / 2.0
        y0 = -fh / 2.0
        kind = fp["kind"]
        if kind == "cap_elec":
            fill, stroke = "#1e40af", "#93c5fd"
        elif kind == "connector":
            fill, stroke = "#18181b", "#e5b83b"
        elif kind == "ic":
            is_pow = fp["ref"].startswith("Q") or fp["ref"].startswith("U")
            fill, stroke = (hot_ic_fill if is_pow else "#18181b"), "#cbd5e1"
        else:
            fill, stroke = ("#3f3f46" if fp["ref"].startswith("R") else "#b48a5a"), "#e4e4e7"

        lines.append(
            f'<g transform="translate({fp["x"]*spread:.2f},{fp["y"]*spread:.2f}) rotate({-fp["rot"]})">'
            f'<rect x="{x0:.2f}" y="{y0:.2f}" width="{fw:.2f}" height="{fh:.2f}" rx="0.25" fill="{fill}" stroke="{stroke}" stroke-width="0.2"/>'
            f"</g>"
        )

    lines.append(
        f'<text x="{-w/2 + 2:.2f}" y="{h/2 - 2:.2f}" font-family="monospace" font-size="3.2" fill="#e5e7eb">{board["source"]} · GEN {gen} · {w:.0f}x{h:.0f}mm</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines)
