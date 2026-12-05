from __future__ import annotations

import re
from pathlib import Path
from typing import Any


def parse_gerber_layer(path: Path) -> dict[str, Any]:
    """Lightweight RS-274X Gerber parser for Altium 4.4 mm Gerbers."""
    text = path.read_text(errors="ignore")
    scale = 1e-4  # %FSAX44Y44*% -> 4 integer, 4 decimal digits
    if "%FSAX45Y45" in text or "%FSLAX45Y45" in text:
        scale = 1e-5

    apertures: dict[int, tuple[str, float, float]] = {}
    for m in re.finditer(r"%ADD(\d+)([CR]),([\d.]+)(?:X([\d.]+))?", text):
        dcode = int(m.group(1))
        shape = m.group(2)
        w = float(m.group(3))
        h = float(m.group(4) or m.group(3))
        apertures[dcode] = (shape, w, h)

    cur_d = 10
    cur_x, cur_y = 0.0, 0.0
    in_region = False
    region_pts: list[tuple[float, float]] = []

    lines: list[tuple[float, float, float, float, float]] = []
    pads: list[tuple[float, float, float, float]] = []
    polygons: list[list[tuple[float, float]]] = []

    for raw in text.splitlines():
        s = raw.strip()
        if not s or s.startswith("G04") or s.startswith("%"):
            continue
        if s.startswith("G36"):
            in_region = True
            region_pts = []
            continue
        if s.startswith("G37"):
            if in_region and len(region_pts) >= 3:
                polygons.append(region_pts)
            in_region = False
            region_pts = []
            continue

        dm = re.match(r"^(?:G54)?D(\d+)\*$", s)
        if dm:
            code = int(dm.group(1))
            if code >= 10:
                cur_d = code
            continue

        cm = re.match(r"^(?:X([-\d]+))?(?:Y([-\d]+))?(?:D0?([123]))?\*$", s)
        if not cm:
            continue
        nx = int(cm.group(1)) * scale if cm.group(1) is not None else cur_x
        ny = int(cm.group(2)) * scale if cm.group(2) is not None else cur_y
        op = int(cm.group(3) or 2)

        if in_region:
            if op == 2 and len(region_pts) >= 3:
                polygons.append(region_pts)
                region_pts = []
            region_pts.append((nx, ny))
        else:
            ap = apertures.get(cur_d, ("C", 0.25, 0.25))
            if op == 1:
                lines.append((cur_x, cur_y, nx, ny, max(0.12, ap[1])))
            elif op == 3:
                pads.append((nx, ny, max(0.2, ap[1]), max(0.2, ap[2])))

        cur_x, cur_y = nx, ny

    return {"lines": lines, "pads": pads, "polygons": polygons}


def build_ti_pmp23340_svg(gerber_dir: Path, gen: int, passed: bool, loss_w: float) -> tuple[str, float, float]:
    """Render real TI PMP23340 1.1kW 48V-to-12V GaN Data-Center Module SVG from Gerbers."""
    gtl = parse_gerber_layer(gerber_dir / "PMP23340_C2KE3.GTL")
    gto = parse_gerber_layer(gerber_dir / "PMP23340_C2KE3.GTO")
    gtp = parse_gerber_layer(gerber_dir / "PMP23340_C2KE3.GTP")
    gm1 = parse_gerber_layer(gerber_dir / "PMP23340_C2KE3.GM1")

    # Compute board bounds from GM1 outline
    xs: list[float] = []
    ys: list[float] = []
    for x1, y1, x2, y2, _ in gm1["lines"]:
        xs.extend([x1, x2])
        ys.extend([y1, y2])
    if not xs:
        for x1, y1, x2, y2, _ in gtl["lines"]:
            xs.extend([x1, x2])
            ys.extend([y1, y2])

    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    bw = round(max_x - min_x, 2)
    bh = round(max_y - min_y, 2)
    pad = 2.0

    heat = min(1.0, max(0.0, (loss_w - 0.5) / 1.3))
    copper_col = "#1e8449" if passed else ("#c2410c" if heat > 0.5 else "#27ae60")
    pad_col = "#e5b83b" if passed else ("#ff6a2b" if heat > 0.5 else "#d4af37")
    width_mult = 0.8 + gen * 0.14

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{min_x-pad:.2f} {min_y-pad:.2f} {bw+pad*2:.2f} {bh+pad*2:.2f}" style="background:#eeeeec">',
        f'<rect x="{min_x:.2f}" y="{min_y:.2f}" width="{bw:.2f}" height="{bh:.2f}" rx="0.8" fill="#0d3820" stroke="#d4af37" stroke-width="0.25"/>',
    ]

    # Copper pours
    for poly in gtl["polygons"][:350]:
        pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in poly)
        out.append(f'<polygon points="{pts}" fill="{copper_col}" opacity="0.55"/>')

    # Copper traces
    for x1, y1, x2, y2, w in gtl["lines"]:
        out.append(
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{copper_col}" stroke-width="{w*width_mult:.2f}" stroke-linecap="round" opacity="0.9"/>'
        )

    # SMD pads (paste + copper)
    for px, py, pw, ph in gtp["pads"] + gtl["pads"][:400]:
        out.append(
            f'<rect x="{px-pw/2:.2f}" y="{py-ph/2:.2f}" width="{pw:.2f}" height="{ph:.2f}" rx="0.06" fill="{pad_col}" opacity="0.92"/>'
        )

    # Silkscreen
    for x1, y1, x2, y2, w in gto["lines"][:1200]:
        out.append(
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="#f8fafc" stroke-width="{max(0.08, w):.2f}" opacity="0.72"/>'
        )

    out.append("</svg>")
    return "\n".join(out), bw, bh
