"""Comparison Experiment & Held-out OOD Transfer Evaluation Harness (SVG/HTML Reports)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from html import escape
import json
from pathlib import Path
from typing import Any, Callable

from power_pcb.benchmarks import format_spec_prompt, get_audit_specs, get_holdout_specs
from power_pcb.renderer import export_kicad_pcb, render_pcb_svg
from power_pcb.schema import PowerSpec
from power_pcb.scoring import EvaluationOutput, evaluate_design
from power_pcb.simulator import SimBackend


@dataclass
class MethodPoint:
    """One checkpoint / budget point on a learning or transfer curve."""

    step_label: str  # e.g., "Gen 0", "Gen 1", or "Eval 20"
    x_value: float
    mean_score: float
    pass_rate: float
    per_spec_scores: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MethodSeries:
    """Trajectory of one experimental condition (e.g., Frontier vs Fixed Search vs Continual FT)."""

    name: str
    color: str
    points: list[MethodPoint] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "color": self.color,
            "points": [p.to_dict() for p in self.points],
        }


def evaluate_policy_on_specs(
    specs: list[PowerSpec],
    generate_fn: Callable[[str, PowerSpec], str],
    *,
    backend: SimBackend = "auto",
    snapshot_dir: Path | None = None,
    tag: str = "",
) -> tuple[float, float, dict[str, EvaluationOutput]]:
    """Run a zero-shot policy on a list of PowerSpecs and optionally save PCB drawings."""
    outputs: dict[str, EvaluationOutput] = {}
    scores: list[float] = []
    passed_count = 0

    if snapshot_dir is not None:
        snapshot_dir.mkdir(parents=True, exist_ok=True)

    for spec in specs:
        prompt = format_spec_prompt(spec)
        completion = generate_fn(prompt, spec)
        out = evaluate_design(
            spec,
            completion,
            backend=backend,
            skip_sim_on_drc_fail=False,  # Always render full waveform for benchmark reports
        )
        outputs[spec.spec_id] = out
        scores.append(out.score)
        if out.passed:
            passed_count += 1

        if snapshot_dir is not None and out.design is not None and out.geometry is not None:
            stem = f"{tag}_{spec.spec_id}" if tag else spec.spec_id
            (snapshot_dir / f"{stem}.svg").write_text(
                render_pcb_svg(spec, out, title=f"{tag} | {spec.name}"), encoding="utf-8"
            )
            (snapshot_dir / f"{stem}.kicad_pcb").write_text(
                export_kicad_pcb(spec, out.design, out.geometry), encoding="utf-8"
            )

    mean_score = sum(scores) / max(1, len(scores))
    pass_rate = passed_count / max(1, len(scores))
    return round(mean_score, 4), round(pass_rate, 4), outputs


def render_comparison_svg(
    title: str,
    x_label: str,
    y_label: str,
    series_list: list[MethodSeries],
    *,
    width: int = 720,
    height: int = 340,
) -> str:
    """Render a clean multi-series SVG line chart for Colab / browser presentation."""
    pad_l, pad_r, pad_t, pad_b = 58.0, 26.0, 52.0, 48.0
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    all_x = [p.x_value for s in series_list for p in s.points] or [0.0, 1.0]
    x_min, x_max = min(all_x), max(all_x)
    if x_max <= x_min:
        x_max = x_min + 1.0

    def sx(x: float) -> float:
        return pad_l + (x - x_min) / (x_max - x_min) * pw

    def sy(y: float) -> float:
        return pad_t + ph - max(0.0, min(1.0, y)) * ph

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        f'<rect width="{width}" height="{height}" rx="8" fill="#0f172a" stroke="#1e293b"/>',
        f'<text x="20" y="28" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="14" font-weight="700">{escape(title)}</text>',
    ]

    # Horizontal grid lines (0.0 .. 1.0)
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        ty = sy(tick)
        parts.append(
            f'<line x1="{pad_l:.1f}" y1="{ty:.1f}" x2="{pad_l + pw:.1f}" y2="{ty:.1f}" '
            f'stroke="#1e293b" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_l - 8:.1f}" y="{ty + 4:.1f}" text-anchor="end" fill="#94a3b8" '
            f'font-family="ui-monospace,monospace" font-size="10">{tick:.2f}</text>'
        )

    x_labels: dict[float, str] = {}
    for series in series_list:
        for point in series.points:
            x_labels.setdefault(point.x_value, point.step_label)
    for x, label in sorted(x_labels.items()):
        parts.append(
            f'<text x="{sx(x):.1f}" y="{pad_t + ph + 18:.1f}" text-anchor="middle" fill="#94a3b8" '
            f'font-family="ui-monospace,monospace" font-size="10">{escape(label)}</text>'
        )

    parts.append(
        f'<text x="{pad_l + pw / 2:.1f}" y="{height - 10}" text-anchor="middle" fill="#cbd5e1" '
        f'font-family="system-ui,sans-serif" font-size="11">{escape(x_label)}</text>'
    )
    parts.append(
        f'<text x="16" y="{pad_t + ph / 2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 16 {pad_t + ph / 2:.1f})" fill="#cbd5e1" '
        f'font-family="system-ui,sans-serif" font-size="11">{escape(y_label)}</text>'
    )

    # Legend in top-right
    lx = pad_l
    for s in series_list:
        parts.append(f'<rect x="{lx:.1f}" y="36" width="12" height="4" rx="2" fill="{s.color}"/>')
        parts.append(
            f'<text x="{lx + 16:.1f}" y="41" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10.5">'
            f'{escape(s.name)}</text>'
        )
        lx += max(135.0, len(s.name) * 7.2 + 28.0)

    # Series polylines & markers
    for s in series_list:
        if not s.points:
            continue
        pts = " ".join(f"{sx(p.x_value):.1f},{sy(p.mean_score):.1f}" for p in s.points)
        parts.append(
            f'<polyline points="{pts}" fill="none" stroke="{s.color}" stroke-width="2.6" stroke-linejoin="round"/>'
        )
        for p in s.points:
            cx, cy = sx(p.x_value), sy(p.mean_score)
            parts.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4" fill="{s.color}" stroke="#0f172a" stroke-width="1.5"/>'
            )
            parts.append(
                f'<text x="{cx:.1f}" y="{cy - 8:.1f}" text-anchor="middle" fill="{s.color}" '
                f'font-family="ui-monospace,monospace" font-size="9.5" font-weight="700">{p.mean_score:.2f}</text>'
            )

    parts.append("</svg>")
    return "\n".join(parts)


def write_comparison_report(
    out_dir: Path,
    budget_series: list[MethodSeries],
    audit_transfer_series: list[MethodSeries],
    pcb_before_svg_rel: str | None = None,
    pcb_after_svg_rel: str | None = None,
    *,
    policy_comparison: bool = False,
) -> Path:
    """Write self-contained HTML + JSON comparison report with both curves & PCB before/after."""
    out_dir.mkdir(parents=True, exist_ok=True)
    chart1 = render_comparison_svg(
        "1. Holdout Policy Comparison" if policy_comparison else
        "1. Same-Budget Comparison (Frontier vs Fixed Search vs Continual FT Swarm)",
        "Policy" if policy_comparison else "Cumulative Verifier Evaluations / Generation",
        "Holdout Mean Score",
        budget_series,
    )
    chart2 = render_comparison_svg(
        "2. Held-out OOD Audit Transfer (Zero-shot on Unseen 48V->0.9V / Burst Specs)",
        "Policy" if policy_comparison else "FT Generation",
        "Audit OOD Score",
        audit_transfer_series,
    )

    (out_dir / "chart_budget_comparison.svg").write_text(chart1, encoding="utf-8")
    (out_dir / "chart_audit_transfer.svg").write_text(chart2, encoding="utf-8")
    (out_dir / "comparison_data.json").write_text(
        json.dumps(
            {
                "budget_comparison": [s.to_dict() for s in budget_series],
                "audit_transfer": [s.to_dict() for s in audit_transfer_series],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    pcb_block = ""
    if pcb_before_svg_rel and pcb_after_svg_rel:
        pcb_block = (
            "<h2>3. Actual PCB Drawing Evolution (Before vs After Continual FT)</h2>"
            "<div class='grid'>"
            f"<div><h3>Gen 0 (Before FT)</h3><img src='{escape(pcb_before_svg_rel)}'/></div>"
            f"<div><h3>Gen N (After Continual FT)</h3><img src='{escape(pcb_after_svg_rel)}'/></div>"
            "</div>"
        )

    html = (
        "<!doctype html><html><head><meta charset='utf-8'/>"
        "<title>PowerPCB Continual FT Comparison Report</title>"
        "<style>body{background:#020617;color:#e2e8f0;font-family:system-ui,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px}"
        "h1,h2,h3{color:#f8fafc} .chart{margin:16px 0} .grid{display:grid;grid-template-columns:1fr;gap:18px}"
        "img{width:100%;border-radius:8px;border:1px solid #1e293b}</style></head><body>"
        "<h1>PowerPCB Continual FT — Benchmark &amp; Transfer Report</h1>"
        f"<div class='chart'>{chart1}</div>"
        f"<div class='chart'>{chart2}</div>"
        f"{pcb_block}"
        "</body></html>"
    )
    report_path = out_dir / "comparison_report.html"
    report_path.write_text(html, encoding="utf-8")
    return report_path
