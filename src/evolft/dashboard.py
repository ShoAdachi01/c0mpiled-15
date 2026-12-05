"""Self-contained Live Dashboard HTML generator and local HTTP polling server."""

from __future__ import annotations

import html as html_lib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from typing import Any

from evolft.storage import RunStorage


def load_dashboard_payload(run_dir: str | Path) -> dict[str, Any]:
    storage = RunStorage(run_dir)
    config = storage.load_config()
    state = storage.load_state() or {}
    state.pop("last_cycle", None)
    buffer = storage.load_buffer()
    return {
        "config": config.to_dict() if config else {},
        "state": state,
        "generations": [record.to_dict() for record in storage.load_generations()],
        "buffer": {
            "grpo_problems": len(buffer.grpo_pool),
            "sft_examples": len(buffer.sft_pool),
            "failure_reasons": buffer.failure_log["reason_counts"],
            "explore_progress": buffer.explore_progress,
        },
    }


def _build_score_svg(
    baseline_score: float | None, generations: list[dict[str, Any]]
) -> str:
    w, h = 720, 240
    pad_l, pad_r, pad_t, pad_b = 46, 20, 24, 32
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    points: list[dict[str, Any]] = []
    if baseline_score is not None:
        points.append(
            {
                "gen": 0,
                "champ": float(baseline_score),
                "challenger": float(baseline_score),
                "effective": float(baseline_score),
                "alpha": 1.0,
                "train": None,
                "audit": None,
                "promoted": True,
            }
        )

    running_champ = float(baseline_score) if baseline_score is not None else 0.0
    for rec in generations:
        g = int(rec["generation"])
        raw_challenger = rec["challenger_score"]
        challenger = float(raw_challenger) if raw_challenger is not None else None
        promoted = bool(rec["promoted"])
        raw_eff = rec.get("effective_score")
        effective = (
            float(raw_eff)
            if raw_eff is not None
            else (challenger if promoted else running_champ)
        )
        alpha = float(rec.get("selected_alpha", 1.0 if promoted else 0.0))
        raw_audit = rec.get("audit_score")
        audit = float(raw_audit) if raw_audit is not None else None
        if promoted:
            running_champ = effective
        points.append(
            {
                "gen": g,
                "champ": running_champ,
                "challenger": challenger,
                "effective": effective,
                "alpha": alpha,
                "train": float(rec["train_mean_reward"]) if challenger is not None else None,
                "audit": audit,
                "promoted": promoted,
            }
        )

    if not points:
        return (
            f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}">'
            f'<text x="{w/2}" y="{h/2}" text-anchor="middle" fill="#94a3b8" font-size="13">'
            "No generations recorded yet.</text></svg>"
        )

    max_gen = max(1, max(p["gen"] for p in points))

    def x_pos(gen: int) -> float:
        return pad_l + (gen / max_gen) * plot_w

    def y_pos(score: float) -> float:
        clamped = max(0.0, min(1.0, score))
        return pad_t + (1.0 - clamped) * plot_h

    grid_lines: list[str] = []
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = y_pos(tick)
        grid_lines.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{w - pad_r}" y2="{yy:.1f}" '
            'stroke="#1e293b" stroke-width="1" />'
        )
        grid_lines.append(
            f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" text-anchor="end" '
            f'fill="#94a3b8" font-size="10">{tick:.2f}</text>'
        )

    x_labels: list[str] = []
    for p in points:
        xx = x_pos(p["gen"])
        x_labels.append(
            f'<text x="{xx:.1f}" y="{h - 10}" text-anchor="middle" '
            f'fill="#94a3b8" font-size="10">G{p["gen"]}</text>'
        )

    champ_pts = " ".join(f"{x_pos(p['gen']):.1f},{y_pos(p['champ']):.1f}" for p in points)
    champ_line = (
        f'<polyline fill="none" stroke="#22c55e" stroke-width="2.5" points="{champ_pts}" />'
    )

    train_coords = [
        f"{x_pos(p['gen']):.1f},{y_pos(p['train']):.1f}"
        for p in points
        if p["train"] is not None
    ]
    train_line = ""
    if len(train_coords) >= 2:
        train_line = (
            f'<polyline fill="none" stroke="#38bdf8" stroke-width="1.8" '
            f'stroke-dasharray="4 3" points="{" ".join(train_coords)}" />'
        )
    elif len(train_coords) == 1:
        cx_s, cy_s = train_coords[0].split(",")
        train_line = f'<circle cx="{cx_s}" cy="{cy_s}" r="3.5" fill="#38bdf8" />'

    # Tier-2 Audit Bench line & amber diamond markers
    audit_pts = [
        (x_pos(p["gen"]), y_pos(p["audit"]), p["gen"], float(p["audit"]))
        for p in points
        if p["audit"] is not None
    ]
    audit_svg_parts: list[str] = []
    if len(audit_pts) >= 2:
        audit_coords = " ".join(f"{ax:.1f},{ay:.1f}" for ax, ay, _, _ in audit_pts)
        audit_svg_parts.append(
            f'<polyline fill="none" stroke="#f59e0b" stroke-width="1.8" '
            f'stroke-dasharray="2 2" points="{audit_coords}" />'
        )
    for ax, ay, agen, aval in audit_pts:
        diamond_pts = (
            f"{ax:.1f},{ay - 5.5:.1f} {ax + 5.5:.1f},{ay:.1f} "
            f"{ax:.1f},{ay + 5.5:.1f} {ax - 5.5:.1f},{ay:.1f}"
        )
        audit_svg_parts.append(
            f'<polygon points="{diamond_pts}" fill="#f59e0b" stroke="#0f172a" stroke-width="1.2">'
            f"<title>G{agen} Audit Bench: {aval:.3f}</title></polygon>"
        )

    dots: list[str] = []
    for p in points:
        is_soup = bool(p["promoted"] and p["gen"] > 0 and p["alpha"] < 0.9999)
        dot_val = p["effective"] if is_soup else p["challenger"]
        if dot_val is None:
            continue
        cx = x_pos(p["gen"])
        cy = y_pos(dot_val)
        color = "#22c55e" if p["promoted"] else "#ef4444"
        stroke = "#f59e0b" if is_soup else "#0f172a"
        stroke_w = "2.0" if is_soup else "1.5"
        if p["gen"] == 0:
            label = "Baseline"
        elif is_soup:
            label = f"PROMOTED LoRA Soup alpha={p['alpha']:.2f}, raw={p['challenger']:.3f}"
        elif p["promoted"]:
            label = "PROMOTED"
        else:
            label = "ROLLED BACK"
        dots.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="{color}" '
            f'stroke="{stroke}" stroke-width="{stroke_w}">'
            f"<title>G{p['gen']}: {dot_val:.3f} ({label})</title></circle>"
        )

    legend = (
        f'<g transform="translate({pad_l + 6}, {pad_t - 6})">'
        '<line x1="0" y1="0" x2="16" y2="0" stroke="#22c55e" stroke-width="2.5"/>'
        '<text x="20" y="3" fill="#cbd5e1" font-size="10">Champion Holdout</text>'
        '<line x1="122" y1="0" x2="138" y2="0" stroke="#38bdf8" stroke-width="1.8" stroke-dasharray="4 3"/>'
        '<text x="142" y="3" fill="#cbd5e1" font-size="10">Train Mean Reward</text>'
        '<polygon points="256,-4.5 260.5,0 256,4.5 251.5,0" fill="#f59e0b"/>'
        '<text x="265" y="3" fill="#cbd5e1" font-size="10">Audit Bench</text>'
        '<circle cx="342" cy="0" r="4" fill="#22c55e"/>'
        '<text x="350" y="3" fill="#cbd5e1" font-size="10">PASS</text>'
        '<circle cx="390" cy="0" r="4" fill="#ef4444"/>'
        '<text x="398" y="3" fill="#cbd5e1" font-size="10">ROLLBACK</text>'
        "</g>"
    )

    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-height:250px">'
        + "".join(grid_lines)
        + "".join(x_labels)
        + train_line
        + champ_line
        + "".join(audit_svg_parts)
        + "".join(dots)
        + legend
        + "</svg>"
    )


def render_dashboard_html(run_dir: Path, live_poll: bool = False) -> str:
    payload = load_dashboard_payload(run_dir)
    config, state, buffer = payload["config"], payload["state"], payload["buffer"]
    generations = payload["generations"]
    escape = html_lib.escape

    def score(value: float | None) -> str:
        return "–" if value is None else f"{value:.3f}"

    rows = []
    for cycle in reversed(generations):
        rows.append(
            "<tr>"
            f"<td>{cycle['generation']}</td>"
            f"<td>{cycle['explored_problems']}</td>"
            f"<td>{cycle['frontier_passed']}</td>"
            f"<td>{cycle['dropped_proposals']}</td>"
            f"<td>{cycle['sft_bridge_examples']}</td>"
            f"<td>{cycle['num_train_problems']}</td>"
            f"<td>{score(cycle['challenger_score'])}</td>"
            f"<td>{escape(cycle['gate_reason'])}</td>"
            "</tr>"
        )
    reasons = "".join(
        f"<li>{escape(reason)} <strong>{count}</strong></li>"
        for reason, count in sorted(buffer["failure_reasons"].items(), key=lambda item: -item[1])
    )
    status = state.get("current_generation", 0)
    rounds = buffer["explore_progress"].get("explore_rounds", 0)
    graph = _build_score_svg(state.get("baseline_score"), generations)
    poll = ""
    if live_poll:
        poll = f"""
<script>
  const displayed = [{status}, {rounds}, {len(generations)}].join();
  setInterval(async () => {{
    try {{
      const response = await fetch("/api/state", {{cache: "no-store"}});
      if (!response.ok) return;
      const data = await response.json();
      const latest = [
        data.state.current_generation ?? 0,
        data.buffer.explore_progress.explore_rounds ?? 0,
        data.generations.length
      ].join();
      if (latest !== displayed) location.reload();
    }} catch {{ /* Keep the last snapshot visible while the server is unavailable. */ }}
  }}, 2500);
</script>"""
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>evolft dashboard</title>
<style>
  :root {{ color-scheme: dark; font: 16px system-ui, sans-serif; background: #101623; color: #e2e8f0; }}
  main {{ max-width: 1000px; margin: auto; padding: 2rem 1rem; }}
  .meta {{ color: #aeb9cf; }}
  section {{ background: #161f30; border-radius: 12px; padding: 1rem 1.25rem; margin-top: 1rem; }}
  h1, h2 {{ margin: 0 0 .75rem; }}
  dl {{ display: flex; flex-wrap: wrap; gap: 1rem 2rem; }}
  dt {{ color: #aeb9cf; }}
  dd {{ margin: .25rem 0 0; font-weight: 600; }}
  .scroll {{ overflow-x: auto; }}
  table {{ border-collapse: collapse; width: 100%; text-align: left; }}
  th, td {{ padding: .6rem; border-bottom: 1px solid #2a364a; }}
</style>
</head>
<body>
<main>
<header>
  <h1>evolft</h1>
  <p class="meta">{escape(str(config.get("task", "No run")))} · {escape(str(config.get("trainer", "–")))} · Cycle {status}</p>
</header>
<section>
  <h2>Champion and training buffer</h2>
  <dl>
    <div><dt>Champion holdout</dt><dd>{score(state.get("champion_score"))}</dd></div>
    <div><dt>Latest audit score</dt><dd>{score(state.get("latest_audit_score"))}</dd></div>
    <div><dt>GRPO problems</dt><dd>{buffer["grpo_problems"]} / {config.get("min_grpo_problems", "–")}</dd></div>
    <div><dt>SFT examples</dt><dd>{buffer["sft_examples"]} / {config.get("min_sft_examples", "–") if config.get("enable_sft_bridge", True) else "disabled"}</dd></div>
  </dl>
  {graph}
</section>
<section>
<h2>Cycle history</h2>
<div class="scroll"><table>
<thead><tr><th>Cycle</th><th>Explored</th><th>Frontier passes</th><th>Dropped</th><th>SFT</th><th>RL</th><th>Challenger</th><th>Outcome</th></tr></thead>
<tbody>{"".join(rows) or '<tr><td colspan="8">Waiting for the first cycle.</td></tr>'}</tbody>
</table></div>
</section>
<section><h2>Recent verification failures</h2><ul>{reasons or "<li>No failures recorded.</li>"}</ul></section>
</main>
{poll}
</body>
</html>"""


def serve_dashboard(run_dir: Path, host: str = "127.0.0.1", port: int = 8765) -> None:
    """Serve live dashboard & JSON `/api/state` endpoint using Python stdlib."""
    resolved = Path(run_dir).resolve()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path.startswith("/api/state"):
                body = json.dumps(load_dashboard_payload(resolved), ensure_ascii=False).encode(
                    "utf-8"
                )
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            page = render_dashboard_html(resolved, live_poll=True).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"[evolft] Dashboard live at http://{host}:{port} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
