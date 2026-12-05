"""Render a local report and figures from the scored PowerPCB one-shot artifacts."""

from __future__ import annotations

import argparse
import csv
import json
from html import escape
from pathlib import Path
from statistics import fmean

LABELS = {"gemma-base": "元の Gemma 4 E4B", "gemma-sft": "SFT 後の Gemma 4 E4B", "fixed-frontier": "固定 Frontier"}
STAGES = ("json_valid", "valid_design_json", "drc_passed", "ngspice_converged", "all_specs_passed")


def read(path: Path) -> dict:
    return json.loads(path.read_text()) if path.is_file() else {}


def stages(row: dict) -> str:
    return " → ".join(str(row.get("stages", {}).get(name, "–")) for name in STAGES)


def metric(row: dict, key: str) -> str:
    obj = row.get("electrical", {}).get(key)
    if obj is None:
        return "未計測"
    return f"{obj['value']:.2f} / {obj['limit']:g}"


def draw(root: Path, representative: str, case: dict, scopes: dict) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(LABELS)
    colors = {"gemma-base": "#9d4824", "gemma-sft": "#126d7a", "fixed-frontier": "#6349a1"}
    fig, ax = plt.subplots(figsize=(8.2, 3.2), layout="constrained")
    x = range(len(STAGES))
    for offset, name in zip((-0.25, 0, 0.25), names, strict=True):
        summary = scopes[name]
        ax.bar(
            [position + offset for position in x],
            [summary["stages"][key] for key in STAGES],
            width=0.23,
            color=colors[name],
            label=f"{name} (n={summary['scored']})",
        )
    ax.set(
        xticks=list(x),
        xticklabels=("JSON", "Input bounds", "DRC", "ngspice", "All specs"),
        ylim=(-0.5, case["expected_each"] + 0.5),
        ylabel="Questions",
        xlabel="Verification stage",
    )
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=3)
    stage_file = root / "one-shot-stages.svg"
    fig.savefig(stage_file)
    plt.close(fig)

    spec_path = root / "final" / "gemma-base" / representative / "spec.json"
    spec = read(spec_path)
    fig, axes = plt.subplots(2, 1, figsize=(8.2, 5.2), sharex=True, layout="constrained")
    end_us = 0.0
    traces = 0
    for name in names:
        folder = root / "final" / name / representative
        wave = folder / "waveform.csv"
        windows = read(folder / "windows.json")
        if not (wave.is_file() and windows):
            continue
        with wave.open(newline="") as stream:
            samples = [(float(row["time_s"]), float(row["vout_v"])) for row in csv.DictReader(stream)]
        t = [(s - windows["step_s"]) * 1e6 for s, v in samples]
        voltage = [v for s, v in samples]
        pre = fmean(v for s, v in samples if windows["steady_start_s"] <= s < windows["step_s"])
        axes[0].plot(t, voltage, color=colors[name], label=name, linewidth=1.0)
        axes[1].plot(t, [1000 * (v - pre) for v in voltage], color=colors[name], linewidth=1.0)
        end_us = max(end_us, t[-1])
        traces += 1
    if traces:
        limit = spec["max_transient_mv"]
        axes[1].fill_between([0, end_us], [-limit, -limit], [limit, limit], color="#36a08b", alpha=0.20)
        for level in (-limit, limit):
            axes[1].hlines(level, 0, end_us, color="#16776c", linewidth=0.9, linestyle=":")
        axes[0].set_ylabel("Output voltage (V)")
        axes[0].legend(frameon=False)
        axes[1].set(xlabel="Time from load step (µs)", ylabel="Change from pre-step mean (mV)")
        for sub in axes:
            sub.axvline(0, color="#55616e", linestyle="--", linewidth=0.8)
            sub.spines[["top", "right"]].set_visible(False)
            sub.grid(axis="y", alpha=0.25)
        fig.savefig(root / "representative-waveforms.svg")
    plt.close(fig)
    if not traces:
        return "<p>この問題について検算できるモデル波形はありません。</p>"
    return "<p>下段の緑の帯は、各方式のステップ前平均を基準とした過渡許容幅です。</p>"


def inline(path: Path) -> str:
    if not path.is_file():
        return ""
    raw = path.read_text()
    return raw[raw.index("<svg") :]


def training_reference(root: Path) -> str:
    import matplotlib.pyplot as plt

    verified = read(root / "training-selection.json").get("checks", [])
    paths = [root / "train-initial" / "seed_l1_12v_5v_3a"] + [
        root / entry["origin"] for entry in verified if entry["verified"]
    ]
    path = next(
        (entry for entry in paths if (entry / "waveform.csv").is_file() and (entry / "windows.json").is_file()), None
    )
    if path is None:
        return ""
    spec = read(path / "spec.json")
    metrics = read(path / "metrics.json")
    windows = read(path / "windows.json")
    with (path / "waveform.csv").open(newline="") as stream:
        samples = [(float(row["time_s"]), float(row["vout_v"])) for row in csv.DictReader(stream)]
    step = windows["step_s"]
    times = [(t - step) * 1e6 for t, _ in samples]
    pre = fmean(v for t, v in samples if windows["steady_start_s"] <= t < step)
    limit = spec["max_transient_mv"]
    fig, ax = plt.subplots(figsize=(8.2, 3.0), layout="constrained")
    ax.plot(times, [(v - pre) * 1000 for _, v in samples], color="#126d7a", linewidth=1.0)
    ax.axvspan((windows["steady_start_s"] - step) * 1e6, 0, color="#587aa6", alpha=0.10)
    ax.fill_between([0, (windows["transient_end_s"] - step) * 1e6], -limit, limit, color="#36a08b", alpha=0.20)
    ax.axvline(0, color="#55616e", linestyle="--", linewidth=0.8)
    ax.set(xlabel="Time from load step (µs)", ylabel="Change from pre-step mean (mV)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    filename = root / "verified-training-waveform.svg"
    fig.savefig(filename)
    plt.close(fig)
    board = metrics["board"]
    return f"""
<details><summary>探索で合格した訓練仕様の波形と測定区間</summary>
<p>入力 {spec["vin_v"]:g} V、出力目標 {spec["vout_target_v"]:g} V、負荷 {spec["i_step_low_a"]:g} A →
{spec["i_step_high_a"]:g} A。最大降下 {metric(metrics, "droop_mv")} mV、
リップル {metric(metrics, "ripple_mvpp")} mVpp、面積 {board["area_mm2"]:.2f} / {board["cap_mm2"]:g} mm²。</p>
{inline(filename)}
<p>青の帯は定常リップルの測定区間、緑の帯は負荷ステップ後の過渡許容幅です。</p>
{inline(path / "board.svg")}
</details>"""


def design_failure(row: dict) -> str:
    notes = [item["message"] for item in row.get("drc_violations", [])]
    for name, item in row.get("input_board_dimensions", {}).items():
        value = item["actual_mm"]
        if value is not None and not item["min_mm"] <= value <= item["max_mm"]:
            notes.append(f"{name} {value:g} mm（許容 {item['min_mm']:g}–{item['max_mm']:g} mm）")
    for name, item in row.get("electrical", {}).items():
        delta = item["value_minus_limit"]
        if delta > 0 and name != "estimated_efficiency_pct":
            notes.append(f"{name} 上限超過 {delta:.2f}")
        if delta < 0 and name == "estimated_efficiency_pct":
            notes.append(f"損失モデルによる推定効率 下限未達 {-delta:.2f} pt")
    if notes:
        return escape(" / ".join(notes))
    return escape(row.get("reason") or {"pending": "未評価", "no_answer": "未回答"}.get(row["status"], row["status"]))


def render(root: Path) -> None:
    case = read(root / "final-summary.json")
    if not case:
        raise RuntimeError("No unlocked final summary is available")
    scopes = {label: read(root / "final" / label / "summary.json") for label in LABELS}
    spec_ids = [row["problem_id"] for row in scopes["gemma-base"]["problems"]]
    paired = case["paired_gemma"]
    sft_only = set(paired["only_sft_passed"])
    representative = max(
        spec_ids,
        key=lambda key: (
            key in sft_only,
            sum(bool(read(root / "final" / mode / key / "metrics.json").get("electrical")) for mode in scopes),
            sum(read(root / "final" / mode / key / "metrics.json").get("status") == "scored" for mode in scopes),
            sum((root / "final" / mode / key / "board.svg").is_file() for mode in scopes),
        ),
    )
    (root / "representative-waveforms.svg").unlink(missing_ok=True)
    wave_note = draw(root, representative, case, scopes)
    spec = read(root / "final" / "gemma-base" / representative / "spec.json")

    def table(headers, rows):
        th = "".join(f"<th>{x}</th>" for x in headers)
        body = "".join("<tr>" + "".join(f"<td>{item}</td>" for item in data) + "</tr>" for data in rows)
        return f'<div class="table"><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'

    counts = table(
        ("方式", "全仕様合格 / 評価", "未着手", "着手・回答なし", "各段階の通過数"),
        [
            (
                LABELS[label],
                f"{data['stages']['all_specs_passed']} / {data['scored']}",
                data.get("unstarted", data["total"] - data["attempted"]),
                data.get("attempted_without_answer", data["attempted"] - data["scored"]),
                stages(data),
            )
            for label, data in scopes.items()
        ],
    )
    physical = []
    for label in scopes:
        row = read(root / "final" / label / representative / "metrics.json")
        board = row.get("board")
        area = f"{board['area_mm2']:.2f} / {board['cap_mm2']:g}" if board else "未計測"
        physical.append((LABELS[label], metric(row, "droop_mv"), metric(row, "ripple_mvpp"), area, design_failure(row)))
    measures = table(
        ("方式", "最大降下 / 上限 (mV)", "リップル / 上限 (mVpp)", "面積 / 上限 (mm²)", "残った違反"), physical
    )
    details = []
    for label, data in scopes.items():
        rows = [
            (
                escape(row["problem_id"]),
                " → ".join("✓" if row.get("stages", {}).get(k) else "–" for k in STAGES),
                design_failure(row),
            )
            for row in data["problems"]
        ]
        details.append(
            f"<details><summary>{LABELS[label]} の各問</summary>{table(('問題', '段階', '違反'), rows)}</details>"
        )

    dev = []
    dev_total = max(
        (
            read(root / "development" / name / "summary.json").get("total", 0)
            for name in ("gemma-base", "epoch-1", "epoch-2", "partial")
        ),
        default=0,
    )
    for name in ("gemma-base", "epoch-1", "epoch-2", "partial"):
        row = read(root / "development" / name / "summary.json")
        if row and row.get("mean_score") is not None:
            dev.append((escape(name), f"{row['mean_score']:.4f}", stages(row)))
    dev_tables = table(("段階", "平均点", "各段階の通過数"), dev)
    compared = (
        f"SFT 後だけ合格 {len(paired['only_sft_passed'])}問。元モデルだけ合格 "
        f"{len(paired['only_base_passed'])}問。両方を採点できた問題は {paired['evaluated_both']}問。"
    )
    matched = paired["evaluated_both"]
    if matched:
        base = paired["base_stages"]["valid_design_json"]
        sft = paired["sft_stages"]["valid_design_json"]
        compared += f" 同じ {matched} 問で、許容範囲内の設計は {base}/{matched} → {sft}/{matched}。"
    missing = scopes["gemma-base"]["total"] - scopes["gemma-base"]["scored"]
    base_note = ""
    if missing and read(root / "base-unattempted.json").get("inflight_first_batch_excluded"):
        base_note = (
            f"<p>元の Gemma の未評価{missing}問は、初回の生成ジョブが時間切れとなり回答を保存できなかった問題です。</p>"
        )
    boards = []
    for label in scopes:
        svg = inline(root / "final" / label / representative / "board.svg")
        if svg:
            boards.append(f"<figure><figcaption>{LABELS[label]}</figcaption>{svg}</figure>")
    html = f"""<!doctype html><html lang="ja"><meta charset="utf-8"><title>PowerPCB 一発評価</title>
<style>
body {{color:var(--foreground);font:14px/1.55 var(--font-sans,system-ui);margin:0}}
h2 {{font-size:18px;margin:18px 0 6px}} p {{margin:6px 0 12px}}
svg {{display:block;width:100%;height:auto}}
.table {{overflow-x:auto}}
table {{border-collapse:collapse;width:100%}}
th, td {{text-align:left;padding:7px;border-bottom:1px solid var(--border,#bbb);vertical-align:top}}
details {{margin:6px 0}} summary {{cursor:pointer}}
.boards {{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:8px}}
figure {{margin:0}} figcaption {{font-weight:600}}
</style>
<main>
<h2>初見仕様での一発評価</h2>
<p>{compared}</p>
{counts}
<p>段階は JSON 有効 → 設計値が許容範囲内 → DRC → ngspice 収束 → 全仕様合格。</p>
{base_note}
{inline(root / "one-shot-stages.svg")}
{"".join(details)}
<h2>代表問題 {escape(representative)}</h2>
<p>入力 {spec["vin_v"]:g} V、出力目標 {spec["vout_target_v"]:g} V、負荷 {spec["i_step_low_a"]:g} A → {spec["i_step_high_a"]:g} A、面積上限 {spec["max_area_mm2"]:g} mm²。</p>
<p>最大電圧降下の上限 {spec["max_transient_mv"]:g} mV、定常リップルの上限 {spec["max_ripple_mv"]:g} mVpp。</p>
{measures}
<div class="boards">{"".join(boards)}</div>
{inline(root / "representative-waveforms.svg")}
{wave_note}
{training_reference(root)}
<h2>開発評価{f" {dev_total}問" if dev_total else ""}</h2>
{dev_tables}
</main></html>"""
    (root / "report.html").write_text(html, encoding="utf-8")
    (root / "representative.json").write_text(json.dumps({"id": representative, "spec": spec}, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    render(parser.parse_args().root)


if __name__ == "__main__":
    main()
