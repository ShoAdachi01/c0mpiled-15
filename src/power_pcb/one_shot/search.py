"""Search distinct training specifications with the existing PowerPCB verifier."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from random import Random
from secrets import randbits

from evolft.types import Problem
from power_pcb.benchmarks import format_spec_prompt, get_audit_specs, get_holdout_specs, get_seed_specs
from power_pcb.demo_evidence import measure_answer
from power_pcb.experiment_trace import write_json
from power_pcb.geometry import EDGE_MARGIN_MM, _ipc2221_min_width_mm, analyze_pcb_geometry, compute_component_footprint
from power_pcb.one_shot import REPO_ROOT
from power_pcb.one_shot.protocol import development_specs, final_specs, freeze, near_training_spec
from power_pcb.schema import PcbDesign, Placement, PowerSpec, _extract_json_blob, parse_design_json
from power_pcb.scoring import EvaluationOutput, evaluate_design

CORE = ("Cin", "Q_hs", "Q_ls", "L1", "Cout")
ANCHOR = {"Q_hs": "Cin", "Q_ls": "Q_hs", "L1": "Q_ls", "Cout": "L1", "Rsnub": "Q_ls", "Csnub": "Rsnub"}
CIRCUIT_FIELDS = (
    "topology",
    "f_sw_khz",
    "inductor_uh",
    "c_in_uf",
    "c_out_uf",
    "c_out_type",
    "trace_width_mm",
    "snubber_enabled",
    "snubber_r_ohm",
    "snubber_c_nf",
    "duty_trim",
    "mosfet_rds_mohm",
)
VALUES = {
    "topology": ("sync_buck", "sync_buck", "interleaved_2phase_buck", "two_stage_buck"),
    "f_sw_khz": (250, 350, 400, 500, 600, 800, 950, 1200),
    "inductor_uh": (0.68, 1.0, 1.5, 2.2, 3.3, 4.7, 6.8, 10),
    "c_in_uf": (4.7, 10, 15, 22, 33),
    "c_out_uf": (220, 330, 470, 680, 820, 1000, 1200, 1500),
    "c_out_type": ("mlcc", "polymer", "polymer"),
    "snubber_enabled": (False, True),
    "snubber_r_ohm": (2.2, 3.3, 4.7, 6.8, 8.2, 10, 12),
    "snubber_c_nf": (0.68, 1.0, 1.5, 2.2, 3.3, 4.7),
    "duty_trim": (-0.018, -0.009, 0, 0.006, 0.012, 0.02, 0.032),
    "mosfet_rds_mohm": (4, 6, 8, 10, 13),
}


def _llm_proposals(path: Path) -> list[dict]:
    if not path.exists():
        return []
    text = _extract_json_blob(path.read_text())
    raw = json.loads(text) if text is not None else {}
    candidates = raw.get("candidates", []) if isinstance(raw, dict) else []
    return [{k: item[k] for k in CIRCUIT_FIELDS if k in item} for item in candidates if isinstance(item, dict)]


def _initial(spec: PowerSpec) -> dict:
    return {
        "topology": "sync_buck",
        "f_sw_khz": 400,
        "inductor_uh": 2.2,
        "c_in_uf": 10,
        "c_out_uf": 680,
        "c_out_type": "polymer",
        "trace_width_mm": max(2.4, _ipc2221_min_width_mm(spec.i_load_a, spec.copper_oz)),
        "snubber_enabled": True,
        "snubber_r_ohm": 6.8,
        "snubber_c_nf": 2.2,
        "duty_trim": 0,
        "mosfet_rds_mohm": 6,
    }


def _board(spec: PowerSpec, rng: Random) -> tuple[float, float]:
    width = min(spec.board_max_w_mm, rng.choice((26, 28, 29, 30, spec.board_max_w_mm)))
    height = math.floor(min(spec.board_max_h_mm, spec.max_area_mm2 / width) * 100) / 100
    return width, height


def _layout(spec: PowerSpec, design: PcbDesign, rng: Random) -> PcbDesign | None:
    placed: dict[str, tuple[float, float, float, float, str]] = {}
    positions = {}
    order = (*CORE, "Rsnub", "Csnub") if design.snubber_enabled else CORE
    slack = spec.min_clearance_mm + 0.12
    width, height = design.board_w_mm, design.board_h_mm
    for name in order:
        w, h, _ = compute_component_footprint(name, spec, design)
        anchor = placed.get(ANCHOR.get(name, ""))
        side_order = ("top",) if name in ("Cin", "Q_hs", "Q_ls") else ("top", "bottom")
        choices = []
        for rotation in (0, 90) if w != h else (0,):
            hw, hh = (w / 2, h / 2) if rotation == 0 else (h / 2, w / 2)
            left, right = EDGE_MARGIN_MM + hw + 0.03, width - EDGE_MARGIN_MM - hw - 0.03
            low, high = EDGE_MARGIN_MM + hh + 0.03, height - EDGE_MARGIN_MM - hh - 0.03
            if left > right or low > high:
                continue
            if anchor is None:
                ax, ay = width * 0.24, height * 0.47
                candidates = [(ax, ay), (left, ay), (ax, low)]
            else:
                ax, ay, aw, ah, _ = anchor
                dx, dy = hw + aw + slack, hh + ah + slack
                candidates = [
                    (ax + sx * dx, ay + sy * dy) for sx, sy in ((1, 0), (0, -1), (0, 1), (-1, 0), (1, 1), (1, -1))
                ]
            candidates.extend((rng.uniform(left, right), rng.uniform(low, high)) for _ in range(18))
            for side in side_order:
                for x, y in candidates:
                    x = round(max(left, min(right, x)), 2)
                    y = round(max(low, min(high, y)), 2)
                    if any(
                        s == side
                        and math.hypot(max(0.0, abs(x - px) - hw - pw), max(0.0, abs(y - py) - hh - ph)) < slack
                        for px, py, pw, ph, s in placed.values()
                    ):
                        continue
                    junction = abs(x - ax) + abs(y - ay)
                    penalty = junction + (4 if side == "bottom" else 0) + rng.uniform(0, 0.5)
                    choices.append((penalty, x, y, hw, hh, side, rotation))
        if not choices:
            return None
        _, x, y, hw, hh, side, rotation = min(choices)
        placed[name] = (x, y, hw, hh, side)
        positions[name] = Placement(x_mm=x, y_mm=y, rot_deg=rotation, side=side)
    return replace(design, placements=positions)


def _penalty(spec: PowerSpec, result: EvaluationOutput) -> float:
    s = result.sim
    if s is None or not s.converged:
        return 100 + (len(result.geometry.violations) if result.geometry else 0)
    values = (
        s.vout_error_pct / 2.5,
        s.ripple_mv_pp / spec.max_ripple_mv,
        max(s.transient_drop_mv, s.transient_overshoot_mv) / spec.max_transient_mv,
        s.v_sw_peak_v / spec.v_ds_max_v,
        spec.target_efficiency / max(s.efficiency, 0.01),
        s.energy_balance_err_pct / 3.0,
    )
    return sum(max(0.0, v - 1.0) for v in values)


def _guided(spec: PowerSpec, circuit: dict, result: EvaluationOutput) -> dict:
    s = result.sim
    if s is None or not s.converged:
        return {}
    changes = {}
    if s.vout_error_pct > 2.5:
        vin = math.sqrt(spec.vin_v * spec.vout_target_v) if circuit["topology"] == "two_stage_buck" else spec.vin_v
        trim = circuit["duty_trim"] + (spec.vout_target_v - s.vout_avg_v) / vin
        changes["duty_trim"] = round(max(-0.12, min(0.12, trim)), 5)
    if s.transient_drop_mv > spec.max_transient_mv or s.ripple_mv_pp > spec.max_ripple_mv:
        changes["c_out_uf"] = min(2400, round(circuit["c_out_uf"] * 1.28))
    if s.v_sw_peak_v > spec.v_ds_max_v:
        changes["snubber_enabled"] = True
        if circuit["snubber_enabled"]:
            changes["snubber_c_nf"] = min(8.2, circuit["snubber_c_nf"] * 1.2)
    if s.efficiency < spec.target_efficiency:
        changes["f_sw_khz"] = max(250, round(circuit["f_sw_khz"] * 0.8))
    return changes


def _search(
    spec: PowerSpec, proposals: list[dict], seed: int, attempts: int, seconds: float
) -> tuple[dict, PcbDesign | None]:
    rng = Random(f"{seed}:{spec.spec_id}")
    started = time.monotonic()
    base = _initial(spec)
    queue = [({**base, **proposal}, "DeepSeek") for proposal in proposals] + [(base, "engineering_seed")]
    best: tuple[float, PcbDesign, EvaluationOutput, str] | None = None
    tried = drc_pass = spice_converged = 0
    for _trial in range(1, attempts + 1):
        if time.monotonic() - started >= seconds:
            break
        tried += 1
        if queue:
            circuit, origin = queue.pop(0)
        elif best and rng.random() < 0.68:
            circuit = {name: getattr(best[1], name) for name in CIRCUIT_FIELDS}
            for name in rng.sample(list(VALUES), rng.randint(1, 3)):
                circuit[name] = rng.choice(VALUES[name])
            origin = "mutation"
        else:
            circuit = {**base, **{k: rng.choice(v) for k, v in VALUES.items()}}
            origin = "sample"
        width, height = _board(spec, rng)
        if width * height > spec.max_area_mm2 + 1e-6:
            continue
        dummy = {name: {"x_mm": 1, "y_mm": 1} for name in CORE}
        payload = {**circuit, "board_w_mm": width, "board_h_mm": height, "placements": dummy}
        design, _ = parse_design_json(json.dumps(payload))
        if design is None:
            continue
        design = _layout(spec, design, rng)
        if design is None or not analyze_pcb_geometry(spec, design).drc_passed:
            continue
        drc_pass += 1
        remaining = seconds - (time.monotonic() - started)
        if remaining <= 0:
            break
        result = evaluate_design(spec, design, backend="ngspice", timeout_s=min(8.0, remaining))
        spice_converged += int(bool(result.sim and result.sim.converged))
        penalty = _penalty(spec, result)
        if best is None or (penalty, -result.score) < (best[0], -best[2].score):
            best = (penalty, design, result, origin)
            followup = _guided(spec, circuit, result)
            if followup:
                queue.append(({**circuit, **followup}, "simulation_feedback"))
        if result.passed:
            best = (penalty, design, result, origin)
            break

    report = {
        "spec_id": spec.spec_id,
        "attempted": tried,
        "drc_passed_candidates": drc_pass,
        "ngspice_converged_candidates": spice_converged,
        "llm_proposals_received": len(proposals),
        "seconds": round(time.monotonic() - started, 3),
        "passed": bool(best and best[2].passed),
        "seed": seed,
        "attempt_cap": attempts,
        "time_cap_seconds": seconds,
    }
    if best is None:
        report.update(reason="no_drc_pass", stages={"drc_passed": False})
        return report, None
    report.update(selected_from=best[3], reason=best[2].reason)
    return report, best[1]


def solve(spec: PowerSpec, out: Path, llm: Path | None, seed: int, attempts: int, seconds: float) -> dict:
    proposals = _llm_proposals(llm / (spec.spec_id + ".txt")) if llm else []
    report, design = _search(spec, proposals, seed, attempts, seconds)
    folder = out / spec.spec_id
    folder.mkdir(parents=True, exist_ok=True)
    if design is not None:
        problem = Problem(id=spec.spec_id, prompt=format_spec_prompt(spec), metadata={"power_spec": spec.to_dict()})
        completion = json.dumps(design.to_dict(), indent=2)
        row = measure_answer(problem, completion, folder)
        if row["passed"] != report["passed"]:
            raise RuntimeError(f"Export mismatch for {spec.spec_id}")
        report.update(reason=row["reason"], stages=row["stages"], score=row["score"])
    else:
        write_json(folder / "spec.json", spec.to_dict())
    write_json(folder / "search.json", report)
    return report


def extra_training_specs(
    count: int = 24, *, compact: bool = False, exclude: list[PowerSpec] | None = None
) -> list[PowerSpec]:
    rng = Random(2026120524 if compact else 2026120517)
    known = get_seed_specs() + get_holdout_specs() + get_audit_specs() + final_specs() + (exclude or [])
    result = []
    for index in range(count):
        for _ in range(2000):
            vin = rng.choice((5.5, 7.0, 9.5, 11.0, 12.0, 14.0, 18.0, 19.0, 24.0, 27.0, 31.0, 36.0, 39.0, 48.0))
            vout = rng.choice((1.2, 1.65, 2.3, 2.55, 3.3, 4.4, 5.0, 6.2, 7.4))
            load = rng.choice((2.0, 2.7, 3.3, 4.0, 5.3, 6.1, 7.0, 7.9))
            width = rng.randint(24, 32) if compact else rng.randint(25, 40)
            height = rng.randint(18, 24) if compact else rng.randint(20, 29)
            spec = PowerSpec(
                spec_id=f"{'placement_train' if compact else 'teacher_train'}_{index + 1:02d}",
                name=f"Training rail {index + 1:02d}",
                vin_v=vin,
                vout_target_v=vout,
                i_load_a=load,
                i_step_low_a=round(load * rng.choice((0.32, 0.48, 0.62)), 1),
                i_step_high_a=round(load * rng.choice((1.16, 1.28, 1.42)), 1),
                max_ripple_mv=rng.choice((29.0, 35.0, 41.0, 47.0, 53.0)),
                max_transient_mv=rng.choice((130.0, 165.0, 200.0, 235.0, 270.0)),
                target_efficiency=rng.choice((0.87, 0.88, 0.89, 0.9)),
                max_area_mm2=round(width * height * rng.choice((0.83, 0.89, 0.93))),
                v_ds_max_v=round(max(14.0, vin * rng.choice((1.9, 2.2, 2.45))), 1),
                board_max_w_mm=width,
                board_max_h_mm=height,
                base_parasitic_nh=rng.choice((1.8, 2.5, 3.7, 4.6, 5.8)),
                difficulty="training",
                description="Design a regulated supply under this load step and board limit.",
            )
            if compact:
                spec = replace(spec, min_clearance_mm=rng.choice((0.4, 0.6, 0.8, 1.0)))
                if not 440 <= spec.max_area_mm2 <= 660:
                    continue
            if vout <= vin * 0.62 and not any(near_training_spec(spec, other) for other in known + result):
                result.append(spec)
                break
        else:
            raise RuntimeError("Could not generate a sufficiently distinct training specification")
    return result


def _read_training_specs(roots: list[Path]) -> list[PowerSpec]:
    paths = sorted(
        {path for root in roots for path in root.rglob("spec.json") if path.with_name("search.json").is_file()}
    )
    return [PowerSpec.from_dict(json.loads(path.read_text())) for path in paths]


def _positive_limits(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.attempts < 1 or not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("attempts and seconds must be positive")


def _seal(args_list: list[str]) -> None:
    parser = argparse.ArgumentParser(description="Verify and seal a new final test set")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--witness-dir", required=True, type=Path)
    parser.add_argument("--training-root", type=Path, action="append", default=[])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--attempts", default=650, type=int)
    parser.add_argument("--seconds", default=35, type=float)
    args = parser.parse_args(args_list)
    _positive_limits(parser, args)
    if any(not root.is_dir() for root in args.training_root):
        parser.error("every training root must be a directory")
    search_seed = randbits(63)

    def prove(spec: PowerSpec) -> str | None:
        report, design = _search(spec, [], search_seed, args.attempts, args.seconds)
        return json.dumps(design.to_dict()) if design is not None and report["passed"] else None

    repo = REPO_ROOT
    freeze(
        args.out,
        repo,
        witness_dir=args.witness_dir,
        prove=prove,
        seed=args.seed,
        training_specs=_read_training_specs(args.training_root),
    )
    print(f"Verified a passing witness for every final specification. Public seal: {args.out}")


def main() -> None:
    if sys.argv[1:2] == ["seal"]:
        _seal(sys.argv[2:])
        return
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--llm", type=Path)
    parser.add_argument("--seed", default=2026120511, type=int)
    parser.add_argument("--attempts", default=1400, type=int)
    parser.add_argument("--seconds", default=105, type=float)
    parser.add_argument("--workers", default=3, type=int)
    parser.add_argument("--phase", choices=("initial", "expanded", "placement"), default="initial")
    parser.add_argument("--protocol", type=Path, help="run directory containing the frozen final specs to exclude")
    args = parser.parse_args()
    _positive_limits(parser, args)
    if args.workers < 1:
        parser.error("workers must be positive")
    if args.phase == "placement" and args.protocol is None:
        parser.error("placement training requires --protocol so final specifications are excluded")
    excluded = []
    if args.protocol is not None:
        manifest = json.loads((args.protocol / "manifest.json").read_text())
        sealed = (args.protocol / "sealed-final-specs.json").read_bytes()
        if sha256(sealed).hexdigest() != manifest["sealed_specs_sha256"]:
            raise ValueError("Frozen final specifications changed before training search")
        excluded = [PowerSpec.from_dict(row) for row in json.loads(sealed)]
    all_specs = get_seed_specs()
    if args.phase == "initial":
        specs = all_specs[:3]
    elif args.phase == "expanded":
        specs = all_specs[3:] + extra_training_specs(exclude=excluded)
    else:
        specs = extra_training_specs(compact=True, exclude=excluded + development_specs())
    for spec in specs:
        if any(near_training_spec(spec, target) for target in excluded):
            raise ValueError(f"Training specification {spec.spec_id} is too close to the final set")
    args.out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(solve, spec, args.out, args.llm, args.seed, args.attempts, args.seconds) for spec in specs]
        for job in as_completed(jobs):
            print(json.dumps(job.result()), flush=True)


if __name__ == "__main__":
    main()
