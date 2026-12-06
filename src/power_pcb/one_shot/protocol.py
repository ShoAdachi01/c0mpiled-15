"""Freeze the held-back PowerPCB one-shot evaluation before opening any results."""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable, Iterable
from hashlib import sha256
from pathlib import Path
from random import Random
from secrets import randbits

from power_pcb.benchmarks import SYSTEM_PROMPT, format_spec_prompt, get_audit_specs, get_holdout_specs, get_seed_specs
from power_pcb.geometry import EDGE_MARGIN_MM
from power_pcb.model_snapshot import GEMMA_REVISION
from power_pcb.schema import CAP_CATALOG, PowerSpec
from power_pcb.scoring import evaluate_design

SEED = 2026120507
FINAL_COUNT = 12
STRICT_PROTOCOL_VERSION = 2
BASE_MODEL = "unsloth/gemma-4-E4B-it-unsloth-bnb-4bit"
FRONTIER_MODEL = "deepseek/deepseek-v4.1-flash-1017"
_CAP_FOOTPRINTS = ", ".join(
    f"{name} ({tech.min_w_mm:g}, {tech.min_h_mm:g}, {tech.energy_density_mj_per_mm2:g})"
    for name, tech in CAP_CATALOG.items()
)
SYSTEM = (
    SYSTEM_PROMPT
    + f"""
Return one complete object with every electrical and board field shown above. Use JSON numbers, not numeric strings.
When snubber_enabled is true, placements must also include Rsnub and Csnub. Give all four placement fields
for every component. The grader does not infer positions, round rotations, or substitute an invalid side.

Board, coordinates, widths and heights are in mm. Satisfy the max width, max height, and width × height limit
independently. Coordinates are component centers measured from a board corner at (0, 0).
The grader computes rectangular footprints from the design values below. Use unrotated (w, h), rounded to
0.01 mm, and swap width and height for 90° or 270°. For rotated dimensions (w, h), valid centers have
{EDGE_MARGIN_MM:g} + w/2 <= x <= board_w_mm - {EDGE_MARGIN_MM:g} - w/2 and
{EDGE_MARGIN_MM:g} + h/2 <= y <= board_h_mm - {EDGE_MARGIN_MM:g} - h/2.
For any two components on the same side, no rectangle may overlap. The gap between rectangles is
hypot(max(0, abs(x1-x2)-(w1+w2)/2), max(0, abs(y1-y2)-(h1+h2)/2)) and must meet the minimum clearance.
Check the footprint extents and same-side gaps for all placed parts before emitting the single JSON object.

Footprint calculation (area in mm², E in mJ):
- L1 is square with area max(16, (12 + 48*E^0.62)*factor). E = 0.0005*inductor_uh*Iphase²,
  Iphase = max(I_load, 0.8*I_step_high)/(2 for interleaved_2phase_buck, otherwise 1), and factor is
  1.55 for interleaved_2phase_buck or 1 otherwise.
- Cin: V = max(16, 1.5*Vin), E = 0.0005*c_in_uf*V², A = max(6, E/(0.35*1.8));
  w = max(3.2, sqrt(1.5*A)), h = max(1.6, A/w).
- Cout: V = max(6.3, 2*Vout_target), E = 0.0005*c_out_uf*V². Choose (w_min, h_min, density) from
  {_CAP_FOOTPRINTS}. A = max(w_min*h_min, E/density); w = max(w_min, sqrt(1.4*A)), h = max(h_min, A/w).
- Q_hs and Q_ls: start with w = h = round(3.3*sqrt(clamp(10/mosfet_rds_mohm, 0.6, 2.2)), 2).
  Multiply w by 1.35 for interleaved_2phase_buck or 1.45 for two_stage_buck.
- Rsnub and Csnub: each 2.0 × 1.25 mm before rotation.
"""
)


def near_training_spec(a: PowerSpec, b: PowerSpec) -> bool:
    pairs = (
        (a.vin_v, b.vin_v, 1.0),
        (a.vout_target_v, b.vout_target_v, 0.35),
        (a.i_load_a, b.i_load_a, 0.75),
        (a.max_area_mm2, b.max_area_mm2, 35),
        (a.max_ripple_mv, b.max_ripple_mv, 4),
    )
    return sum(abs(x - y) > threshold for x, y, threshold in pairs) < 3


def final_specs() -> list[PowerSpec]:
    """Reproduce the previously published final set, now development data."""
    groups = ((7.5, 8.5, 10.5), (13.5, 15.5, 16.5), (20.5, 23.5, 26.5), (33.5, 37.5, 43.5))
    return _draw_final_specs(SEED, groups, get_seed_specs() + get_holdout_specs() + get_audit_specs(), "sealed")


def development_specs() -> list[PowerSpec]:
    return get_holdout_specs() + get_audit_specs() + final_specs()


def format_one_shot_prompt(spec: PowerSpec) -> str:
    return format_spec_prompt(spec).removesuffix("Return ONLY the JSON design object.") + (
        "Return a single complete design JSON object. Check every component extent against the board first."
    )


def _draw_final_specs(
    seed: int,
    vin_groups: tuple[tuple[float, ...], ...],
    known: list[PowerSpec],
    prefix: str,
    accept: Callable[[PowerSpec], bool] | None = None,
) -> list[PowerSpec]:
    rng = Random(seed)
    result = []
    for group in vin_groups:
        vin_values = list(group)
        rng.shuffle(vin_values)
        for vin in vin_values:
            trials = 0
            for _ in range(2000):
                vout = rng.choice((1.5, 2.1, 2.8, 3.6, 4.1, 4.8, 5.6))
                load = rng.choice((2.5, 3.8, 4.6, 5.7, 6.6, 7.2))
                seq = len(result) + 1
                width = rng.randint(25, 37)
                height = rng.randint(19, 27)
                case = PowerSpec(
                    spec_id=f"{prefix}_{seq:02d}",
                    name=f"Sealed supply design {seq:02d}",
                    vin_v=vin,
                    vout_target_v=vout,
                    i_load_a=load,
                    i_step_low_a=round(load * rng.choice((0.3, 0.45, 0.6)), 1),
                    i_step_high_a=round(load * rng.choice((1.12, 1.21, 1.33)), 1),
                    max_ripple_mv=rng.choice((31.0, 37.0, 43.0, 49.0, 57.0)),
                    max_transient_mv=rng.choice((145.0, 180.0, 215.0, 250.0)),
                    target_efficiency=rng.choice((0.86, 0.88, 0.89, 0.90)),
                    max_area_mm2=round(width * height * rng.choice((0.84, 0.89, 0.94))),
                    v_ds_max_v=round(max(16.0, 2.6 * vin), 1),
                    board_max_w_mm=width,
                    board_max_h_mm=height,
                    base_parasitic_nh=rng.choice((2.2, 3.1, 4.5, 5.6)),
                    difficulty="final",
                    description="Supply a regulated step-down rail under the specified load transient.",
                )
                if vout > vin * 0.62 or any(near_training_spec(case, other) for other in known + result):
                    continue
                if accept is not None:
                    trials += 1
                    if not accept(case):
                        if trials >= 12:
                            raise RuntimeError(f"No passing witness after {trials} candidate specs at Vin {vin:g} V")
                        continue
                result.append(case)
                break
            else:
                raise RuntimeError("Could not generate a sufficiently distinct sealed specification")
    if len(result) != FINAL_COUNT:
        raise RuntimeError("Incorrect sealed evaluation size")
    return result


def _sha(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def shard_specs(specs: list[PowerSpec], shard: int) -> list[PowerSpec]:
    """Assign one case from each of the four voltage strata to each final worker."""
    if len(specs) != FINAL_COUNT or not 0 <= shard < 3:
        raise ValueError("Expected 12 final specs and a shard of 0, 1 or 2")
    strata = [
        sorted((spec for spec in specs if lo <= spec.vin_v < hi), key=lambda spec: spec.vin_v)
        for lo, hi in ((0, 12), (12, 19), (19, 30), (30, float("inf")))
    ]
    if any(len(group) != 3 for group in strata):
        raise ValueError("Expected 3 final specs in each input-voltage stratum")
    return [group[shard] for group in strata]


def _json_bytes(obj: object) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode()


def freeze(
    out: Path,
    repo: Path,
    *,
    witness_dir: Path,
    prove: Callable[[PowerSpec], str | None],
    training_specs: Iterable[PowerSpec] = (),
    seed: int | None = None,
) -> None:
    """Publish only held-back specs and commitments after every case has a verified solution."""
    out, repo, witness_dir = out.resolve(), repo.resolve(), witness_dir.resolve()
    if witness_dir.is_relative_to(repo) or witness_dir.is_relative_to(out) or out.is_relative_to(witness_dir):
        raise ValueError("Keep feasibility witnesses outside the repository and the public run directory")
    if out.exists() or witness_dir.exists():
        raise FileExistsError("Use new public and private output directories for a new seal")

    simulator_version = subprocess.check_output(["ngspice", "--version"], text=True).splitlines()[1].strip()
    git_base = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    sources = (
        "pyproject.toml",
        "uv.lock",
        "scripts/modal_power_pcb_one_shot.py",
        "scripts/modal_power_pcb_search.py",
        "scripts/run_power_pcb_one_shot.py",
        *(path.relative_to(repo).as_posix() for path in sorted((repo / "src").rglob("*.py"))),
    )
    source_digests = {path: _sha(repo / path) for path in sources}
    seed = randbits(63) if seed is None else seed
    development = development_specs()
    training_specs = list(training_specs)
    witnesses = {}

    def verify_witness(spec: PowerSpec) -> bool:
        completion = prove(spec)
        if completion is None:
            return False
        result = evaluate_design(spec, completion, backend="ngspice", strict=True)
        if not result.passed or result.sim is None or result.sim.backend != "ngspice":
            return False
        witnesses[spec.spec_id] = {"answer": completion, "score": result.score}
        return True

    groups = ((7.0, 9.0, 11.0), (12.5, 14.5, 17.5), (19.5, 22.0, 28.0), (31.5, 36.5, 45.5))
    specs = _draw_final_specs(
        seed, groups, get_seed_specs() + development + training_specs, "sealed_v2", verify_witness
    )
    witness_data = _json_bytes(witnesses)
    cases = _json_bytes([spec.to_dict() for spec in specs])
    dev_cases = _json_bytes([spec.to_dict() for spec in development])
    prompt = SYSTEM.encode()
    verifier = [f"src/power_pcb/{name}.py" for name in ("schema", "geometry", "scoring", "simulator", "benchmarks")]
    changed = [path for path, digest in source_digests.items() if _sha(repo / path) != digest]
    if changed:
        raise RuntimeError("Evaluation source changed while verifying final specifications: " + ", ".join(changed))
    manifest = {
        "protocol_version": STRICT_PROTOCOL_VERSION,
        "seed": seed,
        "case_count": len(specs),
        "rule": "3 cases in each of 4 input-voltage strata; require an independently rescored passing witness; reject near training and prior evaluation specifications",
        "sealed_specs_sha256": sha256(cases).hexdigest(),
        "system_prompt_sha256": sha256(prompt).hexdigest(),
        "development_specs_sha256": sha256(dev_cases).hexdigest(),
        "excluded_training_specs_sha256": sha256(_json_bytes([spec.to_dict() for spec in training_specs])).hexdigest(),
        "final_shards": [[spec.spec_id for spec in shard_specs(specs, shard)] for shard in range(3)],
        "feasibility": {"verified": len(witnesses), "witness_sha256": sha256(witness_data).hexdigest()},
        "protocol_sha256": source_digests["src/power_pcb/one_shot/protocol.py"],
        "git_base": git_base,
        "verifier_sha256": {path: source_digests[path] for path in verifier},
        "source_sha256": source_digests,
        "ngspice": simulator_version,
        "pass_rule": "Strict design schema followed by unchanged PowerPCB DRC and ngspice electrical thresholds.",
        "one_shot_rule": "Exactly one generation per model/spec. No examples, retries, edits, or simulator feedback.",
        "base_and_sft": {
            "model": BASE_MODEL,
            "revision": GEMMA_REVISION,
            "temperature": 0,
            "max_new_tokens": 2048,
            "max_seq_length": 4096,
            "batch_size": 1,
            "inference_gpu": "H100",
            "training_gpu": "A100",
            "attention": "sdpa",
            "fast_generation": False,
            "compile": False,
            "lora_rank": 32,
            "seed": 42,
        },
        "frontier": {
            "model": FRONTIER_MODEL,
            "provider": "primeintellect",
            "temperature": 0,
            "max_tokens": 6144,
            "reasoning_effort": "low",
        },
        "development_sets": ["original Holdout 6", "original OOD 4", "previous final 12"],
        "selection_rule": {
            "eligibility": "all development cases scored and adapter reload digest matches",
            "rank": [
                "max all_specs_passed",
                "max ngspice_converged",
                "max drc_passed",
                "max valid_design_json",
                "min violation_count",
                "min out_of_bounds_mm",
                "min overlap_area_mm2",
                "min clearance_shortfall_mm",
                "max mean_score",
                "min optimizer_updates",
            ],
        },
    }
    witness_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    descriptor = os.open(witness_dir / "feasibility-witnesses.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with open(descriptor, "wb") as stream:
        stream.write(witness_data)
    out.mkdir(parents=True, exist_ok=False)
    (out / "sealed-final-specs.json").write_bytes(cases)
    (out / "development-specs.json").write_bytes(dev_cases)
    (out / "system-prompt.txt").write_bytes(prompt)
    (out / "manifest.json").write_bytes(_json_bytes(manifest))
