"""Stage-2/3 Tiered Reward Function, Hard Constraint Gate, and Physics Bottleneck Diagnosis."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

from power_pcb.geometry import GeometryResult, analyze_pcb_geometry
from power_pcb.schema import PcbDesign, PowerSpec, parse_design_json
from power_pcb.simulator import SimBackend, SimMetrics, simulate_power_circuit


@dataclass
class EvaluationOutput:
    """Complete evaluation outcome for one PowerSpec + candidate design."""

    passed: bool
    score: float
    reason: str
    stage_reached: str  # parse | geometry_drc | spice_sim
    subscores: dict[str, float] = field(default_factory=dict)
    bottleneck: str = ""
    design: PcbDesign | None = None
    geometry: GeometryResult | None = None
    sim: SimMetrics | None = None

    def to_details_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "stage_reached": self.stage_reached,
            "bottleneck": self.bottleneck,
            "subscores": {k: round(v, 4) for k, v in self.subscores.items()},
        }
        if self.geometry is not None:
            out["geometry"] = {
                "drc_passed": self.geometry.drc_passed,
                "num_violations": len(self.geometry.violations),
                "drc_severity": self.geometry.drc_severity(),
                "board_area_mm2": self.geometry.board_area_mm2,
                "power_density_w_per_cm2": self.geometry.power_density_w_per_cm2,
                "hot_loop_area_mm2": self.geometry.hot_loop_area_mm2,
                "l_par_sw_nh": self.geometry.l_par_sw_nh,
                "r_trace_mohm": self.geometry.r_trace_mohm,
            }
        if self.sim is not None:
            out["sim"] = self.sim.to_dict()
        return out


def _clip(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def score_evaluated_design(
    spec: PowerSpec,
    design: PcbDesign,
    geom: GeometryResult,
    sim: SimMetrics | None,
) -> EvaluationOutput:
    """Compute tiered [0.0, 1.0] score, pass/fail flag, and bottleneck diagnosis."""
    # Cascade Stage 1 failure (DRC fail)
    if not geom.drc_passed and sim is None:
        primary_code = geom.violations[0].code if geom.violations else "drc_failed"
        score = round(0.05 + 0.12 * geom.stage1_score, 4)
        return EvaluationOutput(
            passed=False,
            score=score,
            reason=primary_code,
            stage_reached="geometry_drc",
            subscores={"drc": geom.stage1_score},
            bottleneck=primary_code,
            design=design,
            geometry=geom,
            sim=None,
        )

    if sim is None or not sim.converged:
        reason = sim.error_message if sim and sim.error_message else "spice_non_convergence"
        return EvaluationOutput(
            passed=False,
            score=0.14 if geom.drc_passed else 0.08,
            reason=reason,
            stage_reached="spice_sim",
            subscores={"drc": geom.stage1_score},
            bottleneck=reason,
            design=design,
            geometry=geom,
            sim=sim,
        )

    # Tier 1: Output voltage regulation gate
    if sim.vout_error_pct > 5.0:
        v_prog = math.exp(-sim.vout_error_pct / 20.0)
        score = round(0.16 + 0.18 * v_prog * geom.stage1_score, 4)
        return EvaluationOutput(
            passed=False,
            score=score,
            reason="vout_out_of_spec",
            stage_reached="spice_sim",
            subscores={"drc": geom.stage1_score, "vout_accuracy": v_prog},
            bottleneck="vout_out_of_spec",
            design=design,
            geometry=geom,
            sim=sim,
        )

    # Tier 2: Multi-objective physical performance subscores in [0, 1]
    s_vout = math.exp(-sim.vout_error_pct / 1.8)

    eff_floor = max(0.65, spec.target_efficiency - 0.20)
    s_eff = _clip((sim.efficiency - eff_floor) / max(0.05, 0.985 - eff_floor))

    # Log-scaled ripple score keeps clean gradient from 5x target down to 0.2x target
    rip_ratio = sim.ripple_mv_pp / max(1.0, spec.max_ripple_mv)
    s_rip = _clip(1.0 - math.log(1.0 + rip_ratio) / math.log(6.0))
    if rip_ratio <= 1.0:
        # Reward beating the ripple target smoothly up to 1.0
        s_rip = 0.65 + 0.35 * (1.0 - rip_ratio)

    worst_trans = max(sim.transient_drop_mv, sim.transient_overshoot_mv)
    trans_ratio = worst_trans / max(1.0, spec.max_transient_mv)
    s_trans = math.exp(-0.55 * trans_ratio) if trans_ratio > 1.0 else (0.65 + 0.35 * (1.0 - trans_ratio))

    area_ratio = geom.board_area_mm2 / max(1.0, spec.max_area_mm2)
    if area_ratio <= 1.0:
        s_area = 0.65 + 0.35 * _clip(1.0 - 0.5 * area_ratio)
    else:
        s_area = 0.65 * math.exp(-2.0 * (area_ratio - 1.0))

    ring_ratio = sim.v_sw_peak_v / max(1.0, spec.v_ds_max_v)
    if ring_ratio <= 1.0:
        s_ring = 0.65 + 0.35 * _clip((1.0 - ring_ratio) / 0.35)
    else:
        s_ring = 0.50 * math.exp(-4.0 * (ring_ratio - 1.0))

    # Weighted composite performance
    perf = (
        0.10 * s_vout
        + 0.24 * s_eff
        + 0.20 * s_rip
        + 0.16 * s_trans
        + 0.16 * s_area
        + 0.14 * s_ring
    )

    # Check hard engineering constraints for pass/fail & failure diagnostics
    hard_failures: list[tuple[str, float]] = []
    if not geom.drc_passed:
        hard_failures.append((geom.violations[0].code, 1.0 - geom.stage1_score + 0.5))
    if sim.vout_error_pct > 2.5:
        hard_failures.append(("vout_out_of_spec", sim.vout_error_pct / 2.5))
    if sim.v_sw_peak_v > spec.v_ds_max_v:
        hard_failures.append(("ringing_overvoltage", ring_ratio))
    if sim.ripple_mv_pp > spec.max_ripple_mv:
        hard_failures.append(("ripple_exceeded", rip_ratio))
    if worst_trans > spec.max_transient_mv:
        hard_failures.append(("transient_drop_exceeded", trans_ratio))
    if geom.board_area_mm2 > spec.max_area_mm2:
        hard_failures.append(("area_over_budget", area_ratio))
    if sim.efficiency < spec.target_efficiency:
        hard_failures.append(("efficiency_low", (spec.target_efficiency - sim.efficiency) * 10.0 + 1.0))
    if sim.energy_balance_err_pct > 3.0:
        hard_failures.append(("steady_state_unconverged", sim.energy_balance_err_pct / 3.0))

    passed = len(hard_failures) == 0
    if passed:
        reason = "ok"
        # Identify dominant physical loss bottleneck for Advisor even when passing
        loss_map = {
            "switching_loss_dominant": sim.losses.switching_w,
            "conduction_loss_dominant": sim.losses.conduction_w,
            "dcr_loss_dominant": sim.losses.dcr_w,
            "trace_loss_dominant": sim.losses.trace_w,
            "snubber_loss_dominant": sim.losses.snubber_w,
        }
        bottleneck = max(loss_map, key=loss_map.get)  # type: ignore[arg-type]
        p_hard = 1.0
    else:
        hard_failures.sort(key=lambda item: item[1], reverse=True)
        reason = hard_failures[0][0]
        bottleneck = reason
        p_hard = max(0.55, 1.0 - 0.12 * len(hard_failures))

    # Map into [0.35, 1.0] (or slightly lower if DRC also failed when sim was forced)
    raw_score = (0.35 + 0.65 * perf) * p_hard * (1.0 if geom.drc_passed else 0.70)
    score = round(_clip(raw_score, 0.0, 1.0), 4)

    return EvaluationOutput(
        passed=passed,
        score=score,
        reason=reason,
        stage_reached="spice_sim",
        subscores={
            "drc": geom.stage1_score,
            "vout_accuracy": s_vout,
            "efficiency": s_eff,
            "ripple": s_rip,
            "transient": s_trans,
            "power_density": s_area,
            "ringing_margin": s_ring,
        },
        bottleneck=bottleneck,
        design=design,
        geometry=geom,
        sim=sim,
    )


def evaluate_design(
    spec: PowerSpec,
    completion_or_design: str | PcbDesign,
    *,
    backend: SimBackend = "auto",
    skip_sim_on_drc_fail: bool = True,
    timeout_s: float = 8.0,
    artifacts_dir: Path | None = None,
    strict: bool = False,
) -> EvaluationOutput:
    """Full Verification Cascade: Parse -> Stage 1 PCB DRC/Parasitics -> Stage 2 SPICE Sim."""
    if isinstance(completion_or_design, str):
        design, err = parse_design_json(completion_or_design, strict=strict)
        if design is None:
            return EvaluationOutput(
                passed=False,
                score=0.0,
                reason=err,
                stage_reached="parse",
                bottleneck=err,
            )
    elif strict:
        raise TypeError("Strict evaluation requires the original serialized completion")
    else:
        design = completion_or_design

    geom = analyze_pcb_geometry(spec, design)
    if not geom.drc_passed and skip_sim_on_drc_fail:
        return score_evaluated_design(spec, design, geom, sim=None)

    sim = simulate_power_circuit(spec, design, geom, backend=backend, timeout_s=timeout_s, artifacts_dir=artifacts_dir)
    return score_evaluated_design(spec, design, geom, sim=sim)
