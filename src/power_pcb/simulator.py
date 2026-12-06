"""Stage 2 Verifier: ngspice switching power-stage simulator (+ calibrated ODE fallback)."""

from __future__ import annotations

import csv
import json
import math
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from power_pcb.geometry import GeometryResult
from power_pcb.schema import CAP_CATALOG, PcbDesign, PowerSpec

SimBackend = Literal["auto", "ngspice", "ode"]
_LOAD_STEP_RISE_S = 1e-6


@dataclass
class LossBreakdown:
    """Power loss decomposition (Watts) used for physics diagnosis and Advisor feedback."""

    conduction_w: float
    switching_w: float
    dcr_w: float
    trace_w: float
    snubber_w: float

    @property
    def total_w(self) -> float:
        return self.conduction_w + self.switching_w + self.dcr_w + self.trace_w + self.snubber_w

    def to_dict(self) -> dict[str, float]:
        d = asdict(self)
        d["total_w"] = round(self.total_w, 4)
        return d


@dataclass
class SimMetrics:
    """Electrical & transient simulation results from ngspice or ODE backend."""

    converged: bool
    backend: str
    vout_avg_v: float
    vout_error_pct: float
    ripple_mv_pp: float
    transient_drop_mv: float
    transient_overshoot_mv: float
    v_sw_peak_v: float
    efficiency: float
    energy_balance_err_pct: float
    losses: LossBreakdown
    waveform_t_us: list[float] = field(default_factory=list)
    waveform_vout_v: list[float] = field(default_factory=list)
    waveform_vsw_v: list[float] = field(default_factory=list)
    waveform_iload_a: list[float] = field(default_factory=list)
    error_message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "converged": self.converged,
            "backend": self.backend,
            "vout_avg_v": round(self.vout_avg_v, 4),
            "vout_error_pct": round(self.vout_error_pct, 3),
            "ripple_mv_pp": round(self.ripple_mv_pp, 3),
            "transient_drop_mv": round(self.transient_drop_mv, 3),
            "transient_overshoot_mv": round(self.transient_overshoot_mv, 3),
            "v_sw_peak_v": round(self.v_sw_peak_v, 3),
            "efficiency": round(self.efficiency, 4),
            "energy_balance_err_pct": round(self.energy_balance_err_pct, 3),
            "losses": self.losses.to_dict(),
            "error_message": self.error_message,
        }


def _derived_electrical_params(spec: PowerSpec, design: PcbDesign, geom: GeometryResult) -> dict[str, float]:
    """Compute realistic parasitic & loss parameters from design + PCB geometry."""
    n_phases = 2.0 if design.topology == "interleaved_2phase_buck" else 1.0
    f_sw = design.f_sw_khz * 1e3
    cap_tech = CAP_CATALOG[design.c_out_type]

    # Output cap ESR scales inversely with capacitance
    c_out_esr_ohm = (cap_tech.esr_mohm_per_100uf * 1e-3) * (100.0 / max(4.7, design.c_out_uf))
    c_out_esr_ohm = max(0.0012, c_out_esr_ohm)
    c_out_esl_h = cap_tech.esl_nh * 1e-9

    # Inductor DCR scales with L and inversely with current rating (smaller L -> lower DCR)
    i_phase = max(spec.i_load_a, spec.i_step_high_a * 0.75) / n_phases
    r_dcr_ohm = max(0.002, (0.004 + 0.0022 * (design.inductor_uh**0.65)) / max(1.0, i_phase**0.35))

    # MOSFET switching parameters: lower Rds_on trades off with higher Qg and Coss
    rds_ohm = design.mosfet_rds_mohm * 1e-3
    qg_c = (18e-9) * math.sqrt(8.0 / max(1.5, design.mosfet_rds_mohm))
    c_oss_f = (350e-12) * (8.0 / max(1.5, design.mosfet_rds_mohm))
    t_sw_s = 6e-9 * math.sqrt(8.0 / max(1.5, design.mosfet_rds_mohm))

    r_trace_ohm = geom.r_trace_mohm * 1e-3
    l_par_h = geom.l_par_sw_nh * 1e-9

    # Effective duty cycle including IR drop feed-forward + model's duty_trim
    if design.topology == "two_stage_buck":
        # Two-stage cascade: Vin -> Vmid -> Vout (much better duty ratio at high step-down)
        v_mid = math.sqrt(spec.vin_v * spec.vout_target_v)
        d_nom = spec.vout_target_v / max(0.5, v_mid)
    else:
        d_nom = spec.vout_target_v / max(0.5, spec.vin_v)
    duty = max(0.02, min(0.95, d_nom + design.duty_trim))

    # Switching + gate drive + core + snubber losses (prevents infinite-f_sw reward hacking)
    v_stage_in = math.sqrt(spec.vin_v * spec.vout_target_v) if design.topology == "two_stage_buck" else spec.vin_v
    i_load = spec.i_load_a
    p_cond_fet = n_phases * ((i_load / n_phases) ** 2) * rds_ohm
    p_dcr = n_phases * ((i_load / n_phases) ** 2) * r_dcr_ohm
    p_trace = (i_load**2) * r_trace_ohm

    # Switching overlap + gate charge (V_drive = 5V) + Coss discharge + core loss
    p_sw_overlap = 0.5 * v_stage_in * i_load * (2.0 * t_sw_s) * f_sw
    p_gate = 2.0 * n_phases * qg_c * 5.0 * f_sw
    p_coss = 0.5 * n_phases * c_oss_f * (v_stage_in**2) * f_sw
    p_core = 0.015 * ((f_sw / 500e3) ** 1.45) * (design.inductor_uh**0.3) * max(1.0, spec.p_out_w / 10.0)
    if design.topology == "two_stage_buck":
        # Extra first-stage conversion loss (~2.5% of output power + switching)
        p_stage1 = (
            0.022 * spec.p_out_w
            + 0.5 * spec.vin_v * (i_load * spec.vout_target_v / max(1.0, v_stage_in)) * t_sw_s * f_sw
        )
        p_sw_total = p_sw_overlap + p_gate + p_coss + p_core + p_stage1
    else:
        p_sw_total = p_sw_overlap + p_gate + p_coss + p_core

    # RC snubber dissipation: P_snub = C_snub * V_in^2 * f_sw
    p_snub = (design.snubber_c_nf * 1e-9) * (v_stage_in**2) * f_sw if design.snubber_enabled else 0.0

    # Parasitic switch-node ringing peak (underdamped LC tank: L_par_sw & C_oss, damped by snubber)
    z_ring = math.sqrt(l_par_h / max(1e-12, c_oss_f))
    r_damp_base = rds_ohm + r_trace_ohm + 0.35
    if design.snubber_enabled:
        # Optimal snubber R ~ Z_ring with C_snub >= 2 * C_oss strongly damps ringing
        c_ratio = (design.snubber_c_nf * 1e-9) / max(1e-12, c_oss_f)
        match_quality = math.exp(-abs(math.log(max(0.1, design.snubber_r_ohm / max(0.5, z_ring)))))
        zeta = min(1.2, (r_damp_base / (2.0 * z_ring)) + 0.65 * match_quality * min(1.0, c_ratio / 2.5))
    else:
        zeta = min(0.85, r_damp_base / (2.0 * max(0.5, z_ring)))
    overshoot_factor = math.exp(-math.pi * zeta / math.sqrt(max(0.05, 1.0 - min(0.95, zeta**2))))
    # Also includes di/dt inductive kick from fast switching edge
    di_dt_kick_v = l_par_h * (i_load / n_phases) / max(2e-9, t_sw_s * 1.5) * (1.0 - 0.65 * min(1.0, zeta))
    v_sw_peak = v_stage_in * (1.0 + 0.85 * overshoot_factor) + di_dt_kick_v

    return {
        "n_phases": n_phases,
        "f_sw": f_sw,
        "v_stage_in": v_stage_in,
        "duty": duty,
        "rds_ohm": rds_ohm,
        "r_dcr_ohm": r_dcr_ohm,
        "r_trace_ohm": r_trace_ohm,
        "c_out_esr_ohm": c_out_esr_ohm,
        "c_out_esl_h": c_out_esl_h,
        "l_par_h": l_par_h,
        "c_oss_f": c_oss_f,
        "p_cond_fet": p_cond_fet,
        "p_dcr": p_dcr,
        "p_trace": p_trace,
        "p_sw_total": p_sw_total,
        "p_snub": p_snub,
        "v_sw_peak": v_sw_peak,
    }


def build_ngspice_netlist(
    spec: PowerSpec, design: PcbDesign, geom: GeometryResult, out_data_path: Path
) -> tuple[str, dict[str, float]]:
    """Generate a deterministic, cheat-proof ngspice `.cir` netlist with PCB parasitics."""
    p = _derived_electrical_params(spec, design, geom)
    t_per = 1.0 / p["f_sw"]
    t_on = p["duty"] * t_per
    t_rise = min(5e-9, t_per * 0.01)
    n_settle = 35
    n_steady = 8
    n_trans = 18
    t_steady_start = n_settle * t_per
    t_step = (n_settle + n_steady) * t_per
    t_end = (n_settle + n_steady + n_trans) * t_per
    t_step_sim = t_per / 25.0

    l_h = design.inductor_uh * 1e-6
    c_out_f = design.c_out_uf * 1e-6
    c_in_f = design.c_in_uf * 1e-6
    r_esr = p["c_out_esr_ohm"]
    r_dcr = p["r_dcr_ohm"]
    r_trace = p["r_trace_ohm"]
    rds = max(0.001, p["rds_ohm"])
    v_in = p["v_stage_in"]

    lines = [
        f"* PowerPCB auto-generated netlist: {spec.spec_id} ({design.topology})",
        f".model SW_FET sw(vt=2.5 vh=0.2 ron={rds:.6g} roff=1e6)",
        f"V_IN vin_src 0 DC {v_in:.6g}",
        f"L_PAR_IN vin_src vin_node {max(0.5e-9, p['l_par_h'] * 0.4):.6g}",
        f"C_IN vin_node 0 {c_in_f:.6g} ic={v_in:.6g}",
        f"V_PWM1 pwm1 0 PULSE(0 5 0 {t_rise:.6g} {t_rise:.6g} {t_on:.6g} {t_per:.6g})",
        f"V_PWM1N pwm1n 0 PULSE(5 0 0 {t_rise:.6g} {t_rise:.6g} {t_on:.6g} {t_per:.6g})",
        "S_HS1 vin_node sw1_raw pwm1 0 SW_FET",
        "S_LS1 sw1_raw 0 pwm1n 0 SW_FET",
        f"L_PAR_SW1 sw1_raw sw1 {max(0.5e-9, p['l_par_h'] * 0.6):.6g}",
        f"C_OSS1 sw1 0 {p['c_oss_f']:.6g}",
        f"L_MAIN1 sw1 lx1 {l_h:.6g} ic={spec.i_step_low_a / p['n_phases']:.6g}",
        f"R_DCR1 lx1 vout_bus {r_dcr:.6g}",
    ]

    if design.topology == "interleaved_2phase_buck":
        t_delay2 = t_per * 0.5
        lines.extend(
            [
                f"V_PWM2 pwm2 0 PULSE(0 5 {t_delay2:.6g} {t_rise:.6g} {t_rise:.6g} {t_on:.6g} {t_per:.6g})",
                f"V_PWM2N pwm2n 0 PULSE(5 0 {t_delay2:.6g} {t_rise:.6g} {t_rise:.6g} {t_on:.6g} {t_per:.6g})",
                "S_HS2 vin_node sw2_raw pwm2 0 SW_FET",
                "S_LS2 sw2_raw 0 pwm2n 0 SW_FET",
                f"L_PAR_SW2 sw2_raw sw2 {max(0.5e-9, p['l_par_h'] * 0.6):.6g}",
                f"C_OSS2 sw2 0 {p['c_oss_f']:.6g}",
                f"L_MAIN2 sw2 lx2 {l_h:.6g} ic={spec.i_step_low_a / p['n_phases']:.6g}",
                f"R_DCR2 lx2 vout_bus {r_dcr:.6g}",
            ]
        )

    if design.snubber_enabled:
        lines.extend(
            [
                f"R_SNUB1 sw1 snub1 {design.snubber_r_ohm:.6g}",
                f"C_SNUB1 snub1 0 {design.snubber_c_nf * 1e-9:.6g}",
            ]
        )

    lines.extend(
        [
            f"R_TRACE vout_bus vout {max(1e-4, r_trace):.6g}",
            f"R_ESR vout cap_mid {r_esr:.6g}",
            f"C_OUT cap_mid 0 {c_out_f:.6g} ic={spec.vout_target_v:.6g}",
            "V_ISENSE vout vout_load 0",
            f"I_LOAD vout_load 0 PULSE({spec.i_step_low_a:.6g} {spec.i_step_high_a:.6g} "
            f"{t_step:.6g} {_LOAD_STEP_RISE_S:.6g} 1u {t_end:.6g} {t_end * 2:.6g})",
            f".ic v(vout)={spec.vout_target_v:.6g}",
            ".options reltol=5e-3 abstol=1e-9 vntol=1e-5 method=gear",
            ".control",
            "set wr_singlescale",
            "set wr_vecnames",
            f"tran {t_step_sim:.6g} {t_end:.6g} {t_steady_start:.6g} {t_step_sim:.6g} uic",
            f"wrdata {out_data_path.as_posix()} v(vout) v(sw1) i(V_ISENSE)",
            "quit",
            ".endc",
            ".end",
        ]
    )

    meta = {
        **p,
        "t_steady_start": t_steady_start,
        "t_step": t_step,
        "t_end": t_end,
        "t_per": t_per,
    }
    return "\n".join(lines) + "\n", meta


def _simulate_with_ngspice(
    spec: PowerSpec,
    design: PcbDesign,
    geom: GeometryResult,
    timeout_s: float = 8.0,
    *,
    artifacts_dir: Path | None = None,
) -> SimMetrics:
    with tempfile.TemporaryDirectory(prefix="power_pcb_") as tmpdir:
        tmp = Path(tmpdir)
        cir_path = tmp / "circuit.cir"
        dat_path = tmp / "wave.dat"
        netlist, meta = build_ngspice_netlist(spec, design, geom, dat_path)
        cir_path.write_text(netlist, encoding="utf-8")
        if artifacts_dir is not None:
            artifacts_dir.mkdir(parents=True, exist_ok=True)
            portable_netlist = netlist.replace(dat_path.as_posix(), dat_path.name)
            (artifacts_dir / "circuit.cir").write_text(portable_netlist, encoding="utf-8")

        try:
            proc = subprocess.run(
                ["ngspice", "-b", str(cir_path)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            return _failed_sim("ngspice", f"ngspice_timeout_or_exec:{exc}")

        if proc.returncode != 0 or not dat_path.exists():
            return _failed_sim("ngspice", "spice_non_convergence")

        t_arr: list[float] = []
        vout_arr: list[float] = []
        vsw_arr: list[float] = []
        iload_arr: list[float] = []

        for line in dat_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split()
            if len(parts) < 4:
                continue
            try:
                t_val = float(parts[0])
                v_val = float(parts[1])
                vsw_val = float(parts[2])
                il_val = float(parts[3])
            except ValueError:
                continue
            if all(math.isfinite(x) for x in (t_val, v_val, vsw_val, il_val)):
                t_arr.append(t_val)
                vout_arr.append(v_val)
                vsw_arr.append(vsw_val)
                iload_arr.append(il_val)

        if len(t_arr) < 20:
            return _failed_sim("ngspice", "spice_non_convergence")

        if artifacts_dir is not None:
            with (artifacts_dir / "waveform.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("time_s", "vout_v", "switch_node_v", "load_current_a"))
                writer.writerows(zip(t_arr, vout_arr, vsw_arr, iload_arr, strict=True))
            windows = {
                "steady_start_s": t_arr[0],
                "step_s": meta["t_step"],
                "transient_end_s": t_arr[-1],
                "load_step_rise_s": _LOAD_STEP_RISE_S,
            }
            (artifacts_dir / "windows.json").write_text(json.dumps(windows, indent=2) + "\n")
        return _extract_metrics_from_waveforms(
            spec, design, geom, meta, t_arr, vout_arr, vsw_arr, iload_arr, backend="ngspice"
        )


def _simulate_with_ode(spec: PowerSpec, design: PcbDesign, geom: GeometryResult) -> SimMetrics:
    """Calibrated pure-Python switching converter transient ODE solver (RK2).

    Used automatically when ngspice binary is absent (e.g., local unit tests on macOS).
    Uses identical parasitic L_par, R_trace, ESR, DCR, switching losses, and step-load physics.
    """
    p = _derived_electrical_params(spec, design, geom)
    n_phases = int(p["n_phases"])
    f_sw = p["f_sw"]
    t_per = 1.0 / f_sw
    duty = p["duty"]
    v_in = p["v_stage_in"]
    l_h = design.inductor_uh * 1e-6
    c_out_f = design.c_out_uf * 1e-6
    r_esr = p["c_out_esr_ohm"]

    n_settle = 25
    n_steady = 8
    n_trans = 18
    steps_per_cycle = 24
    dt = t_per / steps_per_cycle

    t_steady_start = n_settle * t_per
    t_step = (n_settle + n_steady) * t_per
    total_steps = (n_settle + n_steady + n_trans) * steps_per_cycle

    # State variables: phase inductor currents + output cap voltage + current-mode PI loop
    i_l = [spec.i_step_low_a / n_phases for _ in range(n_phases)]
    v_cap = spec.vout_target_v
    v_ref = spec.vout_target_v * (1.0 + design.duty_trim * 0.5)
    # Current-mode control (CMC) eliminates LC double-pole ringing & gives realistic step-load response
    v_err_int = spec.i_step_low_a
    gm_v = 18.0 * (spec.i_load_a / max(1.0, spec.vout_target_v))  # outer voltage-to-current transconductance (A/V)
    ki_v = 1.2e5 * (spec.i_load_a / max(1.0, spec.vout_target_v))
    r_i_gain = 1.2 / max(1.0, v_in)  # inner current-loop proportional gain

    t_arr: list[float] = []
    vout_arr: list[float] = []
    vsw_arr: list[float] = []
    iload_arr: list[float] = []

    for step in range(total_steps):
        t = step * dt
        step_fraction = max(0.0, min(1.0, (t - t_step) / _LOAD_STEP_RISE_S))
        i_load = spec.i_step_low_a + step_fraction * (spec.i_step_high_a - spec.i_step_low_a)

        # Average current-mode control: outer voltage loop sets target inductor current
        i_sum = sum(i_l)
        v_out = v_cap + (i_sum - i_load) * r_esr
        v_err = v_ref - v_out
        v_err_int = max(0.0, min(spec.i_step_high_a * 2.5, v_err_int + ki_v * v_err * dt))
        i_cmd = max(0.0, min(spec.i_step_high_a * 2.5, v_err_int + gm_v * v_err))
        duty_eff = max(0.02, min(0.95, duty + r_i_gain * (i_cmd - i_sum)))
        v_sw_inst = 0.0

        d_phase = 1.0 / steps_per_cycle
        for ph in range(n_phases):
            phase_frac = ((t / t_per) + ph / n_phases) % 1.0
            # Exact sub-step PWM duty averaging avoids discrete-step quantization error
            on_frac = max(0.0, min(1.0, (duty_eff - phase_frac) / d_phase))
            v_sw = v_in * on_frac
            if ph == 0:
                # Include damped parasitic ringing spike right after rising edge
                if phase_frac < 0.08:
                    ring_excess = max(0.0, p["v_sw_peak"] - v_in)
                    v_sw_inst = v_in + ring_excess * math.exp(-phase_frac / 0.025) * math.sin(phase_frac * 95.0)
                else:
                    v_sw_inst = v_sw
            di_dt = (v_sw - v_out - i_l[ph] * (p["rds_ohm"] + p["r_dcr_ohm"] + p["r_trace_ohm"] * n_phases)) / l_h
            i_l[ph] = max(-2.0, min(200.0, i_l[ph] + di_dt * dt))

        i_sum_new = sum(i_l)
        dv_dt = (0.5 * (i_sum + i_sum_new) - i_load) / c_out_f
        v_cap = max(0.0, min(v_in * 1.2, v_cap + dv_dt * dt))
        v_out_new = v_cap + (i_sum_new - i_load) * r_esr

        if not math.isfinite(v_out_new):
            return _failed_sim("ode", "spice_non_convergence")

        if t >= t_steady_start:
            t_arr.append(t)
            vout_arr.append(v_out_new)
            vsw_arr.append(v_sw_inst)
            iload_arr.append(i_load)

    meta = {
        **p,
        "t_steady_start": t_steady_start,
        "t_step": t_step,
        "t_end": total_steps * dt,
        "t_per": t_per,
    }
    return _extract_metrics_from_waveforms(
        spec, design, geom, meta, t_arr, vout_arr, vsw_arr, iload_arr, backend="ode_fallback"
    )


def _extract_metrics_from_waveforms(
    spec: PowerSpec,
    design: PcbDesign,
    geom: GeometryResult,
    meta: dict[str, float],
    t_arr: list[float],
    vout_arr: list[float],
    vsw_arr: list[float],
    iload_arr: list[float],
    backend: str,
) -> SimMetrics:
    t_step = meta["t_step"]
    steady_v = [v for t, v in zip(t_arr, vout_arr) if t < t_step]
    trans_v = [v for t, v in zip(t_arr, vout_arr) if t >= t_step]

    if len(steady_v) < 8 or len(trans_v) < 8:
        return _failed_sim(backend, "spice_non_convergence")

    vout_avg = sum(steady_v) / len(steady_v)
    vout_err_pct = abs(vout_avg - spec.vout_target_v) / max(0.1, spec.vout_target_v) * 100.0
    ripple_mv_pp = (max(steady_v) - min(steady_v)) * 1000.0

    # Energy balance / convergence check across steady-state window
    n_half = max(1, len(steady_v) // 2)
    v_first = sum(steady_v[:n_half]) / n_half
    v_second = sum(steady_v[n_half:]) / max(1, len(steady_v) - n_half)
    energy_bal_err_pct = abs(v_second - v_first) / max(0.1, abs(vout_avg)) * 100.0

    # Transient step-load droop & overshoot relative to steady average
    transient_drop_mv = max(0.0, (vout_avg - min(trans_v)) * 1000.0)
    transient_overshoot_mv = max(0.0, (max(trans_v) - vout_avg) * 1000.0)

    # Combine simulated switch-node spike and analytical parasitic ringing peak
    sim_vsw_peak = max(vsw_arr) if vsw_arr else meta["v_sw_peak"]
    v_sw_peak = max(sim_vsw_peak, meta["v_sw_peak"])

    losses = LossBreakdown(
        conduction_w=round(meta["p_cond_fet"], 4),
        switching_w=round(meta["p_sw_total"], 4),
        dcr_w=round(meta["p_dcr"], 4),
        trace_w=round(meta["p_trace"], 4),
        snubber_w=round(meta["p_snub"], 4),
    )
    p_out_actual = max(0.01, vout_avg * spec.i_load_a)
    efficiency = p_out_actual / (p_out_actual + losses.total_w)
    efficiency = max(0.0, min(0.995, efficiency))

    # Downsample waveform to <= 160 points for compact SVG plotting
    stride = max(1, len(t_arr) // 160)
    t0 = t_arr[0]
    wf_t_us = [round((t - t0) * 1e6, 3) for t in t_arr[::stride]]
    wf_vout = [round(v, 5) for v in vout_arr[::stride]]
    wf_vsw = [round(v, 3) for v in vsw_arr[::stride]]
    wf_il = [round(il, 3) for il in iload_arr[::stride]]

    return SimMetrics(
        converged=True,
        backend=backend,
        vout_avg_v=vout_avg,
        vout_error_pct=vout_err_pct,
        ripple_mv_pp=ripple_mv_pp,
        transient_drop_mv=transient_drop_mv,
        transient_overshoot_mv=transient_overshoot_mv,
        v_sw_peak_v=v_sw_peak,
        efficiency=efficiency,
        energy_balance_err_pct=energy_bal_err_pct,
        losses=losses,
        waveform_t_us=wf_t_us,
        waveform_vout_v=wf_vout,
        waveform_vsw_v=wf_vsw,
        waveform_iload_a=wf_il,
    )


def _failed_sim(backend: str, error_message: str) -> SimMetrics:
    return SimMetrics(
        converged=False,
        backend=backend,
        vout_avg_v=0.0,
        vout_error_pct=100.0,
        ripple_mv_pp=9999.0,
        transient_drop_mv=9999.0,
        transient_overshoot_mv=9999.0,
        v_sw_peak_v=9999.0,
        efficiency=0.0,
        energy_balance_err_pct=100.0,
        losses=LossBreakdown(0.0, 0.0, 0.0, 0.0, 0.0),
        error_message=error_message,
    )


def simulate_power_circuit(
    spec: PowerSpec,
    design: PcbDesign,
    geom: GeometryResult,
    backend: SimBackend = "auto",
    timeout_s: float = 8.0,
    *,
    artifacts_dir: Path | None = None,
) -> SimMetrics:
    """Run Stage-2 power-stage simulation with ngspice (or ODE fallback)."""
    has_ngspice = shutil.which("ngspice") is not None
    if backend == "ngspice":
        if not has_ngspice:
            return _failed_sim("ngspice", "ngspice_not_installed")
        return _simulate_with_ngspice(spec, design, geom, timeout_s=timeout_s, artifacts_dir=artifacts_dir)
    if backend == "ode":
        return _simulate_with_ode(spec, design, geom)
    # auto
    if has_ngspice:
        return _simulate_with_ngspice(spec, design, geom, timeout_s=timeout_s, artifacts_dir=artifacts_dir)
    return _simulate_with_ode(spec, design, geom)
