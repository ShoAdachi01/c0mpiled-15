"""Graded Power PCB Curriculum (Seeds / Lemmas), Holdout Eval Gate, and OOD Audit Transfer Set."""

from __future__ import annotations

import re
from typing import Any

from power_pcb.schema import PowerSpec

SYSTEM_PROMPT = """You are a senior power-electronics & high-density PCB layout engineer.
Design a DC-DC converter circuit AND its 2D PCB component layout simultaneously.
Your 2D component placements physically determine the hot-loop parasitic inductance (Cin -> Q_hs -> Q_ls) and copper trace resistance, which are directly simulated in SPICE.

Output ONLY a single valid JSON object (wrapped in ```json ... ```) with these exact fields:
{
  "topology": "sync_buck" | "interleaved_2phase_buck" | "two_stage_buck",
  "f_sw_khz": number (50 to 3000),
  "board_w_mm": number,
  "board_h_mm": number,
  "inductor_uh": number (0.22 to 220),
  "c_in_uf": number (1 to 1000),
  "c_out_uf": number (4.7 to 4700),
  "c_out_type": "mlcc" | "polymer" | "electrolytic",
  "trace_width_mm": number (0.3 to 10.0),
  "snubber_enabled": boolean,
  "snubber_r_ohm": number (0.5 to 500),
  "snubber_c_nf": number (0.1 to 100),
  "duty_trim": number (-0.15 to 0.15),
  "mosfet_rds_mohm": number (1.5 to 80),
  "placements": {
    "Cin": {"x_mm": number, "y_mm": number, "rot_deg": 0|90|180|270, "side": "top"|"bottom"},
    "Q_hs": {"x_mm": number, "y_mm": number, "rot_deg": 0|90|180|270, "side": "top"|"bottom"},
    "Q_ls": {"x_mm": number, "y_mm": number, "rot_deg": 0|90|180|270, "side": "top"|"bottom"},
    "L1": {"x_mm": number, "y_mm": number, "rot_deg": 0|90|180|270, "side": "top"|"bottom"},
    "Cout": {"x_mm": number, "y_mm": number, "rot_deg": 0|90|180|270, "side": "top"|"bottom"}
  },
  "rationale": "short engineering summary"
}
Rules:
- Keep all components >= 0.5mm inside board edges and >= min_clearance apart on the same side.
- Minimize the Cin-Q_hs-Q_ls hot-loop perimeter to suppress switch-node ringing.
- Ensure trace_width_mm meets IPC-2221 ampacity for the load current.
- Use snubber_enabled=true and tuned R/C when parasitic ringing threatens Vds_max.
"""


def get_seed_specs() -> list[PowerSpec]:
    """9 curriculum seed problems (L1 -> L2 -> L3 lemmas) for Problem GA & continual FT."""
    return [
        # --- L1: Foundational lemmas (moderate step-down, standard area, basic efficiency/ripple) ---
        PowerSpec(
            spec_id="seed_l1_12v_5v_3a",
            name="L1 Standard 12V->5.0V 3A Buck",
            vin_v=12.0,
            vout_target_v=5.0,
            i_load_a=3.0,
            i_step_low_a=1.0,
            i_step_high_a=4.0,
            max_ripple_mv=35.0,
            max_transient_mv=120.0,
            target_efficiency=0.89,
            max_area_mm2=650.0,
            v_ds_max_v=24.0,
            board_max_w_mm=34.0,
            board_max_h_mm=26.0,
            base_parasitic_nh=2.0,
            difficulty="L1",
            description="Foundational 12V-to-5V buck balancing efficiency, ripple, and clean DRC.",
        ),
        PowerSpec(
            spec_id="seed_l1_12v_3v3_4a",
            name="L1 Embedded 12V->3.3V 4A",
            vin_v=12.0,
            vout_target_v=3.3,
            i_load_a=4.0,
            i_step_low_a=1.5,
            i_step_high_a=5.5,
            max_ripple_mv=30.0,
            max_transient_mv=100.0,
            target_efficiency=0.88,
            max_area_mm2=600.0,
            v_ds_max_v=24.0,
            board_max_w_mm=32.0,
            board_max_h_mm=24.0,
            base_parasitic_nh=2.5,
            difficulty="L1",
            description="Embedded rail 12V->3.3V with moderate transient step.",
        ),
        PowerSpec(
            spec_id="seed_l1_5v_1v8_3a",
            name="L1 Point-of-Load 5V->1.8V 3A",
            vin_v=5.0,
            vout_target_v=1.8,
            i_load_a=3.0,
            i_step_low_a=1.0,
            i_step_high_a=4.0,
            max_ripple_mv=25.0,
            max_transient_mv=80.0,
            target_efficiency=0.87,
            max_area_mm2=520.0,
            v_ds_max_v=15.0,
            board_max_w_mm=28.0,
            board_max_h_mm=22.0,
            base_parasitic_nh=1.8,
            difficulty="L1",
            description="Compact PoL rail requiring low ESR MLCC output filtering.",
        ),
        # --- L2: PCB parasitic & ringing lemmas (tight hot-loop, snubber tuning, high power density) ---
        PowerSpec(
            spec_id="seed_l2_24v_5v_5a_ringing",
            name="L2 High-Parasitic 24V->5.0V 5A",
            vin_v=24.0,
            vout_target_v=5.0,
            i_load_a=5.0,
            i_step_low_a=2.0,
            i_step_high_a=7.0,
            max_ripple_mv=28.0,
            max_transient_mv=110.0,
            target_efficiency=0.89,
            max_area_mm2=620.0,
            v_ds_max_v=36.0,
            board_max_w_mm=32.0,
            board_max_h_mm=24.0,
            base_parasitic_nh=5.5,
            difficulty="L2",
            description="Elevated parasitic inductance; tight Cin-Qhs-Qls hot-loop and RC snubber critical.",
        ),
        PowerSpec(
            spec_id="seed_l2_12v_1v8_6a_dense",
            name="L2 Compact 12V->1.8V 6A",
            vin_v=12.0,
            vout_target_v=1.8,
            i_load_a=6.0,
            i_step_low_a=2.0,
            i_step_high_a=8.0,
            max_ripple_mv=20.0,
            max_transient_mv=75.0,
            target_efficiency=0.87,
            max_area_mm2=480.0,
            v_ds_max_v=22.0,
            board_max_w_mm=26.0,
            board_max_h_mm=22.0,
            base_parasitic_nh=3.5,
            difficulty="L2",
            description="High power density PoL under strict board area and ripple budget.",
        ),
        PowerSpec(
            spec_id="seed_l2_18v_3v3_6a_snub",
            name="L2 Tight-Vds 18V->3.3V 6A",
            vin_v=18.0,
            vout_target_v=3.3,
            i_load_a=6.0,
            i_step_low_a=2.0,
            i_step_high_a=8.0,
            max_ripple_mv=25.0,
            max_transient_mv=90.0,
            target_efficiency=0.88,
            max_area_mm2=580.0,
            v_ds_max_v=28.0,
            board_max_w_mm=30.0,
            board_max_h_mm=24.0,
            base_parasitic_nh=5.0,
            difficulty="L2",
            description="Tight MOSFET Vds margin; requires minimal hot-loop + damped snubber.",
        ),
        # --- L3: High step-down ratio & severe step-load transient lemmas ---
        PowerSpec(
            spec_id="seed_l3_24v_1v8_8a",
            name="L3 High-Ratio 24V->1.8V 8A",
            vin_v=24.0,
            vout_target_v=1.8,
            i_load_a=8.0,
            i_step_low_a=2.0,
            i_step_high_a=11.0,
            max_ripple_mv=18.0,
            max_transient_mv=70.0,
            target_efficiency=0.86,
            max_area_mm2=640.0,
            v_ds_max_v=36.0,
            board_max_w_mm=32.0,
            board_max_h_mm=24.0,
            base_parasitic_nh=4.5,
            difficulty="L3",
            description="High 13:1 step-down with fast 3A->11A load step; interleaved or two-stage excels.",
        ),
        PowerSpec(
            spec_id="seed_l3_36v_3v3_7a",
            name="L3 Industrial 36V->3.3V 7A",
            vin_v=36.0,
            vout_target_v=3.3,
            i_load_a=7.0,
            i_step_low_a=2.0,
            i_step_high_a=10.0,
            max_ripple_mv=22.0,
            max_transient_mv=85.0,
            target_efficiency=0.87,
            max_area_mm2=700.0,
            v_ds_max_v=52.0,
            board_max_w_mm=34.0,
            board_max_h_mm=26.0,
            base_parasitic_nh=5.0,
            difficulty="L3",
            description="36V industrial rail with strict ringing ceiling and wide traces.",
        ),
        PowerSpec(
            spec_id="seed_l3_24v_1v2_10a",
            name="L3 Core Rail 24V->1.2V 10A",
            vin_v=24.0,
            vout_target_v=1.2,
            i_load_a=10.0,
            i_step_low_a=3.0,
            i_step_high_a=14.0,
            max_ripple_mv=15.0,
            max_transient_mv=60.0,
            target_efficiency=0.85,
            max_area_mm2=680.0,
            v_ds_max_v=36.0,
            board_max_w_mm=34.0,
            board_max_h_mm=24.0,
            base_parasitic_nh=4.0,
            difficulty="L3",
            description="20:1 step-down high-current core rail with aggressive transient spec.",
        ),
    ]


def get_holdout_specs() -> list[PowerSpec]:
    """6 fixed holdout problems for evolft Eval Gate & non-regression anchor checks."""
    return [
        PowerSpec(
            spec_id="holdout_l1_12v_3v3_3a5",
            name="Holdout L1 12V->3.3V 3.5A",
            vin_v=12.0,
            vout_target_v=3.3,
            i_load_a=3.5,
            i_step_low_a=1.0,
            i_step_high_a=5.0,
            max_ripple_mv=30.0,
            max_transient_mv=100.0,
            target_efficiency=0.89,
            max_area_mm2=600.0,
            v_ds_max_v=24.0,
            board_max_w_mm=32.0,
            board_max_h_mm=24.0,
            base_parasitic_nh=2.2,
            difficulty="L1",
            description="Non-regression anchor: standard 12V->3.3V buck.",
        ),
        PowerSpec(
            spec_id="holdout_l1_9v_2v5_4a",
            name="Holdout L1 9V->2.5V 4A",
            vin_v=9.0,
            vout_target_v=2.5,
            i_load_a=4.0,
            i_step_low_a=1.5,
            i_step_high_a=5.5,
            max_ripple_mv=25.0,
            max_transient_mv=90.0,
            target_efficiency=0.88,
            max_area_mm2=540.0,
            v_ds_max_v=20.0,
            board_max_w_mm=30.0,
            board_max_h_mm=22.0,
            base_parasitic_nh=2.5,
            difficulty="L1",
            description="Non-regression anchor: compact 9V->2.5V PoL.",
        ),
        PowerSpec(
            spec_id="holdout_l2_20v_5v_5a",
            name="Holdout L2 20V->5.0V 5A Ringing",
            vin_v=20.0,
            vout_target_v=5.0,
            i_load_a=5.0,
            i_step_low_a=2.0,
            i_step_high_a=7.5,
            max_ripple_mv=26.0,
            max_transient_mv=105.0,
            target_efficiency=0.89,
            max_area_mm2=600.0,
            v_ds_max_v=32.0,
            board_max_w_mm=32.0,
            board_max_h_mm=24.0,
            base_parasitic_nh=5.0,
            difficulty="L2",
            description="Holdout parasitic ringing suppression benchmark.",
        ),
        PowerSpec(
            spec_id="holdout_l2_12v_1v5_7a",
            name="Holdout L2 12V->1.5V 7A Dense",
            vin_v=12.0,
            vout_target_v=1.5,
            i_load_a=7.0,
            i_step_low_a=2.0,
            i_step_high_a=9.5,
            max_ripple_mv=18.0,
            max_transient_mv=70.0,
            target_efficiency=0.86,
            max_area_mm2=520.0,
            v_ds_max_v=22.0,
            board_max_w_mm=28.0,
            board_max_h_mm=22.0,
            base_parasitic_nh=3.5,
            difficulty="L2",
            description="Holdout dense low-voltage rail.",
        ),
        PowerSpec(
            spec_id="holdout_l3_28v_2v5_8a",
            name="Holdout L3 28V->2.5V 8A",
            vin_v=28.0,
            vout_target_v=2.5,
            i_load_a=8.0,
            i_step_low_a=2.5,
            i_step_high_a=11.0,
            max_ripple_mv=20.0,
            max_transient_mv=75.0,
            target_efficiency=0.87,
            max_area_mm2=660.0,
            v_ds_max_v=42.0,
            board_max_w_mm=34.0,
            board_max_h_mm=24.0,
            base_parasitic_nh=4.5,
            difficulty="L3",
            description="Holdout high-ratio transient benchmark.",
        ),
        PowerSpec(
            spec_id="holdout_l3_30v_1v8_9a",
            name="Holdout L3 30V->1.8V 9A",
            vin_v=30.0,
            vout_target_v=1.8,
            i_load_a=9.0,
            i_step_low_a=3.0,
            i_step_high_a=12.5,
            max_ripple_mv=16.0,
            max_transient_mv=65.0,
            target_efficiency=0.85,
            max_area_mm2=680.0,
            v_ds_max_v=45.0,
            board_max_w_mm=34.0,
            board_max_h_mm=25.0,
            base_parasitic_nh=4.8,
            difficulty="L3",
            description="Holdout severe step-down + ringing + transient combined.",
        ),
    ]


def get_audit_specs() -> list[PowerSpec]:
    """4 secret OOD Held-out transfer specs (NEVER used for FT or Eval Gate promotion)."""
    return [
        PowerSpec(
            spec_id="audit_h1_ai_accel_48v_0v9",
            name="AUDIT H1: AI Accelerator 48V->0.9V 15A",
            vin_v=48.0,
            vout_target_v=0.9,
            i_load_a=15.0,
            i_step_low_a=4.0,
            i_step_high_a=20.0,
            max_ripple_mv=12.0,
            max_transient_mv=50.0,
            target_efficiency=0.84,
            max_area_mm2=760.0,
            v_ds_max_v=65.0,
            board_max_w_mm=36.0,
            board_max_h_mm=26.0,
            base_parasitic_nh=5.0,
            difficulty="AUDIT",
            description="OOD 53:1 data-center AI accelerator power delivery.",
        ),
        PowerSpec(
            spec_id="audit_h2_ultra_dense_low_ripple",
            name="AUDIT H2: Ultra-Dense 12V->1.2V 6A (<10mVpp)",
            vin_v=12.0,
            vout_target_v=1.2,
            i_load_a=6.0,
            i_step_low_a=2.0,
            i_step_high_a=8.5,
            max_ripple_mv=10.0,
            max_transient_mv=45.0,
            target_efficiency=0.86,
            max_area_mm2=400.0,
            v_ds_max_v=20.0,
            board_max_w_mm=24.0,
            board_max_h_mm=20.0,
            base_parasitic_nh=4.5,
            difficulty="AUDIT",
            description="OOD ultra-compact 400mm^2 board with <10mVpp ripple & tight Vds.",
        ),
        PowerSpec(
            spec_id="audit_h3_gpu_burst_transient",
            name="AUDIT H3: GPU Burst 24V->1.0V (2A->14A Step)",
            vin_v=24.0,
            vout_target_v=1.0,
            i_load_a=8.0,
            i_step_low_a=2.0,
            i_step_high_a=14.0,
            max_ripple_mv=14.0,
            max_transient_mv=55.0,
            target_efficiency=0.85,
            max_area_mm2=620.0,
            v_ds_max_v=35.0,
            board_max_w_mm=32.0,
            board_max_h_mm=24.0,
            base_parasitic_nh=5.5,
            difficulty="AUDIT",
            description="OOD GPU inference burst transient load under high parasitic inductance.",
        ),
        PowerSpec(
            spec_id="audit_h4_drone_high_eff",
            name="AUDIT H4: Drone Power 24V->5.0V 8A (>92% Eff)",
            vin_v=24.0,
            vout_target_v=5.0,
            i_load_a=8.0,
            i_step_low_a=3.0,
            i_step_high_a=11.0,
            max_ripple_mv=20.0,
            max_transient_mv=80.0,
            target_efficiency=0.92,
            max_area_mm2=580.0,
            v_ds_max_v=36.0,
            board_max_w_mm=30.0,
            board_max_h_mm=24.0,
            base_parasitic_nh=4.0,
            difficulty="AUDIT",
            description="OOD high-efficiency, high power-density drone/edge power module.",
        ),
    ]


def format_spec_prompt(spec: PowerSpec) -> str:
    """Format a PowerSpec into a clean engineering specification prompt."""
    return (
        f"Design a high-power-density, low-ripple DC-DC power PCB module.\n"
        f"Spec ID: {spec.spec_id} ({spec.name})\n"
        f"Objective: {spec.description}\n"
        f"Electrical & PCB Constraints:\n"
        f"- Vin: {spec.vin_v:.1f} V\n"
        f"- Vout_target: {spec.vout_target_v:.2f} V (error <= 2.5%)\n"
        f"- I_load: {spec.i_load_a:.1f} A (Step load: {spec.i_step_low_a:.1f} A -> {spec.i_step_high_a:.1f} A)\n"
        f"- Max Output Ripple: {spec.max_ripple_mv:.1f} mVpp\n"
        f"- Max Transient Droop/Overshoot: {spec.max_transient_mv:.1f} mV\n"
        f"- Target Efficiency: >= {spec.target_efficiency * 100:.1f}%\n"
        f"- Max Board Area: {spec.max_area_mm2:.0f} mm^2 (max {spec.board_max_w_mm:.0f}x{spec.board_max_h_mm:.0f} mm)\n"
        f"- MOSFET Vds_max: {spec.v_ds_max_v:.1f} V (switch-node peak must stay below Vds_max)\n"
        f"- Min Component Clearance: {spec.min_clearance_mm:.1f} mm | Copper: {spec.copper_oz:.1f} oz | Base Parasitic: {spec.base_parasitic_nh:.1f} nH\n"
        f"Return ONLY the JSON design object."
    )


def _extract_num(pattern: str, text: str, default: float, *, group: int = 1) -> float:
    m = re.search(pattern, text, flags=re.IGNORECASE)
    if not m:
        return default
    try:
        return float(m.group(group))
    except ValueError:
        return default


def resolve_spec(prompt: str, metadata: dict[str, Any] | None = None) -> PowerSpec:
    """Resolve a PowerSpec from metadata, updating any numeric fields mutated in prompt text."""
    base_dict = (metadata or {}).get("power_spec")
    if isinstance(base_dict, dict):
        base = PowerSpec.from_dict(base_dict)
    else:
        base = get_seed_specs()[0]

    # If evolft ProblemGA mutated numbers in the prompt text, respect them cleanly
    number = r"([0-9]+(?:\.[0-9]+)?)"
    vin = _extract_num(rf"Vin:\s*{number}\s*V", prompt, base.vin_v)
    vout = _extract_num(rf"Vout_target:\s*{number}\s*V", prompt, base.vout_target_v)
    iload = _extract_num(rf"I_load:\s*{number}\s*A", prompt, base.i_load_a)
    step = rf"Step load:\s*{number}\s*A\s*->\s*{number}\s*A\b"
    step_low = _extract_num(step, prompt, base.i_step_low_a)
    step_high = _extract_num(step, prompt, max(iload * 1.15, base.i_step_high_a), group=2)
    ripple = _extract_num(rf"Max Output Ripple:\s*{number}\s*mV", prompt, base.max_ripple_mv)
    trans = _extract_num(rf"Max Transient[^:]*:\s*{number}\s*mV", prompt, base.max_transient_mv)
    eff_pct = _extract_num(rf"Target Efficiency:\s*(?:>=)?\s*{number}\s*%", prompt, base.target_efficiency * 100.0)
    area = _extract_num(rf"Max Board Area:\s*{number}\s*mm", prompt, base.max_area_mm2)
    board_size = rf"\bmax\s+{number}\s*x\s*{number}\s*mm\b"
    board_w = _extract_num(board_size, prompt, base.board_max_w_mm)
    board_h = _extract_num(board_size, prompt, base.board_max_h_mm, group=2)
    vds = _extract_num(rf"MOSFET Vds_max:\s*{number}\s*V", prompt, base.v_ds_max_v)
    clearance = _extract_num(rf"Min Component Clearance:\s*{number}\s*mm\b", prompt, base.min_clearance_mm)
    copper = _extract_num(rf"Copper:\s*{number}\s*oz\b", prompt, base.copper_oz)
    parasitic = _extract_num(rf"Base Parasitic:\s*{number}\s*nH\b", prompt, base.base_parasitic_nh)

    return PowerSpec(
        spec_id=base.spec_id,
        name=base.name,
        vin_v=max(3.3, min(60.0, vin)),
        vout_target_v=max(0.6, min(vin * 0.85, vout)),
        i_load_a=max(0.5, min(40.0, iload)),
        i_step_low_a=step_low,
        i_step_high_a=step_high,
        max_ripple_mv=max(5.0, ripple),
        max_transient_mv=max(20.0, trans),
        target_efficiency=max(0.70, min(0.96, eff_pct / 100.0)),
        max_area_mm2=max(200.0, area),
        v_ds_max_v=max(vin * 1.25, vds),
        board_max_w_mm=board_w,
        board_max_h_mm=board_h,
        min_clearance_mm=clearance,
        copper_oz=copper,
        base_parasitic_nh=parasitic,
        difficulty=base.difficulty,
        description=base.description,
    )
