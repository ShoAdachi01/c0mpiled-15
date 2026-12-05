"""Specialized Power Electronics PCB Design Verifier, Renderer & evolft TaskSpec."""

from power_pcb.benchmarks import get_audit_specs, get_holdout_specs, get_seed_specs
from power_pcb.geometry import GeometryResult, analyze_pcb_geometry
from power_pcb.renderer import SnapshotLogger, export_kicad_pcb, render_pcb_svg
from power_pcb.schema import PcbDesign, Placement, PowerSpec, parse_design_json
from power_pcb.scoring import EvaluationOutput, evaluate_design
from power_pcb.simulator import SimMetrics, simulate_power_circuit
from power_pcb.task import PowerPcbTask

__all__ = [
    "EvaluationOutput",
    "GeometryResult",
    "PcbDesign",
    "Placement",
    "PowerPcbTask",
    "PowerSpec",
    "SimMetrics",
    "SnapshotLogger",
    "analyze_pcb_geometry",
    "evaluate_design",
    "export_kicad_pcb",
    "get_audit_specs",
    "get_holdout_specs",
    "get_seed_specs",
    "parse_design_json",
    "render_pcb_svg",
    "simulate_power_circuit",
]
