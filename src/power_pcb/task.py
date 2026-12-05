"""evolft TaskSpec plugin for High-Power-Density DC-DC Power PCB Co-Design."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from evolft.types import Problem, VerifyResult

from power_pcb.benchmarks import (
    SYSTEM_PROMPT,
    format_spec_prompt,
    get_audit_specs,
    get_holdout_specs,
    get_seed_specs,
    resolve_spec,
)
from power_pcb.geometry import EDGE_MARGIN_MM
from power_pcb.renderer import SnapshotLogger
from power_pcb.schema import PowerSpec, board_dimension_feedback
from power_pcb.scoring import evaluate_design
from power_pcb.simulator import SimBackend


def _spec_to_problem(spec: PowerSpec, source_kind: str = "seed") -> Problem:
    return Problem(
        id=spec.spec_id,
        prompt=format_spec_prompt(spec),
        metadata={
            "power_spec": spec.to_dict(),
            "difficulty": spec.difficulty,
        },
        source_seed_id=spec.spec_id,
        source_kind=source_kind,
    )


class PowerPcbTask:
    """evolft TaskSpec plugin with coupled 2D PCB DRC, ngspice physics, and periodic PCB drawings.

    Plug directly into evolft via:
        evolft run --task src/power_pcb/task.py:PowerPcbTask

    Environment variables (optional):
        POWER_PCB_SNAPSHOT_DIR: directory to save periodic SVG + .kicad_pcb drawings
                                (default: runs/pcb_snapshots)
        POWER_PCB_SNAPSHOT_EVERY_N: save a PCB drawing every N verifications (default: 12)
        POWER_PCB_BACKEND: "auto" | "ngspice" | "ode" (default: "auto")
    """

    name: str = "power_pcb"
    description: str = (
        "High-power-density, low-ripple DC-DC Power PCB circuit + 2D layout co-design "
        "(coupled PCB parasitic extraction + ngspice transient verification + SVG/KiCad export)."
    )
    system_prompt: str = SYSTEM_PROMPT

    def __init__(
        self,
        *,
        snapshot_dir: str | Path | None = None,
        snapshot_every_n: int | None = None,
        backend: SimBackend | None = None,
        skip_sim_on_drc_fail: bool = True,
    ) -> None:
        env_dir = os.environ.get("POWER_PCB_SNAPSHOT_DIR", "runs/pcb_snapshots")
        env_every = int(os.environ.get("POWER_PCB_SNAPSHOT_EVERY_N", "12"))
        env_backend = os.environ.get("POWER_PCB_BACKEND", "auto")

        self.backend: SimBackend = backend or env_backend  # type: ignore[assignment]
        self.skip_sim_on_drc_fail = skip_sim_on_drc_fail

        resolved_dir = snapshot_dir if snapshot_dir is not None else env_dir
        resolved_every = snapshot_every_n if snapshot_every_n is not None else env_every
        self.snapshot_logger: SnapshotLogger | None = (
            SnapshotLogger(Path(resolved_dir), every_n=resolved_every, save_on_new_best=True)
            if resolved_dir
            else None
        )

    def get_seeds(self) -> list[Problem]:
        """Return 9 graded L1->L3 seed problems (lemmas) for Problem GA & replay."""
        return [_spec_to_problem(s, source_kind="seed") for s in get_seed_specs()]

    def get_holdout(self) -> list[Problem]:
        """Return 6 fixed holdout problems for the evolft Eval Gate & anchor checks."""
        return [_spec_to_problem(s, source_kind="holdout") for s in get_holdout_specs()]

    def get_audit(self) -> list[Problem]:
        """Return 4 secret OOD Held-out transfer problems (never used for FT/promotion)."""
        return [_spec_to_problem(s, source_kind="audit") for s in get_audit_specs()]

    def verify(
        self, prompt: str, completion: str, metadata: dict[str, Any]
    ) -> VerifyResult:
        """Run 2-stage Verification Cascade (PCB DRC -> ngspice) and log periodic PCB drawings."""
        spec = resolve_spec(prompt, metadata)
        out = evaluate_design(
            spec,
            completion,
            backend=self.backend,
            skip_sim_on_drc_fail=self.skip_sim_on_drc_fail,
        )

        details = out.to_details_dict()
        if not out.passed:
            feedback = {"board_dimensions": board_dimension_feedback(spec, completion)}
            if out.geometry is not None and out.design is not None:
                feedback["outside_board"] = [
                    {
                        "component": name,
                        "dx_mm": self._required_shift(box.x0, box.x1, out.design.board_w_mm),
                        "dy_mm": self._required_shift(box.y0, box.y1, out.design.board_h_mm),
                    }
                    for violation in out.geometry.violations if violation.code == "drc_out_of_bounds"
                    for name in violation.components
                    for box in (out.geometry.boxes[name],)
                ]
            details["retry_feedback"] = feedback
        if self.snapshot_logger is not None:
            tag = str((metadata or {}).get("snapshot_tag", ""))
            saved = self.snapshot_logger.maybe_log(spec, out, tag=tag)
            if saved is not None:
                details["pcb_snapshot_svg"] = str(saved)

        return VerifyResult(
            passed=out.passed,
            score=out.score,
            reason=out.reason,
            details=details,
            stage_reached=out.stage_reached,
        )

    @staticmethod
    def _required_shift(low: float, high: float, board_size: float) -> float | None:
        minimum = EDGE_MARGIN_MM - low
        maximum = board_size - EDGE_MARGIN_MM - high
        if minimum > maximum:
            return None
        return round(max(minimum, min(0.0, maximum)), 6)
