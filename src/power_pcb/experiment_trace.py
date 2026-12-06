"""Persist phase timings from the training process for the Modal watchdog."""

from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from functools import wraps
from pathlib import Path


def write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


class TrainingTrace:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.started = time.monotonic()
        self.started_at = time.time()
        self.totals: dict[str, float] = {}
        self.grpo_updates = 0
        self.sft_updates = 0
        self.first_grpo_started: float | None = None
        self.stack: list[tuple[str, float]] = []
        self.publish()

    def publish(self, *, status: str = "running", error_type: str | None = None) -> None:
        write_json(
            self.path,
            {
                "pid": os.getpid(),
                "status": status,
                "error_type": error_type,
                "started": self.started,
                "started_at_unix": self.started_at,
                "last_transition_at_unix": time.time(),
                "phases": [{"name": name, "started": start} for name, start in self.stack],
                "seconds": self.totals,
                "sft_updates": self.sft_updates,
                "grpo_updates": self.grpo_updates,
                "first_grpo_started": self.first_grpo_started,
            },
        )

    def record_sft_update(self, updates: int) -> None:
        self.sft_updates = updates
        self.publish()

    @contextmanager
    def phase(self, name: str, synchronize=None):
        start = time.monotonic()
        self.stack.append((name, start))
        self.publish()
        print(f"[power-pcb] start {name}", flush=True)
        try:
            yield
            if synchronize is not None:
                synchronize()
        except BaseException as exc:
            # Leave the failing phase visible to the supervisor.
            self.publish(status="failed", error_type=type(exc).__name__)
            raise
        else:
            elapsed = time.monotonic() - start
            self.totals[name] = self.totals.get(name, 0.0) + elapsed
            self.stack.pop()
            self.publish()
            print(f"[power-pcb] end {name}: {elapsed:.2f}s", flush=True)

    def observe_grpo(self, trainer) -> None:
        import torch
        from transformers import TrainerCallback

        def wrap(owner, method: str, phase: str, sync=True) -> None:
            original = getattr(owner, method)

            @wraps(original)
            def observed(*args, **kwargs):
                with self.phase(phase, torch.cuda.synchronize if sync else None):
                    return original(*args, **kwargs)

            setattr(owner, method, observed)

        wrap(trainer, "_generate", "grpo_regeneration")
        wrap(trainer, "_calculate_rewards", "grpo_scoring", sync=False)
        wrap(trainer, "compute_loss", "grpo_forward")
        wrap(trainer.accelerator, "backward", "grpo_backward")

        trace = self
        accelerator = trainer.accelerator

        class OptimizerObserver(TrainerCallback):
            update = None
            nonzero_lr = False

            def on_pre_optimizer_step(self, args, state, control, **kwargs):
                self.nonzero_lr = any(group["lr"] > 0 for group in kwargs["optimizer"].param_groups)
                self.update = trace.phase("grpo_optimizer", torch.cuda.synchronize)
                self.update.__enter__()

            def on_optimizer_step(self, args, state, control, **kwargs):
                self.update.__exit__(None, None, None)
                if self.nonzero_lr and not accelerator.optimizer_step_was_skipped:
                    trace.grpo_updates += 1
                trace.publish()

        trainer.add_callback(OptimizerObserver())
