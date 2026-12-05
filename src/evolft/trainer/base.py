"""Shared trainer interface and rollout helpers."""

from __future__ import annotations

import inspect
import math
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from evolft.types import Problem, RolloutRecord, RunConfig, TaskSpec


def _extract_completion_text(completion: Any) -> str:
    """Normalize TRL string or conversational list completions into plain text."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        parts: list[str] = []
        for item in completion:
            if isinstance(item, dict) and "content" in item:
                parts.append(str(item["content"]))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    if isinstance(completion, dict) and "content" in completion:
        return str(completion["content"])
    return str(completion)


def _filter_kwargs_for_callable(fn: Any, raw_kwargs: dict[str, Any]) -> dict[str, Any]:
    sig = inspect.signature(fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return dict(raw_kwargs)
    accepted = set(sig.parameters.keys())
    return {k: v for k, v in raw_kwargs.items() if k in accepted}


def _to_token_id_list(raw_ids: Any) -> list[int]:
    """Normalize tokenizer output (`list[int]`, `list[list[int]]`, or Tensor) into `list[int]`."""
    if hasattr(raw_ids, "tolist"):
        raw_ids = raw_ids.tolist()
    if isinstance(raw_ids, list) and raw_ids and isinstance(raw_ids[0], list):
        return [int(x) for x in raw_ids[0]]
    return [int(x) for x in raw_ids]


def _extract_sft_pairs(golden_examples: list[Any]) -> list[tuple[str, str]]:
    """Extract non-empty (prompt, completion) pairs from verified examples."""
    valid: list[tuple[str, str]] = []
    for item in golden_examples:
        if item is None:
            continue
        prompt = ""
        completion = ""
        if hasattr(item, "problem") and hasattr(item, "completion"):
            prob = getattr(item, "problem", None)
            prompt = str(getattr(prob, "prompt", "") or "")
            completion = str(getattr(item, "completion", "") or "")
        elif isinstance(item, RolloutRecord) or (
            hasattr(item, "prompt") and hasattr(item, "completion")
        ):
            if not bool(getattr(item, "passed", True)):
                continue
            prompt = str(getattr(item, "prompt", "") or "")
            completion = str(getattr(item, "completion", "") or "")
        elif isinstance(item, dict):
            if not bool(item.get("passed", True)):
                continue
            if isinstance(item.get("problem"), dict):
                prompt = str(item["problem"].get("prompt", "") or "")
            else:
                prompt = str(item.get("prompt", "") or "")
            completion = str(item.get("completion", "") or "")

        if prompt.strip() and completion.strip():
            valid.append((prompt, completion))
    return valid


def filter_informative_rollouts(
    problems: list[Problem],
    rollouts: list[RolloutRecord],
    min_reward_std: float = 1e-4,
) -> tuple[list[Problem], list[RolloutRecord], dict[str, int]]:
    """DAPO-style dynamic zero-variance filtering over grouped problem rollouts."""
    by_pid: dict[str, list[RolloutRecord]] = {}
    for rec in rollouts:
        by_pid.setdefault(rec.problem_id, []).append(rec)

    informative_problems: list[Problem] = []
    informative_ids: set[str] = set()
    all_passed = 0
    all_failed = 0

    for prob in problems:
        group = by_pid.get(prob.id, [])
        if group:
            if all(r.passed for r in group):
                all_passed += 1
            elif not any(r.passed for r in group):
                all_failed += 1

        if len(group) >= 2:
            scores = [float(r.score) for r in group]
            mean_s = sum(scores) / len(scores)
            var = sum((s - mean_s) ** 2 for s in scores) / len(scores)
            std = math.sqrt(var)
            mixed_pass = any(r.passed for r in group) and not all(r.passed for r in group)
            if std > min_reward_std or mixed_pass:
                informative_problems.append(prob)
                informative_ids.add(prob.id)

    filtered_rollouts = [r for r in rollouts if r.problem_id in informative_ids]
    zero_var_filtered = len(problems) - len(informative_problems)
    stats = {
        "total_problems": len(problems),
        "informative_problems": len(informative_problems),
        "zero_var_filtered": zero_var_filtered,
        "all_passed": all_passed,
        "all_failed": all_failed,
    }
    return informative_problems, filtered_rollouts, stats


def compute_rollback_schedule(
    config: RunConfig,
    rollback_streak: int = 0,
) -> tuple[float, float, float, float]:
    """Compute rollback-adaptive (effective_lr, effective_kl_beta, lr_scale, kl_scale)."""
    clamped = min(max(0, int(rollback_streak)), 3)
    lr_scale = 0.65**clamped
    kl_scale = 1.4**clamped
    effective_lr = float(config.learning_rate) * lr_scale
    effective_kl_beta = float(config.kl_beta) * kl_scale
    return effective_lr, effective_kl_beta, lr_scale, kl_scale


class RolloutTracker:
    """Records per-completion evaluation outcomes inside GRPO/DPO rollouts."""

    def __init__(self) -> None:
        self.records: list[RolloutRecord] = []

    def add(self, record: RolloutRecord) -> None:
        self.records.append(record)

    def summary(self) -> dict[str, float]:
        if not self.records:
            return {"mean_reward": 0.0, "pass_rate": 0.0, "num_rollouts": 0}
        mean_r = sum(r.score for r in self.records) / len(self.records)
        pass_r = sum(1 for r in self.records if r.passed) / len(self.records)
        return {
            "mean_reward": round(mean_r, 4),
            "pass_rate": round(pass_r, 4),
            "num_rollouts": float(len(self.records)),
        }


class BaseTrainer(ABC):
    """Abstract base class for Champion/Challenger fine-tuning backends."""

    @abstractmethod
    def load_or_init(self, champion_adapter_path: str | None = None) -> None:
        ...

    @abstractmethod
    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 512,
        temperature: float = 0.0,
    ) -> str:
        ...

    def generate_batch(
        self,
        batch_messages: list[list[dict[str, str]]],
        max_new_tokens: int = 512,
        temperature: float = 0.0,
    ) -> list[str]:
        return [
            self.generate(m, max_new_tokens=max_new_tokens, temperature=temperature)
            for m in batch_messages
        ]

    @abstractmethod
    def snapshot_champion(self) -> Any:
        ...

    @abstractmethod
    def restore_champion(self, snapshot: Any) -> None:
        ...

    def blend_adapters(
        self,
        champion_snapshot: Any,
        challenger_snapshot: Any,
        alpha: float,
    ) -> None:
        if isinstance(champion_snapshot, (int, float)) and isinstance(
            challenger_snapshot, (int, float)
        ):
            blended = (1.0 - float(alpha)) * float(champion_snapshot) + float(alpha) * float(
                challenger_snapshot
            )
            self.restore_champion(blended)
        elif float(alpha) >= 0.5:
            self.restore_champion(challenger_snapshot)
        else:
            self.restore_champion(champion_snapshot)

    def train_sft_bridge(
        self,
        task: TaskSpec,
        golden_examples: list[Any],
        max_steps: int = 4,
        learning_rate: float | None = None,
    ) -> int:
        del task, golden_examples, max_steps, learning_rate
        return 0

    @abstractmethod
    def train_generation(
        self,
        task: TaskSpec,
        problems: list[Problem],
        generation: int,
        output_adapter_dir: Path,
        *,
        precollected_rollouts: list[RolloutRecord] | None = None,
        sft_examples: list[Any] | None = None,
        rollback_streak: int = 0,
        system_prompt_override: str | None = None,
    ) -> tuple[list[RolloutRecord], dict[str, float]]:
        ...

    @abstractmethod
    def save_adapter(self, path: Path) -> None:
        ...
