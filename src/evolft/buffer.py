"""Verified training data and recent outcomes carried over across exploration cycles."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any

from evolft.types import Problem, RolloutRecord


def _content_key(*values: Any) -> str:
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def _normalize_completion(completion: str) -> str:
    try:
        return json.dumps(json.loads(completion), ensure_ascii=False, sort_keys=True)
    except json.JSONDecodeError:
        return completion.strip()


@dataclass
class TrainingBuffer:
    sft_pool: dict[str, RolloutRecord] = field(default_factory=dict)
    grpo_pool: dict[str, tuple[Problem, list[RolloutRecord]]] = field(default_factory=dict)
    recent_outcomes: list[dict[str, Any]] = field(default_factory=list)
    last_consumed_cycle: int = 0
    explore_progress: dict[str, int] = field(default_factory=dict)

    @property
    def failure_log(self) -> dict[str, Any]:
        counts: Counter[str] = Counter()
        unsolved = []
        for outcome in self.recent_outcomes:
            counts.update(outcome["failure_reasons"])
            if not outcome["frontier_passed"] and not outcome["local_pass_rate"]:
                unsolved.append(
                    {
                        "problem_id": outcome["problem_id"],
                        "prompt": outcome["prompt"],
                        "failure_reasons": outcome["failure_reasons"],
                    }
                )
        return {"reason_counts": dict(counts), "unsolved_problems": unsolved}

    @property
    def solved_summary(self) -> list[dict[str, Any]]:
        return [
            {key: value for key, value in outcome.items() if key not in ("prompt", "failure_reasons")}
            for outcome in self.recent_outcomes
        ]

    def add_outcome(
        self,
        problem: Problem,
        local: list[RolloutRecord],
        frontier: RolloutRecord,
        *,
        sft_score_margin: float = 0.15,
        enable_sft: bool = True,
        dropped: bool = False,
    ) -> None:
        pass_rate = sum(row.passed for row in local) / len(local) if local else 0.0
        best_score = max((row.score for row in local), default=0.0)
        self.recent_outcomes.append(
            {
                "problem_id": problem.id,
                "prompt": problem.prompt,
                "local_pass_rate": pass_rate,
                "local_best_score": best_score,
                "frontier_passed": frontier.passed,
                "frontier_score": frontier.score,
                "failure_reasons": dict(
                    Counter(row.reason for row in [*local, frontier] if not row.passed and row.reason)
                ),
            }
        )
        del self.recent_outcomes[:-32]

        if dropped:
            return
        score_range = best_score - min((row.score for row in local), default=0.0)
        if len(local) >= 2 and (
            0 < pass_rate < 1 or score_range >= 0.05 or math.isclose(score_range, 0.05, rel_tol=0, abs_tol=1e-12)
        ):
            key = _content_key(problem.prompt, problem.metadata)
            self.grpo_pool[key] = (problem, local)
        target_score = best_score + sft_score_margin
        frontier_gain = frontier.score >= target_score or math.isclose(
            frontier.score,
            target_score,
            rel_tol=0,
            abs_tol=1e-12,
        )
        if enable_sft and frontier.passed and frontier.completion.strip() and (pass_rate == 0 or frontier_gain):
            # Keep existing keys valid for checkpoint consumption after resuming an older run.
            key = next(
                (key for key, row in self.sft_pool.items() if row.problem_id == problem.id),
                _content_key(problem.id),
            )
            previous = self.sft_pool.get(key)
            if previous is None or frontier.score > previous.score:
                self.sft_pool[key] = replace(
                    frontier,
                    completion=_normalize_completion(frontier.completion),
                )

    def should_trigger_ft(self, min_grpo_problems: int, min_sft_examples: int | None) -> bool:
        return len(self.grpo_pool) >= min_grpo_problems or (
            min_sft_examples is not None and len(self.sft_pool) >= min_sft_examples
        )

    def select_for_ft(
        self,
        max_grpo_problems: int,
        max_sft_examples: int,
    ) -> tuple[list[str], list[str]]:
        return list(self.grpo_pool)[:max_grpo_problems], list(self.sft_pool)[:max_sft_examples]

    def consume_for_ft(self, cycle: int, grpo_keys: list[str], sft_keys: list[str]) -> None:
        if cycle <= self.last_consumed_cycle:
            return
        for key in grpo_keys:
            self.grpo_pool.pop(key, None)
        for key in sft_keys:
            self.sft_pool.pop(key, None)
        self.last_consumed_cycle = cycle

    def to_dict(self) -> dict[str, Any]:
        return {
            "sft_pool": {key: row.to_dict() for key, row in self.sft_pool.items()},
            "grpo_pool": {
                key: {"problem": problem.to_dict(), "rollouts": [row.to_dict() for row in rows]}
                for key, (problem, rows) in self.grpo_pool.items()
            },
            "failure_log": self.failure_log,
            "recent_outcomes": self.recent_outcomes,
            "last_consumed_cycle": self.last_consumed_cycle,
            "explore_progress": self.explore_progress,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainingBuffer:
        best_by_problem: dict[str, tuple[str, RolloutRecord]] = {}
        for key, entry in data.get("sft_pool", {}).items():
            row = RolloutRecord.from_dict(entry)
            previous = best_by_problem.get(row.problem_id)
            if previous is None or row.score > previous[1].score:
                best_by_problem[row.problem_id] = (key, row)
        return cls(
            sft_pool={
                key: replace(row, completion=_normalize_completion(row.completion))
                for key, row in best_by_problem.values()
            },
            grpo_pool={
                key: (
                    Problem.from_dict(entry["problem"]),
                    [RolloutRecord.from_dict(row) for row in entry["rollouts"]],
                )
                for key, entry in data.get("grpo_pool", {}).items()
            },
            recent_outcomes=data.get("recent_outcomes", []),
            last_consumed_cycle=data.get("last_consumed_cycle", 0),
            explore_progress=data.get("explore_progress", {}),
        )
