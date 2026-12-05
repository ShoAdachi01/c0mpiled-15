"""Fast deterministic CPU trainer for tests, dry runs, and local UI demos."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from evolft.trainer.base import (
    BaseTrainer,
    RolloutTracker,
    _extract_sft_pairs,
    compute_rollback_schedule,
    filter_informative_rollouts,
)
from evolft.types import Problem, RolloutRecord, RunConfig, TaskSpec


class MockTrainer(BaseTrainer):
    """Fast deterministic CPU trainer for tests, dry runs, and local UI demos."""

    def __init__(
        self,
        config: RunConfig,
        initial_skill: float = 0.35,
        step_deltas: list[float] | None = None,
    ) -> None:
        self.config = config
        self.skill = float(initial_skill)
        self._step_deltas = list(step_deltas) if step_deltas is not None else []
        self._step_cursor = 0
        self._task_hint: TaskSpec | None = None
        self._sample_nonce = 0
        self.last_sft_examples: int = 0
        self.last_effective_lr: float = float(config.learning_rate)
        self.last_effective_kl_beta: float = float(config.kl_beta)

    def bind_task(self, task: TaskSpec) -> None:
        """Bind active TaskSpec so MockTrainer can synthesize valid domain answers."""
        self._task_hint = task

    def load_or_init(self, champion_adapter_path: str | None = None) -> None:
        if champion_adapter_path:
            adapter_file = Path(champion_adapter_path) / "mock_adapter.json"
            if adapter_file.exists():
                payload = json.loads(adapter_file.read_text(encoding="utf-8"))
                self.skill = float(payload.get("skill", self.skill))

    def snapshot_champion(self) -> float:
        return self.skill

    def restore_champion(self, snapshot: float) -> None:
        self.skill = float(snapshot)

    def blend_adapters(
        self,
        champion_snapshot: Any,
        challenger_snapshot: Any,
        alpha: float,
    ) -> None:
        self.skill = float(
            (1.0 - alpha) * float(champion_snapshot) + alpha * float(challenger_snapshot)
        )

    def train_sft_bridge(
        self,
        task: TaskSpec,
        golden_examples: list[Any],
        max_steps: int = 4,
        learning_rate: float | None = None,
    ) -> int:
        del task, max_steps, learning_rate
        valid = _extract_sft_pairs(golden_examples)
        self.last_sft_examples = len(valid)
        if valid and not self._step_deltas:
            self.skill = min(1.0, self.skill + 0.02 * min(2, len(valid)))
        return len(valid)

    def save_adapter(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        (path / "mock_adapter.json").write_text(
            json.dumps({"skill": round(self.skill, 4)}, indent=2) + "\n",
            encoding="utf-8",
        )

    def _deterministic_pass_prob(self, key_text: str, temperature: float) -> float:
        digest = sum((idx + 1) * ord(ch) for idx, ch in enumerate(key_text[:160]))
        difficulty = ((digest % 100) / 100.0) * 0.65 + 0.15  # in [0.15, 0.80)
        if temperature > 0.0:
            jitter = ((digest % 17) - 8) * 0.02
            return max(0.0, min(1.0, self.skill - difficulty + 0.35 + jitter))
        return max(0.0, min(1.0, self.skill - difficulty + 0.35))

    def _synthesize_completion(self, prompt_text: str, correct: bool, metadata: dict[str, Any] | None = None) -> str:
        """Ask the bound task for a right or wrong answer; tasks opt in with `mock_completion`."""
        hook = getattr(self._task_hint, "mock_completion", None)
        if callable(hook):
            completion = hook(prompt_text, metadata, correct)
            if completion is not None:
                return completion
        return "<reasoning>Simulated output.</reasoning>\n<json>{}</json>"

    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 512,
        temperature: float = 0.0,
    ) -> str:
        del max_new_tokens
        user_content = ""
        sys_content = ""
        for msg in messages:
            role = msg.get("role")
            if role == "user":
                user_content = msg.get("content", "")
            elif role == "system":
                sys_content = msg.get("content", "")

        if temperature > 0.0:
            self._sample_nonce += 1
            sys_hash = sum(ord(ch) for ch in sys_content[-120:])
            slot = (self._sample_nonce + sys_hash) % 4
            prob_pass = self._deterministic_pass_prob(user_content, temperature=temperature)
            threshold = 0.28 + (slot / 3.0) * 0.44
            correct = prob_pass >= threshold
        else:
            prob_pass = self._deterministic_pass_prob(user_content, temperature=0.0)
            correct = prob_pass >= 0.48
        return self._synthesize_completion(user_content, correct=correct)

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
        del generation, system_prompt_override
        self._task_hint = task

        effective_lr, effective_kl_beta, lr_scale, kl_scale = compute_rollback_schedule(
            self.config, rollback_streak
        )
        self.last_effective_lr = effective_lr
        self.last_effective_kl_beta = effective_kl_beta

        sft_used = 0
        if self.config.enable_sft_bridge and sft_examples:
            sft_used = self.train_sft_bridge(
                task,
                sft_examples,
                learning_rate=effective_lr * 0.8,
            )
        else:
            self.last_sft_examples = 0

        tracker = RolloutTracker()
        if precollected_rollouts is not None:
            for rec in precollected_rollouts:
                tracker.add(rec)
        else:
            k = max(2, int(self.config.num_generations))
            for prob in problems:
                for g_idx in range(k):
                    prob_pass = self._deterministic_pass_prob(
                        f"{prob.id}:{prob.prompt}", temperature=0.8
                    )
                    # Mix successes & failures proportionally across K rollouts
                    threshold = 0.25 + (g_idx / max(1, k - 1)) * 0.5
                    correct = prob_pass >= threshold
                    comp = self._synthesize_completion(
                        prob.prompt, correct=correct, metadata=prob.metadata
                    )
                    res = task.verify(prob.prompt, comp, prob.metadata)
                    tracker.add(
                        RolloutRecord(
                            problem_id=prob.id,
                            genome_id=prob.genome_id,
                            score=res.score,
                            passed=res.passed,
                            reason=res.reason,
                            prompt=prob.prompt,
                            completion=comp,
                        )
                    )

        if self._step_cursor < len(self._step_deltas):
            delta = self._step_deltas[self._step_cursor]
        else:
            delta = 0.20 * lr_scale
        self._step_cursor += 1
        self.skill = max(0.0, min(1.0, self.skill + delta))

        self.save_adapter(output_adapter_dir)
        _, _, v2_stats = filter_informative_rollouts(problems, tracker.records)
        summary = tracker.summary()
        summary.update(
            {
                "sft_bridge_examples": float(sft_used),
                "informative_problems": float(v2_stats["informative_problems"]),
                "zero_var_filtered": float(v2_stats["zero_var_filtered"]),
                "all_passed": float(v2_stats["all_passed"]),
                "all_failed": float(v2_stats["all_failed"]),
                "effective_lr": float(effective_lr),
                "effective_kl_beta": float(effective_kl_beta),
                "lr_scale": round(float(lr_scale), 6),
                "kl_scale": round(float(kl_scale), 6),
            }
        )
        result_records = (
            list(precollected_rollouts)
            if precollected_rollouts is not None
            else tracker.records
        )
        return result_records, summary
