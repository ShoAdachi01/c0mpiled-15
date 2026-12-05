"""Step 3: Two-Tier Non-Regression Eval Gate + LoRA Interpolation Soup."""

from __future__ import annotations

from typing import Any

from evolft.trainer import BaseTrainer
from evolft.types import EvalGateDecision, Problem, RunConfig, TaskSpec, VerifyResult


class EvalGate:
    """Prevents catastrophic forgetting via two-tier holdout gating, anchor protection, and LoRA Soup."""

    def split_dev_and_audit(
        self,
        task: TaskSpec,
        holdout_limit: int | None = None,
    ) -> tuple[list[Problem], list[Problem]]:
        """Split holdout into Tier-1 Dev Gate and Tier-2 Audit Bench."""
        full_holdout = task.get_holdout()
        audit_fn = getattr(task, "get_audit_holdout", None) or getattr(task, "get_audit", None)
        if callable(audit_fn):
            dev = (
                list(full_holdout[:holdout_limit])
                if (holdout_limit is not None and holdout_limit > 0)
                else list(full_holdout)
            )
            audit = list(audit_fn())
            return dev, audit

        if holdout_limit is not None and holdout_limit > 0:
            dev = list(full_holdout[:holdout_limit])
            audit = list(full_holdout[holdout_limit : holdout_limit + 4])
            return dev, audit

        if len(full_holdout) >= 8:
            n_dev = max(1, (len(full_holdout) * 3) // 4)
            return list(full_holdout[:n_dev]), list(full_holdout[n_dev:])

        return list(full_holdout), []

    def evaluate_problems(
        self,
        task: TaskSpec,
        trainer: BaseTrainer,
        problems: list[Problem],
        max_new_tokens: int = 512,
    ) -> tuple[float, float, list[VerifyResult], set[str], dict[str, float]]:
        """Evaluate specific problem subset, returning scores, passed IDs, and anti-collapse health."""
        if not problems:
            return 0.0, 0.0, [], set(), {"avg_len": 0.0, "unique_ratio": 1.0}

        batch_messages = [
            [
                {"role": "system", "content": task.system_prompt},
                {"role": "user", "content": prob.prompt},
            ]
            for prob in problems
        ]

        batch_fn = getattr(trainer, "generate_batch", None)
        if callable(batch_fn):
            completions = batch_fn(
                batch_messages,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
            )
        else:
            completions = [
                trainer.generate(
                    msgs,
                    max_new_tokens=max_new_tokens,
                    temperature=0.0,
                )
                for msgs in batch_messages
            ]

        results: list[VerifyResult] = []
        passed_problem_ids: set[str] = set()
        for prob, completion in zip(problems, completions):
            res = task.verify(prob.prompt, completion, prob.metadata)
            results.append(res)
            if res.passed:
                passed_problem_ids.add(prob.id)

        mean_score = round(sum(r.score for r in results) / len(results), 4)
        pass_rate = round(sum(1 for r in results if r.passed) / len(results), 4)

        stripped = [c.strip() for c in completions]
        avg_len = round(sum(len(s) for s in stripped) / len(stripped), 2)
        unique_ratio = round(len(set(stripped)) / len(stripped), 4)
        health = {
            "avg_len": float(avg_len),
            "unique_ratio": float(unique_ratio),
        }
        return mean_score, pass_rate, results, passed_problem_ids, health

    def evaluate(
        self,
        task: TaskSpec,
        trainer: BaseTrainer,
        holdout_limit: int | None = None,
        max_new_tokens: int = 512,
    ) -> tuple[float, float, list[VerifyResult]]:
        holdout = task.get_holdout()
        if holdout_limit is not None and holdout_limit > 0:
            holdout = holdout[:holdout_limit]
        if not holdout:
            raise ValueError(f"TaskSpec {task.name!r} returned an empty holdout set.")

        mean_score, pass_rate, results, _, _ = self.evaluate_problems(
            task,
            trainer,
            holdout,
            max_new_tokens=max_new_tokens,
        )
        return mean_score, pass_rate, results

    @staticmethod
    def should_promote(
        challenger_score: float,
        champion_score: float,
        min_delta: float = 0.0,
    ) -> bool:
        return challenger_score > (champion_score + min_delta)

    def gate_with_interpolation(
        self,
        task: TaskSpec,
        trainer: BaseTrainer,
        champion_snapshot: Any,
        challenger_snapshot: Any,
        champion_score: float,
        champion_pass_rate: float,
        anchor_passed_ids: set[str],
        config: RunConfig,
        run_audit: bool = False,
    ) -> tuple[EvalGateDecision, set[str]]:
        """Evaluate Challenger with non-regression anchor check and LoRA alpha interpolation fallback."""
        dev_problems, audit_problems = self.split_dev_and_audit(
            task, holdout_limit=config.holdout_limit
        )

        raw_alphas = list(config.interpolation_alphas) if config.interpolation_alphas else [1.0]
        alphas: list[float] = [1.0]
        for cand in raw_alphas:
            fa = float(cand)
            if 0.0 < fa <= 1.0 and all(abs(fa - existing) > 1e-6 for existing in alphas):
                alphas.append(fa)

        alpha_trials: list[dict[str, float]] = []
        raw_score = 0.0
        raw_pass = 0.0
        raw_anchor_regressions = 0
        raw_fail_reason = "rejected"
        anchor_total = len(anchor_passed_ids)

        for idx, alpha in enumerate(alphas):
            if idx > 0 or abs(alpha - 1.0) > 1e-6:
                trainer.blend_adapters(champion_snapshot, challenger_snapshot, alpha)

            score, pass_rate, _, passed_ids, health = self.evaluate_problems(
                task,
                trainer,
                dev_problems,
                max_new_tokens=config.max_completion_length,
            )
            anchor_regressions = len(anchor_passed_ids - passed_ids)

            alpha_trials.append(
                {
                    "alpha": round(float(alpha), 4),
                    "score": float(score),
                    "pass_rate": float(pass_rate),
                    "anchor_regressions": float(anchor_regressions),
                    "avg_len": float(health.get("avg_len", 0.0)),
                    "unique_ratio": float(health.get("unique_ratio", 1.0)),
                }
            )

            no_collapse = health["avg_len"] >= 8 or len(dev_problems) == 0
            non_regressing = anchor_regressions <= config.max_anchor_regressions
            score_beat = score > (champion_score + config.min_promotion_delta + 1e-6)
            pareto_tie_beat = (
                config.min_promotion_delta == 0.0
                and abs(score - champion_score) <= 1e-4
                and pass_rate > champion_pass_rate + 1e-6
            )

            if idx == 0:
                raw_score = score
                raw_pass = pass_rate
                raw_anchor_regressions = anchor_regressions
                if not no_collapse:
                    raw_fail_reason = "output_collapse"
                elif not non_regressing:
                    raw_fail_reason = (
                        f"anchor_regression({anchor_regressions}>{config.max_anchor_regressions})"
                    )
                else:
                    raw_fail_reason = (
                        f"insufficient_gain({score:.4f}<="
                        f"{champion_score + config.min_promotion_delta:.4f})"
                    )

            if no_collapse and non_regressing and (score_beat or pareto_tie_beat):
                if alpha < 1.0 - 1e-6:
                    promo_reason = (
                        f"promoted_interpolated(alpha={alpha:g})"
                        if score_beat
                        else f"promoted_pareto_interpolated(alpha={alpha:g})"
                    )
                else:
                    promo_reason = "promoted_direct" if score_beat else "promoted_pareto_tiebreak"

                audit_score: float | None = None
                audit_pass_rate: float | None = None
                if run_audit and audit_problems:
                    audit_score, audit_pass_rate, _, _, _ = self.evaluate_problems(
                        task,
                        trainer,
                        audit_problems,
                        max_new_tokens=config.max_completion_length,
                    )

                new_anchor_ids = set(anchor_passed_ids) | set(passed_ids)
                decision = EvalGateDecision(
                    promoted=True,
                    selected_alpha=float(alpha),
                    challenger_score=float(raw_score),
                    challenger_pass_rate=float(raw_pass),
                    effective_score=float(score),
                    effective_pass_rate=float(pass_rate),
                    anchor_regressions=int(anchor_regressions),
                    anchor_total=int(anchor_total),
                    audit_score=audit_score,
                    audit_pass_rate=audit_pass_rate,
                    reason=promo_reason,
                    alpha_trials=alpha_trials,
                )
                return decision, new_anchor_ids

        trainer.restore_champion(champion_snapshot)
        audit_score_rb: float | None = None
        audit_pass_rb: float | None = None
        if run_audit and audit_problems:
            audit_score_rb, audit_pass_rb, _, _, _ = self.evaluate_problems(
                task,
                trainer,
                audit_problems,
                max_new_tokens=config.max_completion_length,
            )

        decision = EvalGateDecision(
            promoted=False,
            selected_alpha=0.0,
            challenger_score=float(raw_score),
            challenger_pass_rate=float(raw_pass),
            effective_score=float(champion_score),
            effective_pass_rate=float(champion_pass_rate),
            anchor_regressions=int(raw_anchor_regressions),
            anchor_total=int(anchor_total),
            audit_score=audit_score_rb,
            audit_pass_rate=audit_pass_rb,
            reason=raw_fail_reason,
            alpha_trials=alpha_trials,
        )
        return decision, set(anchor_passed_ids)
