"""Unit tests for Continuous-FT v2 Trainer, Zero-Variance Filtering, LoRA Soup, and Two-Tier Eval Gate."""

from __future__ import annotations

from pathlib import Path
import sys
import types
from typing import Any

import pytest

from evolft.evaluator import EvalGate
from evolft.tasks.json_extract import JsonExtractTask
from evolft.trainer import (
    BaseTrainer,
    MockTrainer,
    UnslothGRPOTrainer,
    compute_rollback_schedule,
    filter_informative_rollouts,
)
from evolft.types import Problem, RolloutRecord, RunConfig, TaskSpec, VerifyResult


class _ToyOutcomeTask:
    """Deterministic toy TaskSpec mapping completion tokens directly to VerifyResult."""

    name = "toy_gate"
    description = "Toy task for testing non-regression gating, Pareto tie-breaks, and LoRA soup."
    system_prompt = "Emit exact verification payload."

    def __init__(
        self,
        dev_problems: list[Problem],
        audit_problems: list[Problem] | None = None,
    ) -> None:
        self._dev = dev_problems
        self._audit = audit_problems

    def get_seeds(self) -> list[Problem]:
        return list(self._dev)

    def get_holdout(self) -> list[Problem]:
        return list(self._dev)

    def get_audit_holdout(self) -> list[Problem]:
        return list(self._audit or [])

    def verify(self, prompt: str, completion: str, metadata: dict[str, Any]) -> VerifyResult:
        del prompt, metadata
        # Format: "PAYLOAD|<passed:0|1>|<score:float>|<padding>" or short collapsed text
        if not completion.startswith("PAYLOAD|"):
            return VerifyResult(passed=False, score=0.40, reason="collapsed")
        parts = completion.split("|")
        passed = parts[1] == "1"
        score = float(parts[2])
        return VerifyResult(
            passed=passed,
            score=score,
            reason="passed" if passed else "partial",
        )


class _ToyAlphaTrainer(BaseTrainer):
    """Toy BaseTrainer parameterized by continuous weight in [0.0, 1.0] for LoRA interpolation tests."""

    def __init__(
        self,
        outcomes_by_alpha: dict[float, dict[str, str]],
        initial_weight: float = 1.0,
    ) -> None:
        self.outcomes_by_alpha = outcomes_by_alpha
        self.weight = float(initial_weight)
        self.blend_calls: list[float] = []
        self.batch_calls: int = 0

    def load_or_init(self, champion_adapter_path: str | None = None) -> None:
        del champion_adapter_path

    def snapshot_champion(self) -> float:
        return self.weight

    def restore_champion(self, snapshot: float) -> None:
        self.weight = float(snapshot)

    def blend_adapters(
        self,
        champion_snapshot: float,
        challenger_snapshot: float,
        alpha: float,
    ) -> None:
        self.weight = round(
            (1.0 - float(alpha)) * float(champion_snapshot)
            + float(alpha) * float(challenger_snapshot),
            4,
        )
        self.blend_calls.append(self.weight)

    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 512,
        temperature: float = 0.0,
    ) -> str:
        del max_new_tokens, temperature
        prob_id = messages[-1]["content"]
        nearest = min(self.outcomes_by_alpha.keys(), key=lambda k: abs(k - self.weight))
        return self.outcomes_by_alpha[nearest][prob_id]

    def generate_batch(
        self,
        batch_messages: list[list[dict[str, str]]],
        max_new_tokens: int = 512,
        temperature: float = 0.0,
    ) -> list[str]:
        self.batch_calls += 1
        return super().generate_batch(
            batch_messages, max_new_tokens=max_new_tokens, temperature=temperature
        )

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
        del task, problems, generation, output_adapter_dir, sft_examples
        del rollback_streak, system_prompt_override
        return list(precollected_rollouts or []), {"mean_reward": 0.0, "pass_rate": 0.0}

    def save_adapter(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)


def test_filter_informative_rollouts_dapo_zero_variance() -> None:
    problems = [
        Problem(id="p_all_pass", prompt="Easy problem"),
        Problem(id="p_all_fail", prompt="Impossible problem"),
        Problem(id="p_mixed", prompt="Frontier medium problem"),
        Problem(id="p_partial_var", prompt="Partial reward variance problem"),
        Problem(id="p_single", prompt="Single rollout problem"),
    ]
    rollouts = [
        # p_all_pass: 4/4 passed with identical 1.0 score -> zero variance -> filtered
        *[
            RolloutRecord(problem_id="p_all_pass", genome_id="g1", score=1.0, passed=True)
            for _ in range(4)
        ],
        # p_all_fail: 0/4 passed with identical 0.0 score -> zero variance -> filtered
        *[
            RolloutRecord(problem_id="p_all_fail", genome_id="g1", score=0.0, passed=False)
            for _ in range(4)
        ],
        # p_mixed: 2 passed, 2 failed -> informative!
        RolloutRecord(problem_id="p_mixed", genome_id="g2", score=1.0, passed=True),
        RolloutRecord(problem_id="p_mixed", genome_id="g2", score=0.2, passed=False),
        RolloutRecord(problem_id="p_mixed", genome_id="g2", score=1.0, passed=True),
        RolloutRecord(problem_id="p_mixed", genome_id="g2", score=0.3, passed=False),
        # p_partial_var: 0 passed, but positive score variance -> informative!
        RolloutRecord(problem_id="p_partial_var", genome_id="g3", score=0.10, passed=False),
        RolloutRecord(problem_id="p_partial_var", genome_id="g3", score=0.45, passed=False),
        RolloutRecord(problem_id="p_partial_var", genome_id="g3", score=0.75, passed=False),
        # p_single: only 1 rollout -> cannot form group comparison -> filtered
        RolloutRecord(problem_id="p_single", genome_id="g4", score=1.0, passed=True),
    ]

    inf_probs, inf_rollouts, stats = filter_informative_rollouts(problems, rollouts)

    assert [p.id for p in inf_probs] == ["p_mixed", "p_partial_var"]
    assert all(r.problem_id in {"p_mixed", "p_partial_var"} for r in inf_rollouts)
    assert len(inf_rollouts) == 7
    assert stats == {
        "total_problems": 5,
        "informative_problems": 2,
        "zero_var_filtered": 3,
        "all_passed": 2,  # p_all_pass + p_single
        "all_failed": 2,  # p_all_fail + p_partial_var
    }


def test_lora_interpolation_rescues_overshooting_challenger() -> None:
    dev = [Problem(id=f"d{i}", prompt=f"d{i}") for i in (1, 2, 3, 4)]
    audit = [Problem(id="a1", prompt="a1"), Problem(id="a2", prompt="a2")]
    task = _ToyOutcomeTask(dev_problems=dev, audit_problems=audit)

    # Champion (0.0): solves d1, d2 -> score=0.50, pass_rate=0.50, anchors={"d1", "d2"}
    # Challenger (1.0): overshoots! Solves d2, d3, d4 (score=0.75) BUT drops anchor d1!
    # Interpolated alpha=0.5 (weight=0.5): keeps d1, d2 AND solves d3 -> score=0.75, 0 regressions!
    outcomes = {
        0.0: {
            "d1": "PAYLOAD|1|1.0|champion_ok",
            "d2": "PAYLOAD|1|1.0|champion_ok",
            "d3": "PAYLOAD|0|0.0|champion_miss",
            "d4": "PAYLOAD|0|0.0|champion_miss",
            "a1": "PAYLOAD|1|1.0|audit_ok",
            "a2": "PAYLOAD|0|0.0|audit_miss",
        },
        1.0: {
            "d1": "PAYLOAD|0|0.0|overshoot_broke_d1",
            "d2": "PAYLOAD|1|1.0|challenger_ok",
            "d3": "PAYLOAD|1|1.0|challenger_ok",
            "d4": "PAYLOAD|1|1.0|challenger_ok",
            "a1": "PAYLOAD|1|1.0|audit_ok",
            "a2": "PAYLOAD|1|1.0|audit_ok",
        },
        0.5: {
            "d1": "PAYLOAD|1|1.0|blended_preserved",
            "d2": "PAYLOAD|1|1.0|blended_preserved",
            "d3": "PAYLOAD|1|1.0|blended_gain",
            "d4": "PAYLOAD|0|0.0|blended_miss",
            "a1": "PAYLOAD|1|1.0|audit_ok",
            "a2": "PAYLOAD|1|0.9|audit_ok",
        },
    }

    trainer = _ToyAlphaTrainer(outcomes_by_alpha=outcomes, initial_weight=1.0)
    gate = EvalGate()
    cfg = RunConfig(
        interpolation_alphas=[1.0, 0.5, 0.25],
        max_anchor_regressions=0,
        min_promotion_delta=0.0,
    )

    decision, new_anchors = gate.gate_with_interpolation(
        task=task,
        trainer=trainer,
        champion_snapshot=0.0,
        challenger_snapshot=1.0,
        champion_score=0.50,
        champion_pass_rate=0.50,
        anchor_passed_ids={"d1", "d2"},
        config=cfg,
        run_audit=True,
    )

    assert decision.promoted is True
    assert decision.selected_alpha == pytest.approx(0.5)
    assert decision.challenger_score == pytest.approx(0.75)
    assert decision.effective_score == pytest.approx(0.75)
    assert decision.effective_pass_rate == pytest.approx(0.75)
    assert decision.anchor_regressions == 0
    assert decision.audit_score == pytest.approx(0.95)
    assert decision.audit_pass_rate == pytest.approx(1.0)
    assert len(decision.alpha_trials) == 2  # Stopped right after alpha=0.5 succeeded!
    assert trainer.weight == pytest.approx(0.5)  # Live model holds winning 0.5 LoRA blend!
    assert new_anchors == {"d1", "d2", "d3"}
    assert trainer.batch_calls >= 2


def test_pareto_tie_break_promotion() -> None:
    dev = [Problem(id="d1", prompt="d1"), Problem(id="d2", prompt="d2")]
    task = _ToyOutcomeTask(dev_problems=dev)

    # Champion: d1=(passed, 1.0), d2=(failed, 0.60) -> mean_score=0.80, pass_rate=0.50
    # Challenger: d1=(passed, 0.80), d2=(passed, 0.80) -> mean_score=0.80 (tie!), pass_rate=1.00 > 0.50!
    outcomes = {
        0.0: {
            "d1": "PAYLOAD|1|1.00|champ_pass",
            "d2": "PAYLOAD|0|0.60|champ_near_miss",
        },
        1.0: {
            "d1": "PAYLOAD|1|0.80|chall_pass_1",
            "d2": "PAYLOAD|1|0.80|chall_pass_2",
        },
    }
    trainer = _ToyAlphaTrainer(outcomes_by_alpha=outcomes, initial_weight=1.0)
    gate = EvalGate()
    cfg = RunConfig(min_promotion_delta=0.0, max_anchor_regressions=0)

    decision, new_anchors = gate.gate_with_interpolation(
        task=task,
        trainer=trainer,
        champion_snapshot=0.0,
        challenger_snapshot=1.0,
        champion_score=0.80,
        champion_pass_rate=0.50,
        anchor_passed_ids={"d1"},
        config=cfg,
        run_audit=False,
    )

    assert decision.promoted is True
    assert decision.selected_alpha == pytest.approx(1.0)
    assert "pareto" in decision.reason
    assert decision.effective_pass_rate == pytest.approx(1.0)
    assert new_anchors == {"d1", "d2"}


def test_anchor_regression_rejection_restores_champion() -> None:
    dev = [Problem(id="d1", prompt="d1"), Problem(id="d2", prompt="d2")]
    task = _ToyOutcomeTask(dev_problems=dev)

    # Champion: d1 passes (0.90), d2 fails (0.00) -> mean=0.45, anchors={"d1"}
    # Challenger & blends: higher partial credit on both (mean=0.70 > 0.45),
    # BUT breaks previously solved anchor d1 (passed=False)!
    regressed_map = {
        "d1": "PAYLOAD|0|0.65|broke_anchor_d1",
        "d2": "PAYLOAD|0|0.75|partial_gain_d2",
    }
    outcomes = {
        0.0: {
            "d1": "PAYLOAD|1|0.90|anchor_ok",
            "d2": "PAYLOAD|0|0.00|unsolved",
        },
        1.0: regressed_map,
        0.5: regressed_map,
        0.25: regressed_map,
    }
    trainer = _ToyAlphaTrainer(outcomes_by_alpha=outcomes, initial_weight=1.0)
    gate = EvalGate()
    cfg = RunConfig(
        interpolation_alphas=[1.0, 0.5, 0.25],
        max_anchor_regressions=0,
        min_promotion_delta=0.0,
    )

    decision, anchors_after = gate.gate_with_interpolation(
        task=task,
        trainer=trainer,
        champion_snapshot=0.0,
        challenger_snapshot=1.0,
        champion_score=0.45,
        champion_pass_rate=0.50,
        anchor_passed_ids={"d1"},
        config=cfg,
    )

    assert decision.promoted is False
    assert decision.selected_alpha == pytest.approx(0.0)
    assert decision.challenger_score == pytest.approx(0.70)
    assert decision.effective_score == pytest.approx(0.45)
    assert decision.anchor_regressions == 1
    assert "anchor_regression" in decision.reason
    assert trainer.weight == pytest.approx(0.0)  # Restored to Champion!
    assert anchors_after == {"d1"}


def test_mode_collapse_short_output_rejected() -> None:
    dev = [Problem(id="d1", prompt="d1")]
    task = _ToyOutcomeTask(dev_problems=dev)
    outcomes = {
        0.0: {"d1": "PAYLOAD|0|0.10|valid_non_collapsed"},
        1.0: {"d1": "{}"},  # avg_len == 2 < 8 -> mode collapse!
    }
    trainer = _ToyAlphaTrainer(outcomes_by_alpha=outcomes, initial_weight=1.0)
    gate = EvalGate()
    cfg = RunConfig(interpolation_alphas=[1.0], max_anchor_regressions=0)

    decision, _ = gate.gate_with_interpolation(
        task=task,
        trainer=trainer,
        champion_snapshot=0.0,
        challenger_snapshot=1.0,
        champion_score=0.10,
        champion_pass_rate=0.0,
        anchor_passed_ids=set(),
        config=cfg,
    )

    assert decision.promoted is False
    assert decision.reason == "output_collapse"
    assert trainer.weight == pytest.approx(0.0)


def test_split_dev_and_audit_and_batched_evaluate() -> None:
    task = JsonExtractTask()
    gate = EvalGate()

    dev_full, audit_full = gate.split_dev_and_audit(task, holdout_limit=None)
    assert len(dev_full) == 9
    assert len(audit_full) == 3

    dev_lim, audit_lim = gate.split_dev_and_audit(task, holdout_limit=6)
    assert len(dev_lim) == 6
    assert len(audit_lim) == 4

    cfg = RunConfig(trainer="mock")
    trainer = MockTrainer(cfg, initial_skill=0.60)
    score, pass_rate, results = gate.evaluate(task, trainer, holdout_limit=6)
    assert len(results) == 6
    assert 0.0 <= score <= 1.0
    assert 0.0 <= pass_rate <= 1.0


def test_rollback_adaptive_schedule_sft_bridge_and_mock_trainer(tmp_path: Path) -> None:
    cfg = RunConfig(learning_rate=1e-5, kl_beta=0.04, enable_sft_bridge=True)

    lr0, kl0, lr_s0, kl_s0 = compute_rollback_schedule(cfg, rollback_streak=0)
    assert lr_s0 == pytest.approx(1.0)
    assert kl_s0 == pytest.approx(1.0)
    assert lr0 == pytest.approx(1e-5)
    assert kl0 == pytest.approx(0.04)

    lr2, kl2, lr_s2, kl_s2 = compute_rollback_schedule(cfg, rollback_streak=2)
    assert lr_s2 == pytest.approx(0.65**2)
    assert kl_s2 == pytest.approx(1.4**2)
    assert lr2 == pytest.approx(1e-5 * (0.65**2))
    assert kl2 == pytest.approx(0.04 * (1.4**2))

    # Clamped at streak=3 even if rollback_streak=5
    lr5, kl5, _, _ = compute_rollback_schedule(cfg, rollback_streak=5)
    assert lr5 == pytest.approx(1e-5 * (0.65**3))
    assert kl5 == pytest.approx(0.04 * (1.4**3))

    task = JsonExtractTask()
    seeds = task.get_seeds()[:2]
    golden_items: list[Any] = [
        {
            "problem": seeds[0].to_dict(),
            "completion": "<reasoning>ok</reasoning><json>{}</json>",
        },
        RolloutRecord(
            problem_id=seeds[1].id,
            genome_id="g0",
            score=1.0,
            passed=True,
            prompt=seeds[1].prompt,
            completion="<reasoning>ok</reasoning><json>{}</json>",
        ),
        # Failed rollout & empty completion should be ignored by SFT bridge
        RolloutRecord(
            problem_id=seeds[1].id,
            genome_id="g0",
            score=0.2,
            passed=False,
            prompt=seeds[1].prompt,
            completion="<reasoning>bad</reasoning>",
        ),
        RolloutRecord(
            problem_id=seeds[0].id,
            genome_id="g0",
            score=1.0,
            passed=True,
            prompt=seeds[0].prompt,
            completion="   ",
        ),
    ]

    # Deterministic step_deltas mode: SFT bridge records count WITHOUT shifting skill
    det_trainer = MockTrainer(cfg, initial_skill=0.30, step_deltas=[0.25])
    det_trainer.blend_adapters(0.20, 0.80, 0.5)
    assert det_trainer.skill == pytest.approx(0.50)
    det_trainer.restore_champion(0.30)

    precollected = [
        RolloutRecord(problem_id=seeds[0].id, genome_id="g1", score=1.0, passed=True),
        RolloutRecord(problem_id=seeds[0].id, genome_id="g1", score=0.2, passed=False),
        RolloutRecord(problem_id=seeds[1].id, genome_id="g1", score=0.0, passed=False),
        RolloutRecord(problem_id=seeds[1].id, genome_id="g1", score=0.0, passed=False),
    ]
    out_rollouts, summary = det_trainer.train_generation(
        task,
        seeds,
        generation=1,
        output_adapter_dir=tmp_path / "gen_0001",
        precollected_rollouts=precollected,
        sft_examples=golden_items,
        rollback_streak=2,
    )
    assert det_trainer.skill == pytest.approx(0.55)  # Exact 0.30 + 0.25 step_delta!
    assert det_trainer.last_sft_examples == 2
    assert summary["sft_bridge_examples"] == pytest.approx(2.0)
    assert summary["informative_problems"] == pytest.approx(1.0)
    assert summary["zero_var_filtered"] == pytest.approx(1.0)
    assert summary["effective_lr"] == pytest.approx(lr2)
    assert summary["effective_kl_beta"] == pytest.approx(kl2)
    assert len(out_rollouts) == 4

    # Free-running MockTrainer (no step_deltas): SFT bridge gives small positive nudge
    free_trainer = MockTrainer(cfg, initial_skill=0.40)
    used = free_trainer.train_sft_bridge(task, golden_items)
    assert used == 2
    assert free_trainer.skill == pytest.approx(0.44)


def test_unsloth_sft_skips_oversized_json_and_trains_full_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class CharacterTokenizer:
        eos_token_id = 0

        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            assert not tokenize and add_generation_prompt
            return messages[-1]["content"]

        def __call__(self, text, *, add_special_tokens, truncation):
            assert not add_special_tokens and not truncation
            return {"input_ids": [ord(char) for char in text]}

    batches = []
    optimizer_steps = []

    def train_batch(*, input_ids, attention_mask, labels):
        batches.append((input_ids, attention_mask, labels))
        return types.SimpleNamespace(loss=types.SimpleNamespace(backward=lambda: None))

    optimizer = types.SimpleNamespace(
        zero_grad=lambda **_: None,
        step=lambda: optimizer_steps.append(True),
    )
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        optim=types.SimpleNamespace(AdamW=lambda *_, **__: optimizer),
        nn=types.SimpleNamespace(utils=types.SimpleNamespace(clip_grad_norm_=lambda *_: None)),
        long=object(),
        tensor=lambda values, **_: values,
        ones_like=lambda rows: [[1] * len(row) for row in rows],
        isfinite=lambda _: True,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    prompt = "Design a PCB"
    fits = '{"rationale":"' + "x" * 532 + '"}'
    needs_eos_room = '{"rationale":"' + "x" * 533 + '"}'
    cfg = RunConfig(max_seq_length=len(prompt) + len(fits) + 1, max_completion_length=512)
    trainer = UnslothGRPOTrainer(cfg)
    trainer.tokenizer = CharacterTokenizer()
    param = types.SimpleNamespace(requires_grad=True, device=types.SimpleNamespace(type="cpu"))
    trainer.model = train_batch
    trainer.model.parameters = lambda: [param]
    monkeypatch.setattr(trainer, "_set_training_mode", lambda: None)

    task = JsonExtractTask()
    oversized = {"prompt": prompt, "completion": needs_eos_room}
    assert trainer.train_sft_bridge(task, [oversized], max_steps=1) == 0
    assert trainer.last_sft_examples == 0
    assert not batches and not optimizer_steps

    assert trainer.train_sft_bridge(
        task, [oversized, {"prompt": prompt, "completion": fits}], max_steps=1,
    ) == 1
    assert trainer.last_sft_examples == 1
    assert optimizer_steps == [True]
    completion_ids = [ord(char) for char in fits] + [CharacterTokenizer.eos_token_id]
    assert batches == [(
        [[ord(char) for char in prompt] + completion_ids],
        [[1] * cfg.max_seq_length],
        [[-100] * len(prompt) + completion_ids],
    )]


def test_unsloth_grpo_skips_rl_when_all_rollouts_zero_variance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False)
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    cfg = RunConfig(filter_zero_variance=True, enable_sft_bridge=False)
    grpo_trainer = UnslothGRPOTrainer(cfg)

    saved_paths: list[Path] = []
    grpo_trainer.model = types.SimpleNamespace(
        save_pretrained=lambda p: saved_paths.append(Path(p))
    )
    grpo_trainer.tokenizer = types.SimpleNamespace(save_pretrained=lambda p: None)

    probs = [Problem(id="p1", prompt="Prompt 1"), Problem(id="p2", prompt="Prompt 2")]
    zero_var_rollouts = [
        RolloutRecord(problem_id="p1", genome_id="g1", score=1.0, passed=True),
        RolloutRecord(problem_id="p1", genome_id="g1", score=1.0, passed=True),
        RolloutRecord(problem_id="p2", genome_id="g1", score=0.0, passed=False),
        RolloutRecord(problem_id="p2", genome_id="g1", score=0.0, passed=False),
    ]

    returned, summary = grpo_trainer.train_generation(
        JsonExtractTask(),
        probs,
        generation=1,
        output_adapter_dir=tmp_path / "grpo_skip",
        precollected_rollouts=zero_var_rollouts,
        rollback_streak=1,
    )

    assert len(returned) == 4
    assert summary["skipped_rl"] == pytest.approx(1.0)
    assert summary["informative_problems"] == pytest.approx(0.0)
    assert summary["zero_var_filtered"] == pytest.approx(2.0)
    assert summary["effective_lr"] == pytest.approx(cfg.learning_rate * 0.65)
    assert summary["effective_kl_beta"] == pytest.approx(cfg.kl_beta * 1.4)
    assert len(saved_paths) == 1
