from __future__ import annotations

from pathlib import Path
from threading import Event

import pytest
from toy_tasks import ArithmeticTask

from evolft.advisor import MockAdvisor
from evolft.cli import _config_from_args, build_parser
from evolft.engine import ContinuousFTLoop
from evolft.storage import RunStorage
from evolft.trainer import MockTrainer
from evolft.types import Problem, RunConfig, VerifyResult


class ToyTask:
    name = "toy"
    description = "Toy exact-match verification"
    system_prompt = "Return the answer."

    def get_seeds(self):
        return [Problem("seed", "seed prompt")]

    def get_holdout(self):
        return [Problem("holdout", "holdout prompt")]

    def get_audit(self):
        return [Problem("audit", "audit prompt")]

    def verify(self, prompt, completion, metadata):
        passed = completion == "verified long answer"
        return VerifyResult(passed, float(passed), "ok" if passed else "incorrect")


class ToyTrainer(MockTrainer):
    def __init__(self, config, *, steps=None, fail_training=False):
        super().__init__(config, initial_skill=0.3, step_deltas=steps or [0.3])
        self.fail_training = fail_training
        self.trained = []

    def generate(self, messages, max_new_tokens=512, temperature=0.0):
        return "verified long answer" if self.skill >= 0.5 else "incorrect long answer"

    def train_generation(self, task, problems, generation, output_adapter_dir, **kwargs):
        self.trained.append(kwargs)
        if self.fail_training:
            self.skill = 0.9
            raise RuntimeError("training interrupted")
        return super().train_generation(task, problems, generation, output_adapter_dir, **kwargs)


class ToyAdvisor(MockAdvisor):
    def __init__(self):
        self.proposals = []
        self.solves = []
        self.judged = []

    def propose_problems(self, task, seeds, failure_summary, solved_summary, count, rng):
        self.proposals.append((failure_summary, solved_summary))
        return [
            Problem(f"new-{len(self.proposals)}-{i}", f"new prompt {len(self.proposals)}-{i}") for i in range(count)
        ]

    def solve(self, task, problem, verify_fn, max_retries=2):
        self.solves.append((problem.id, max_retries))
        text = "verified long answer"
        return text, verify_fn(text)

    def judge(self, task, problem, completion, verify_result):
        self.judged.append(problem.id)
        return super().judge(task, problem, completion, verify_result)


def test_failed_frontier_preflight_stops_before_trainer_initialization(tmp_path: Path) -> None:
    class UnavailableAdvisor(ToyAdvisor):
        def preflight_check(self) -> None:
            raise RuntimeError("Frontier unavailable")

    class UninitializedTrainer(ToyTrainer):
        def load_or_init(self, champion_adapter_path=None):
            pytest.fail("Trainer initialized before Frontier preflight passed")

    config = RunConfig(trainer="mock", generations=1)
    loop = ContinuousFTLoop(
        config,
        ToyTask(),
        UninitializedTrainer(config),
        RunStorage(tmp_path),
        UnavailableAdvisor(),
    )
    with pytest.raises(RuntimeError, match="Frontier unavailable"):
        loop.run()


def test_every_problem_has_parallel_frontier_and_local_rollouts(tmp_path: Path) -> None:
    local_started, frontier_started = Event(), Event()

    class ParallelTrainer(ToyTrainer):
        def generate(self, messages, max_new_tokens=512, temperature=0.0):
            if temperature:
                local_started.set()
                assert frontier_started.wait(3)
            return super().generate(messages, max_new_tokens, temperature)

    class ParallelAdvisor(ToyAdvisor):
        def solve(self, task, problem, verify_fn, max_retries=2):
            frontier_started.set()
            assert local_started.wait(3)
            if problem.id == "new-1-0":
                self.solves.append((problem.id, max_retries))
                return "failed proposal", verify_fn("failed proposal")
            return super().solve(task, problem, verify_fn, max_retries)

    config = RunConfig(
        trainer="mock",
        generations=1,
        problems_per_gen=3,
        replay_ratio=0.33,
        min_sft_examples=3,
        min_grpo_problems=2,
        max_explore_rounds_per_cycle=1,
        frontier_retries=5,
    )
    storage = RunStorage(tmp_path)
    trainer = ParallelTrainer(config)
    advisor = ParallelAdvisor()
    ContinuousFTLoop(config, ToyTask(), trainer, storage, advisor).run()
    assert sorted(advisor.solves) == [("new-1-0", 5), ("new-1-1", 5), ("seed", 5)]
    assert not advisor.judged
    assert not trainer.trained
    (record,) = storage.load_generations()
    assert record.explore_rounds == 1
    assert record.explored_problems == 3
    assert record.frontier_passed == 2
    assert record.dropped_proposals == 1
    assert record.challenger_score is None
    assert len(storage.load_buffer().sft_pool) == 2


def test_training_accumulates_across_capped_cycles_and_resumes(tmp_path: Path) -> None:
    config = RunConfig(
        trainer="mock",
        generations=1,
        problems_per_gen=1,
        replay_ratio=0,
        min_sft_examples=2,
        max_explore_rounds_per_cycle=1,
        audit_every_n_gens=1,
        enable_frontier_judge=True,
    )
    task, storage, advisor = ToyTask(), RunStorage(tmp_path), ToyAdvisor()
    first = ContinuousFTLoop(config, task, ToyTrainer(config), storage, advisor).run()
    assert first["ft_cycles"] == 0
    assert len(storage.load_buffer().sft_pool) == 1
    assert advisor.judged == ["new-1-0"]

    config.generations = 2
    trainer = ToyTrainer(config)
    second = ContinuousFTLoop(config, task, trainer, storage, advisor).run()
    assert len(trainer.trained) == 1
    assert trainer.trained[0]["precollected_rollouts"] == []
    assert len(trainer.trained[0]["sft_examples"]) == 2
    assert second["champion_gen"] == 2
    assert second["latest_audit_score"] == 1
    assert (tmp_path / second["champion_adapter_path"] / "mock_adapter.json").is_file()
    assert not storage.load_buffer().sft_pool
    assert advisor.proposals[1][0]["reason_counts"] == {"incorrect": 4}
    assert advisor.proposals[1][1][0]["frontier_score"] == 1

    restored = ToyTrainer(config)
    assert ContinuousFTLoop(config, task, restored, storage, advisor).run() == second
    assert restored.skill == 0.6
    assert len(storage.load_generations()) == 2


def test_rollback_preserves_unconsumed_examples(tmp_path: Path) -> None:
    config = RunConfig(
        trainer="mock",
        generations=1,
        problems_per_gen=4,
        replay_ratio=0,
        min_sft_examples=2,
    )
    trainer, storage = ToyTrainer(config, steps=[-0.1]), RunStorage(tmp_path)
    state = ContinuousFTLoop(config, ToyTask(), trainer, storage, ToyAdvisor()).run()
    assert state["rollback_streak"] == 1
    assert state["champion_adapter_path"] is None
    assert trainer.skill == 0.3
    assert len(storage.load_buffer().sft_pool) == 2
    assert not list(storage.adapters_dir.iterdir())
    assert storage.load_generations()[0].gate_reason.startswith("insufficient_gain")


def test_failed_training_leaves_batch_and_resumes_without_exploring_again(tmp_path: Path) -> None:
    config = RunConfig(trainer="mock", generations=1, min_sft_examples=1)
    task, storage, advisor = ToyTask(), RunStorage(tmp_path), ToyAdvisor()
    failed = ToyTrainer(config, fail_training=True)
    with pytest.raises(RuntimeError, match="training interrupted"):
        ContinuousFTLoop(config, task, failed, storage, advisor).run()
    assert failed.skill == 0.3
    assert storage.load_state()["current_generation"] == 0
    assert not storage.load_generations()
    assert storage.load_buffer().should_trigger_ft(2, 1)
    attempts = list(advisor.solves)

    ContinuousFTLoop(config, task, ToyTrainer(config), storage, advisor).run()
    assert advisor.solves == attempts
    assert storage.load_generations()[0].promoted


def test_grpo_pool_contains_only_mixed_local_groups(tmp_path: Path) -> None:
    class MixedTrainer(ToyTrainer):
        def generate_batch(self, batch_messages, max_new_tokens=512, temperature=0.0):
            if temperature:
                return ["verified long answer", "incorrect long answer"]
            return super().generate_batch(batch_messages, max_new_tokens, temperature)

    config = RunConfig(
        trainer="mock",
        generations=1,
        problems_per_gen=2,
        num_generations=2,
        min_grpo_problems=2,
        enable_sft_bridge=False,
    )
    trainer = MixedTrainer(config)
    storage = RunStorage(tmp_path)
    ContinuousFTLoop(config, ToyTask(), trainer, storage, ToyAdvisor()).run()
    (batch,) = trainer.trained
    assert len(batch["precollected_rollouts"]) == 4
    assert sum(r.passed for r in batch["precollected_rollouts"]) == 2
    assert batch["sft_examples"] == []
    assert storage.load_generations()[0].num_train_problems == 2


def test_builtin_mock_run_preserves_holdout_anchors(tmp_path: Path) -> None:
    config = RunConfig(trainer="mock", generations=2)
    storage = RunStorage(tmp_path)
    state = ContinuousFTLoop(config, ArithmeticTask(), MockTrainer(config), storage).run()
    assert state["champion_score"] >= state["baseline_score"]
    assert len(storage.load_generations()) == 2
    assert state["ft_cycles"] >= 1
    assert all(not record.anchor_regressions for record in storage.load_generations() if record.promoted)


def test_cli_parses_frontier_and_buffer_settings() -> None:
    args = build_parser().parse_args(
        [
            "run",
            "--frontier-base-url",
            "https://example.test/v1",
            "--frontier-model",
            "f",
            "--frontier-retries",
            "1",
            "--enable-frontier-judge",
            "--sft-score-margin",
            ".2",
            "--min-grpo-problems",
            "3",
            "--min-sft-examples",
            "4",
            "--max-explore-rounds-per-cycle",
            "5",
            "--interpolation-alphas",
            "1,.3",
        ]
    )
    config = _config_from_args(args)
    assert config.frontier_base_url == "https://example.test/v1"
    assert config.frontier_model == "f"
    assert config.frontier_retries == 1 and config.enable_frontier_judge
    assert (config.min_grpo_problems, config.min_sft_examples) == (3, 4)
    assert config.max_explore_rounds_per_cycle == 5
    assert config.sft_score_margin == 0.2
    assert config.interpolation_alphas == [1, 0.3]
    assert (config.max_seq_length, config.max_completion_length) == (2048, 1024)
