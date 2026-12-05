"""Explore with Local and Frontier, then fine-tune and gate one champion adapter."""

from __future__ import annotations

import random
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Any

from evolft.advisor import Advisor, build_advisor, replay_seeds
from evolft.buffer import TrainingBuffer
from evolft.dashboard import render_dashboard_html
from evolft.evaluator import EvalGate
from evolft.storage import RunStorage
from evolft.trainer import BaseTrainer
from evolft.types import GenerationRecord, Problem, RolloutRecord, RunConfig, TaskSpec, VerifyResult


class ContinuousFTLoop:
    def __init__(
        self,
        config: RunConfig,
        task: TaskSpec,
        trainer: BaseTrainer,
        storage: RunStorage,
        advisor: Advisor | None = None,
        eval_gate: EvalGate | None = None,
    ) -> None:
        self.config = config
        self.task = task
        self.trainer = trainer
        self.storage = storage
        self.advisor = advisor if advisor is not None else build_advisor(config)
        self.eval_gate = eval_gate if eval_gate is not None else EvalGate()
        self._verify_lock = Lock()

    def _verify(self, problem: Problem, completion: str) -> VerifyResult:
        # Task plugins can have side effects such as PCB snapshot logging.
        with self._verify_lock:
            return self.task.verify(problem.prompt, completion, problem.metadata)

    def _rollout(
        self,
        problem: Problem,
        completion: str,
        result: VerifyResult,
    ) -> RolloutRecord:
        if self.config.enable_frontier_judge and result.passed:
            accepted, score, reason = self.advisor.judge(self.task, problem, completion, result)
            passed = accepted
            score = min(result.score, score)
        else:
            passed, score, reason = result.passed, result.score, result.reason
        return RolloutRecord(
            problem_id=problem.id,
            genome_id=problem.genome_id,
            score=score,
            passed=passed,
            reason=reason,
            prompt=problem.prompt,
            completion=completion,
        )

    def _solve_local(self, problem: Problem) -> list[RolloutRecord]:
        messages = [
            {"role": "system", "content": self.task.system_prompt},
            {"role": "user", "content": problem.prompt},
        ]
        count = max(2, self.config.num_generations)
        completions = self.trainer.generate_batch(
            [messages] * count,
            max_new_tokens=self.config.max_completion_length,
            temperature=0.8,
        )
        if len(completions) != count:
            raise ValueError("Local trainer returned the wrong number of rollouts")
        return [self._rollout(problem, text, self._verify(problem, text)) for text in completions]

    def _solve_frontier(self, problem: Problem) -> RolloutRecord:
        completion, result = self.advisor.solve(
            self.task,
            problem,
            lambda text: self._verify(problem, text),
            max_retries=self.config.frontier_retries,
        )
        return self._rollout(problem, completion, result)

    def _explore_round(
        self,
        buffer: TrainingBuffer,
        seeds: list[Problem],
        excluded: set[str],
        rng: random.Random,
        executor: ThreadPoolExecutor,
    ) -> None:
        count = self.config.problems_per_gen
        replay_count = round(count * self.config.replay_ratio)
        if count == 1:
            replay_count = int(rng.random() < self.config.replay_ratio)
        elif self.config.replay_ratio:
            replay_count = max(1, replay_count)
        if self.config.replay_ratio < 1 and count > 1:
            replay_count = min(replay_count, count - 1)
        replays = replay_seeds(seeds, replay_count, rng)
        proposals = []
        if self.config.replay_ratio < 1 and count > len(replays):
            proposals = self.advisor.propose_problems(
                self.task,
                seeds,
                buffer.failure_log,
                buffer.solved_summary,
                count - len(replays),
                rng,
            )
        seed_prompts = {seed.prompt.strip() for seed in seeds}
        seen = set(excluded)
        problems = []
        for problem in [*replays, *proposals, *replay_seeds(seeds, count, rng)]:
            prompt = problem.prompt.strip()
            if prompt in seen:
                continue
            seen.add(prompt)
            problems.append(problem)
            if len(problems) == count:
                break

        pending = [executor.submit(self._solve_frontier, problem) for problem in problems]
        local_groups = [self._solve_local(problem) for problem in problems]
        for problem, local, future in zip(problems, local_groups, pending):
            frontier = future.result()
            dropped = problem.prompt.strip() not in seed_prompts and not frontier.passed
            buffer.add_outcome(
                problem,
                local,
                frontier,
                sft_score_margin=self.config.sft_score_margin,
                enable_sft=self.config.enable_sft_bridge,
                dropped=dropped,
            )
            buffer.explore_progress["explored_problems"] += 1
            buffer.explore_progress["frontier_passed"] += int(frontier.passed)
            buffer.explore_progress["dropped_proposals"] += int(dropped)

    def _finalize_checkpoint(self, state: dict[str, Any], buffer: TrainingBuffer) -> None:
        checkpoint = state.get("last_cycle")
        if not checkpoint:
            return
        record = GenerationRecord.from_dict(checkpoint["record"])
        if buffer.explore_progress.get("cycle", 0) <= record.generation:
            buffer.explore_progress = {}
        buffer.consume_for_ft(record.generation, checkpoint["grpo_keys"], checkpoint["sft_keys"])
        self.storage.save_buffer(buffer)
        self.storage.append_generation(record)

    def _train(
        self,
        generation: int,
        state: dict[str, Any],
        buffer: TrainingBuffer,
        grpo_keys: list[str],
        sft_keys: list[str],
        record: GenerationRecord,
    ) -> None:
        problems = [buffer.grpo_pool[key][0] for key in grpo_keys]
        rollouts = [row for key in grpo_keys for row in buffer.grpo_pool[key][1]]
        sft_examples = [buffer.sft_pool[key] for key in sft_keys]
        champion = self.trainer.snapshot_champion()
        ft_cycles = state.get("ft_cycles", 0) + 1

        with TemporaryDirectory(prefix=".trial-", dir=self.storage.adapters_dir) as trial_dir:
            trial = Path(trial_dir)
            try:
                _, metrics = self.trainer.train_generation(
                    self.task,
                    problems,
                    generation,
                    trial,
                    precollected_rollouts=rollouts,
                    sft_examples=sft_examples,
                    rollback_streak=state["rollback_streak"],
                )
                decision, anchors = self.eval_gate.gate_with_interpolation(
                    task=self.task,
                    trainer=self.trainer,
                    champion_snapshot=champion,
                    challenger_snapshot=self.trainer.snapshot_champion(),
                    champion_score=state["champion_score"],
                    champion_pass_rate=state["champion_pass_rate"],
                    anchor_passed_ids=set(state["anchor_passed_ids"]),
                    config=self.config,
                    run_audit=ft_cycles % max(1, self.config.audit_every_n_gens) == 0,
                )
                if decision.promoted:
                    # Save the effective adapter; training intermediates stay in the trial directory.
                    effective = trial / "effective"
                    self.trainer.save_adapter(effective)
                    adapter_name = f"gen_{generation:04d}_{trial.name.removeprefix('.trial-')}"
                    destination = self.storage.adapters_dir / adapter_name
                    effective.rename(destination)
                    state.update(
                        champion_gen=generation,
                        champion_score=decision.effective_score,
                        champion_pass_rate=decision.effective_pass_rate,
                        champion_adapter_path=str(destination.relative_to(self.storage.run_dir)),
                        anchor_passed_ids=sorted(anchors),
                        rollback_streak=0,
                    )
                else:
                    state["rollback_streak"] += 1
            except Exception:
                self.trainer.restore_champion(champion)
                raise

        state["ft_cycles"] = ft_cycles
        if decision.audit_score is not None:
            state["latest_audit_score"] = decision.audit_score
        record.num_train_problems = len(problems)
        record.train_mean_reward = float(metrics.get("mean_reward", 0.0))
        record.train_pass_rate = float(metrics.get("pass_rate", 0.0))
        record.informative_problems = int(metrics.get("informative_problems", 0))
        record.zero_var_filtered = int(metrics.get("zero_var_filtered", 0))
        record.sft_bridge_examples = int(metrics.get("sft_bridge_examples", 0))
        record.challenger_score = decision.challenger_score
        record.challenger_pass_rate = decision.challenger_pass_rate
        record.effective_score = decision.effective_score
        record.selected_alpha = decision.selected_alpha
        record.promoted = decision.promoted
        record.gate_reason = decision.reason
        record.anchor_regressions = decision.anchor_regressions
        record.audit_score = decision.audit_score
        record.adapter_path = state.get("champion_adapter_path")
        record.rollback_streak = state["rollback_streak"]

    def run(self) -> dict[str, Any]:
        preflight = getattr(self.advisor, "preflight_check", None)
        if callable(preflight):
            preflight()

        config = self.config
        state = self.storage.load_state()
        previous_config = self.storage.load_config()
        if (
            state
            and previous_config
            and any(getattr(previous_config, key) != getattr(config, key) for key in ("task", "trainer", "model_name"))
        ):
            raise ValueError("Resuming requires the same task, trainer, and model")
        self.storage.save_config(config)
        buffer = self.storage.load_buffer()
        adapter = state.get("champion_adapter_path") if state else None
        if adapter:
            adapter_path = self.storage.run_dir / adapter
            if not adapter_path.is_dir() and Path(adapter).is_dir():
                # Older runs stored paths relative to the CLI working directory.
                adapter_path = Path(adapter)
            if not adapter_path.is_dir():
                raise FileNotFoundError(f"Champion adapter directory missing: {adapter_path}")
            adapter = str(adapter_path)
        self.trainer.load_or_init(champion_adapter_path=adapter)
        bind_task = getattr(self.trainer, "bind_task", None)
        if callable(bind_task):
            bind_task(self.task)

        seeds = self.task.get_seeds()
        if not seeds:
            raise ValueError(f"TaskSpec {self.task.name!r} returned no seeds")
        dev, audit = self.eval_gate.split_dev_and_audit(self.task, config.holdout_limit)
        if not dev:
            raise ValueError(f"TaskSpec {self.task.name!r} returned no holdout problems")
        excluded = {problem.prompt.strip() for problem in self.task.get_holdout() + audit}

        if state is None:
            score, pass_rate, _, anchors, _ = self.eval_gate.evaluate_problems(
                self.task,
                self.trainer,
                dev,
                max_new_tokens=config.max_completion_length,
            )
            state = {
                "current_generation": 0,
                "champion_gen": 0,
                "ft_cycles": 0,
                "champion_adapter_path": None,
                "anchor_passed_ids": sorted(anchors),
                "baseline_score": score,
                "baseline_pass_rate": pass_rate,
                "champion_score": score,
                "champion_pass_rate": pass_rate,
                "rollback_streak": 0,
            }
            self.storage.save_state(state)
        else:
            self._finalize_checkpoint(state, buffer)

        first = state["current_generation"] + 1
        sft_threshold = config.min_sft_examples if config.enable_sft_bridge else None
        with ThreadPoolExecutor(max_workers=min(4, config.problems_per_gen)) as executor:
            for generation in range(first, config.generations + 1):
                start = time.monotonic()
                if buffer.explore_progress.get("cycle") != generation:
                    buffer.explore_progress = {
                        "cycle": generation,
                        "explore_rounds": 0,
                        "explored_problems": 0,
                        "frontier_passed": 0,
                        "dropped_proposals": 0,
                    }
                progress = buffer.explore_progress
                ready = buffer.should_trigger_ft(config.min_grpo_problems, sft_threshold)
                while not ready and progress["explore_rounds"] < config.max_explore_rounds_per_cycle:
                    rng = random.Random(f"{config.seed}:{generation}:{progress['explore_rounds']}")
                    self._explore_round(buffer, seeds, excluded, rng, executor)
                    progress["explore_rounds"] += 1
                    self.storage.save_buffer(buffer)
                    ready = buffer.should_trigger_ft(config.min_grpo_problems, sft_threshold)

                reasons = buffer.failure_log["reason_counts"]
                record = GenerationRecord(
                    generation=generation,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    trainer_mode=config.trainer,
                    model_name=config.model_name,
                    num_train_problems=0,
                    train_mean_reward=0.0,
                    train_pass_rate=0.0,
                    champion_score_before=state["champion_score"],
                    challenger_score=None,
                    effective_score=state["champion_score"],
                    promoted=False,
                    gate_reason="insufficient_training_data",
                    adapter_path=state.get("champion_adapter_path"),
                    rollback_streak=state["rollback_streak"],
                    top_failure_reasons=sorted(reasons.items(), key=lambda item: -item[1])[:5],
                    explore_rounds=progress["explore_rounds"],
                    explored_problems=progress["explored_problems"],
                    frontier_passed=progress["frontier_passed"],
                    dropped_proposals=progress["dropped_proposals"],
                )
                grpo_keys, sft_keys = [], []
                if ready:
                    grpo_keys, sft_keys = buffer.select_for_ft(
                        config.min_grpo_problems,
                        sft_threshold or 0,
                    )
                    self._train(generation, state, buffer, grpo_keys, sft_keys, record)

                record.duration_sec = round(time.monotonic() - start, 2)
                # Commit the outcome first so buffer consumption and ledger writes can be replayed.
                state["current_generation"] = generation
                state["last_cycle"] = {
                    "record": record.to_dict(),
                    "grpo_keys": grpo_keys,
                    "sft_keys": sft_keys,
                }
                self.storage.save_state(state)
                self._finalize_checkpoint(state, buffer)
                print(
                    f"[evolft] Cycle {generation} | explored={record.explored_problems} "
                    f"frontier_passed={record.frontier_passed} | {record.gate_reason} "
                    f"| champion={state['champion_score']:.4f}"
                )

        self.storage.write_dashboard(render_dashboard_html(self.storage.run_dir))
        return {key: value for key, value in state.items() if key != "last_cycle"}
