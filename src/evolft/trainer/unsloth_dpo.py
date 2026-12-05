"""Unsloth DPO trainer built on the GRPO trainer's model handling."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

from evolft.trainer.base import (
    RolloutTracker,
    _filter_kwargs_for_callable,
    compute_rollback_schedule,
    filter_informative_rollouts,
)
from evolft.trainer.unsloth_grpo import UnslothGRPOTrainer
from evolft.types import Problem, RolloutRecord, TaskSpec


class UnslothDPOTrainer(UnslothGRPOTrainer):
    """Alternative DPO trainer: pairs Chosen vs Rejected from precollected or sampled rollouts."""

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
        del generation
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

        active_system_prompt = (
            system_prompt_override
            if (system_prompt_override is not None and system_prompt_override.strip())
            else task.system_prompt
        )

        tracker = RolloutTracker()
        dpo_rows: list[dict[str, str]] = []
        k_samples = max(2, int(self.config.num_generations))

        if precollected_rollouts is not None:
            by_pid: dict[str, list[RolloutRecord]] = {}
            for rec in precollected_rollouts:
                tracker.add(rec)
                by_pid.setdefault(rec.problem_id, []).append(rec)

            for prob in problems:
                group = [r for r in by_pid.get(prob.id, []) if r.completion.strip()]
                if len(group) < 2:
                    continue
                scored = [(float(r.score), bool(r.passed), r.completion) for r in group]
                passed_cands = [item for item in scored if item[1]]
                failed_cands = [item for item in scored if not item[1]]
                chosen_text: str | None = None
                rejected_text: str | None = None

                if passed_cands and failed_cands:
                    chosen_text = max(passed_cands, key=lambda x: x[0])[2]
                    rejected_text = min(failed_cands, key=lambda x: x[0])[2]
                else:
                    best = max(scored, key=lambda x: x[0])
                    worst = min(scored, key=lambda x: x[0])
                    if best[0] - worst[0] >= 0.15:
                        chosen_text = best[2]
                        rejected_text = worst[2]

                if chosen_text is not None and rejected_text is not None and chosen_text != rejected_text:
                    messages = [
                        {"role": "system", "content": active_system_prompt},
                        {"role": "user", "content": prob.prompt},
                    ]
                    prompt_str = self.tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    dpo_rows.append(
                        {
                            "prompt": prompt_str,
                            "chosen": chosen_text,
                            "rejected": rejected_text,
                        }
                    )
        else:
            for prob in problems:
                messages = [
                    {"role": "system", "content": active_system_prompt},
                    {"role": "user", "content": prob.prompt},
                ]
                scored_local: list[tuple[float, bool, str]] = []
                for _ in range(k_samples):
                    comp = self.generate(
                        messages,
                        max_new_tokens=self.config.max_completion_length,
                        temperature=0.8,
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
                    scored_local.append((res.score, res.passed, comp))

                passed_cands = [item for item in scored_local if item[1]]
                failed_cands = [item for item in scored_local if not item[1]]
                chosen_text = None
                rejected_text = None

                if passed_cands and failed_cands:
                    chosen_text = max(passed_cands, key=lambda x: x[0])[2]
                    rejected_text = min(failed_cands, key=lambda x: x[0])[2]
                else:
                    best = max(scored_local, key=lambda x: x[0])
                    worst = min(scored_local, key=lambda x: x[0])
                    if best[0] - worst[0] >= 0.15:
                        chosen_text = best[2]
                        rejected_text = worst[2]

                if chosen_text is not None and rejected_text is not None:
                    prompt_str = self.tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    dpo_rows.append(
                        {
                            "prompt": prompt_str,
                            "chosen": chosen_text,
                            "rejected": rejected_text,
                        }
                    )

        _, _, v2_stats = filter_informative_rollouts(problems, tracker.records)

        if not dpo_rows:
            self.save_adapter(output_adapter_dir)
            summary = tracker.summary()
            summary.update(
                {
                    "dpo_pairs": 0.0,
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
            return tracker.records, summary

        import torch
        from datasets import Dataset  # type: ignore
        from trl import DPOConfig, DPOTrainer  # type: ignore

        self._set_training_mode()
        dataset = Dataset.from_list(dpo_rows)
        bf16_ok = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
        raw_cfg = {
            "output_dir": str(output_adapter_dir / "_trl_dpo_work"),
            "beta": round(0.1 * kl_scale, 6),
            "learning_rate": effective_lr,
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": min(4, len(dpo_rows)),
            "max_steps": self.config.max_steps_per_gen,
            "logging_steps": 1,
            "optim": "paged_adamw_8bit",
            "max_length": self.config.max_seq_length,
            "max_prompt_length": max(
                256, self.config.max_seq_length - self.config.max_completion_length
            ),
            "remove_unused_columns": False,
            "bf16": bf16_ok,
            "fp16": not bf16_ok,
            "report_to": "none",
            "seed": self.config.seed,
        }
        dpo_args = DPOConfig(**_filter_kwargs_for_callable(DPOConfig.__init__, raw_cfg))
        trainer_params = set(inspect.signature(DPOTrainer.__init__).parameters.keys())
        tok_key = "processing_class" if "processing_class" in trainer_params else "tokenizer"
        trainer_kwargs = _filter_kwargs_for_callable(
            DPOTrainer.__init__,
            {
                "model": self.model,
                "ref_model": None,
                tok_key: self.tokenizer,
                "args": dpo_args,
                "train_dataset": dataset,
            },
        )
        trainer = DPOTrainer(**trainer_kwargs)
        trainer.train()

        self.save_adapter(output_adapter_dir)
        del trainer
        self._cleanup_cuda()
        summary = tracker.summary()
        summary.update(
            {
                "dpo_pairs": float(len(dpo_rows)),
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
        return tracker.records, summary
