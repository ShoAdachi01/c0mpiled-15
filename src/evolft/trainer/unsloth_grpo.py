"""Unsloth GRPO trainer with SFT bridge and LoRA soup."""

from __future__ import annotations

import gc
import inspect
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from evolft.trainer.base import (
    BaseTrainer,
    RolloutTracker,
    _extract_completion_text,
    _extract_sft_pairs,
    _filter_kwargs_for_callable,
    _to_token_id_list,
    compute_rollback_schedule,
    filter_informative_rollouts,
)
from evolft.types import Problem, RolloutRecord, RunConfig, TaskSpec


class UnslothGRPOTrainer(BaseTrainer):
    """GRPO trainer using Unsloth QLoRA (with transformers+PEFT fallback)."""

    def __init__(self, config: RunConfig) -> None:
        self.config = config
        self.model: Any = None
        self.tokenizer: Any = None
        self._using_unsloth = False
        self._fast_language_model: Any = None
        self.last_sft_examples: int = 0
        self.last_effective_lr: float = float(config.learning_rate)
        self.last_effective_kl_beta: float = float(config.kl_beta)
        self.grpo_observer: Any = None

    def load_or_init(self, champion_adapter_path: str | None = None) -> None:
        import torch

        if self.model is not None:
            return

        target_modules = [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]

        try:
            import unsloth  # type: ignore
            from unsloth import FastLanguageModel  # type: ignore

            patch_fn = getattr(unsloth, "PatchFastRL", None)
            if callable(patch_fn) and self.config.trainer == "grpo":
                patch_fn("GRPO", FastLanguageModel)

            self._fast_language_model = FastLanguageModel
            self._using_unsloth = True

            raw_load_kwargs: dict[str, Any] = {
                "model_name": self.config.model_name,
                "max_seq_length": self.config.max_seq_length,
                "load_in_4bit": True,
            }
            if self.config.use_vllm:
                raw_load_kwargs.update(
                    {
                        "fast_inference": True,
                        "max_lora_rank": self.config.lora_rank,
                        "gpu_memory_utilization": 0.6,
                    }
                )
            load_kwargs = _filter_kwargs_for_callable(
                FastLanguageModel.from_pretrained,
                raw_load_kwargs,
            )
            self.model, loaded_tokenizer = FastLanguageModel.from_pretrained(**load_kwargs)
            self.tokenizer = getattr(loaded_tokenizer, "tokenizer", loaded_tokenizer)
            self.model = FastLanguageModel.get_peft_model(
                self.model,
                r=self.config.lora_rank,
                target_modules=target_modules,
                lora_alpha=self.config.lora_rank,
                lora_dropout=0,
                bias="none",
                use_gradient_checkpointing="unsloth",
                random_state=self.config.seed,
            )
        except ImportError:
            from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training  # type: ignore
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # type: ignore

            self._using_unsloth = False
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=(
                    torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                ),
                bnb_4bit_use_double_quant=True,
            )
            self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
            base = AutoModelForCausalLM.from_pretrained(
                self.config.model_name,
                quantization_config=bnb_config,
                device_map="auto",
            )
            base = prepare_model_for_kbit_training(base)
            lora_cfg = LoraConfig(
                r=self.config.lora_rank,
                lora_alpha=self.config.lora_rank,
                target_modules=target_modules,
                lora_dropout=0.0,
                bias="none",
                task_type="CAUSAL_LM",
            )
            self.model = get_peft_model(base, lora_cfg)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        if champion_adapter_path:
            adapter_dir = Path(champion_adapter_path)
            if adapter_dir.exists():
                from peft import load_peft_weights, set_peft_model_state_dict  # type: ignore

                weights = load_peft_weights(str(adapter_dir))
                set_peft_model_state_dict(self.model, weights)

    def _set_inference_mode(self) -> None:
        if self._using_unsloth and self._fast_language_model is not None:
            self._fast_language_model.for_inference(self.model)
        else:
            self.model.eval()

    def _set_training_mode(self) -> None:
        if self._using_unsloth and self._fast_language_model is not None:
            self._fast_language_model.for_training(self.model)
        else:
            self.model.train()

    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 512,
        temperature: float = 0.0,
    ) -> str:
        import torch

        self._set_inference_mode()
        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(prompt_text, return_tensors="pt")
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        input_len = int(inputs["input_ids"].shape[1])

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "use_cache": True,
        }
        if temperature > 0.0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = float(temperature)
            gen_kwargs["top_p"] = 0.95
        else:
            gen_kwargs["do_sample"] = False

        with torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)

        new_tokens = outputs[0][input_len:]
        return str(self.tokenizer.decode(new_tokens, skip_special_tokens=True)).strip()

    def generate_batch(
        self,
        batch_messages: list[list[dict[str, str]]],
        max_new_tokens: int = 512,
        temperature: float = 0.0,
    ) -> list[str]:
        if not batch_messages:
            return []
        import torch

        self._set_inference_mode()
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        device = next(self.model.parameters()).device
        max_prompt_len = max(256, int(self.config.max_seq_length) - int(max_new_tokens))

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "use_cache": True,
        }
        if temperature > 0.0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = float(temperature)
            gen_kwargs["top_p"] = 0.95
        else:
            gen_kwargs["do_sample"] = False

        chunk_size = 8
        results: list[str] = []
        for start in range(0, len(batch_messages), chunk_size):
            chunk = batch_messages[start : start + chunk_size]
            prompts = [
                self.tokenizer.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for msgs in chunk
            ]
            inputs = self.tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_prompt_len,
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            padded_input_len = int(inputs["input_ids"].shape[1])

            with torch.no_grad():
                outputs = self.model.generate(**inputs, **gen_kwargs)

            for idx in range(len(chunk)):
                new_tokens = outputs[idx, padded_input_len:]
                decoded = str(
                    self.tokenizer.decode(new_tokens, skip_special_tokens=True)
                ).strip()
                results.append(decoded)

        return results

    def snapshot_champion(self) -> dict[str, Any]:
        """Clone only trainable LoRA weights to CPU RAM for zero-reload rollback."""
        return {
            name: param.detach().cpu().clone()
            for name, param in self.model.named_parameters()
            if param.requires_grad
        }

    def restore_champion(self, snapshot: dict[str, Any]) -> None:
        import torch

        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if name in snapshot:
                    param.data.copy_(snapshot[name].to(device=param.device, dtype=param.dtype))

    def blend_adapters(
        self,
        champion_snapshot: dict[str, Any],
        challenger_snapshot: dict[str, Any],
        alpha: float,
    ) -> None:
        """Set live LoRA weights to (1 - alpha) * champion + alpha * challenger in-place."""
        import torch

        w_champ = 1.0 - float(alpha)
        w_chall = float(alpha)
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if name in champion_snapshot and name in challenger_snapshot:
                    c0 = champion_snapshot[name].to(device=param.device, dtype=torch.float32)
                    c1 = challenger_snapshot[name].to(device=param.device, dtype=torch.float32)
                    blended = w_champ * c0 + w_chall * c1
                    param.data.copy_(blended.to(dtype=param.dtype))
                elif name in challenger_snapshot and w_chall >= 0.5:
                    param.data.copy_(
                        challenger_snapshot[name].to(device=param.device, dtype=param.dtype)
                    )
                elif name in champion_snapshot:
                    param.data.copy_(
                        champion_snapshot[name].to(device=param.device, dtype=param.dtype)
                    )

    def train_sft_bridge(
        self,
        task: TaskSpec,
        golden_examples: list[Any],
        max_steps: int = 4,
        learning_rate: float | None = None,
        deadline: float | None = None,
        on_update: Callable[[int], None] | None = None,
    ) -> int:
        """Run lightweight verified-completion SFT micro-steps (prompt tokens masked with -100)."""
        valid = _extract_sft_pairs(golden_examples)
        if not valid or max_steps <= 0:
            self.last_sft_examples = 0
            return 0
        eos_id = self.tokenizer.eos_token_id
        if eos_id is None:
            self.last_sft_examples = 0
            return 0

        import torch

        self._set_training_mode()
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        if not trainable_params:
            self.last_sft_examples = 0
            return 0

        lr = (
            float(learning_rate)
            if learning_rate is not None
            else float(self.config.learning_rate) * 0.8
        )
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
        device = trainable_params[0].device
        used = 0
        previous_step_seconds = 0.0

        try:
            for prompt_text, comp_text in valid:
                step_started = time.monotonic()
                if used >= max_steps or (
                    deadline is not None and step_started + previous_step_seconds >= deadline
                ):
                    break
                prompt_msgs = [
                    {"role": "system", "content": task.system_prompt},
                    {"role": "user", "content": prompt_text},
                ]
                prompt_str = self.tokenizer.apply_chat_template(
                    prompt_msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                p_ids = _to_token_id_list(
                    self.tokenizer(prompt_str, add_special_tokens=False, truncation=False)["input_ids"]
                )
                c_ids = _to_token_id_list(
                    self.tokenizer(comp_text, add_special_tokens=False, truncation=False)["input_ids"]
                )
                if not p_ids or not c_ids:
                    continue
                if c_ids[-1] != eos_id:
                    c_ids.append(eos_id)
                if len(p_ids) + len(c_ids) > self.config.max_seq_length:
                    continue

                full_ids = p_ids + c_ids
                label_ids = ([-100] * len(p_ids)) + c_ids

                input_ids_t = torch.tensor([full_ids], dtype=torch.long, device=device)
                attn_mask_t = torch.ones_like(input_ids_t)
                labels_t = torch.tensor([label_ids], dtype=torch.long, device=device)

                optimizer.zero_grad(set_to_none=True)
                if device.type == "cuda":
                    amp_dtype = (
                        torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                    )
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        outputs = self.model(
                            input_ids=input_ids_t,
                            attention_mask=attn_mask_t,
                            labels=labels_t,
                        )
                else:
                    outputs = self.model(
                        input_ids=input_ids_t,
                        attention_mask=attn_mask_t,
                        labels=labels_t,
                    )
                loss = outputs.loss
                if loss is not None and torch.isfinite(loss):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable_params, 0.5)
                    optimizer.step()
                    if deadline is not None and device.type == "cuda":
                        torch.cuda.synchronize()
                    used += 1
                    if on_update is not None:
                        on_update(used)
                previous_step_seconds = time.monotonic() - step_started
        finally:
            optimizer.zero_grad(set_to_none=True)
            del optimizer
            self._cleanup_cuda()

        self.last_sft_examples = used
        return used

    def save_adapter(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(path))
        self.tokenizer.save_pretrained(str(path))

    def _cleanup_cuda(self) -> None:
        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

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

        v2_stats: dict[str, int] | None = None
        if precollected_rollouts is not None:
            informative_problems, _, v2_stats = filter_informative_rollouts(
                problems, precollected_rollouts
            )
            active_problems = (
                informative_problems if self.config.filter_zero_variance else list(problems)
            )
            if not active_problems:
                self.save_adapter(output_adapter_dir)
                self._cleanup_cuda()
                pre_tracker = RolloutTracker()
                for rec in precollected_rollouts:
                    pre_tracker.add(rec)
                summary = pre_tracker.summary()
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
                        "skipped_rl": 1.0,
                    }
                )
                return list(precollected_rollouts), summary

            effective_max_steps = (
                min(int(self.config.max_steps_per_gen), max(2, len(active_problems)))
                if self.config.filter_zero_variance
                else int(self.config.max_steps_per_gen)
            )
        else:
            active_problems = list(problems)
            if not active_problems:
                self.save_adapter(output_adapter_dir)
                summary = {
                    "mean_reward": 0.0,
                    "pass_rate": 0.0,
                    "num_rollouts": 0.0,
                    "sft_bridge_examples": float(sft_used),
                    "informative_problems": 0.0,
                    "zero_var_filtered": 0.0,
                    "all_passed": 0.0,
                    "all_failed": 0.0,
                    "effective_lr": float(effective_lr),
                    "effective_kl_beta": float(effective_kl_beta),
                    "lr_scale": round(float(lr_scale), 6),
                    "kl_scale": round(float(kl_scale), 6),
                }
                return [], summary
            effective_max_steps = int(self.config.max_steps_per_gen)

        import torch
        from datasets import Dataset  # type: ignore
        from trl import GRPOConfig, GRPOTrainer  # type: ignore

        self._set_training_mode()

        rows = [
            {
                "prompt": [
                    {"role": "system", "content": active_system_prompt},
                    {"role": "user", "content": p.prompt},
                ],
                "raw_prompt": p.prompt,
                "problem_id": p.id,
                "genome_id": p.genome_id or "",
                "metadata_json": json.dumps(p.metadata),
            }
            for p in active_problems
        ]
        dataset = Dataset.from_list(rows)
        tracker = RolloutTracker()

        def reward_func(
            completions: list[Any],
            prompts: list[Any] | None = None,
            raw_prompt: list[str] | None = None,
            problem_id: list[str] | None = None,
            genome_id: list[str] | None = None,
            metadata_json: list[str] | None = None,
            **kwargs: Any,
        ) -> list[float]:
            del kwargs
            n = len(completions)
            pids = problem_id or [f"prob_{i}" for i in range(n)]
            gids = genome_id or [""] * n
            m_jsons = metadata_json or ["{}"] * n
            prompt_list = raw_prompt if raw_prompt is not None else (prompts or [""] * n)

            scores: list[float] = []
            for comp, p_item, pid, gid, m_str in zip(
                completions, prompt_list, pids, gids, m_jsons
            ):
                comp_text = _extract_completion_text(comp)
                p_text = _extract_completion_text(p_item)
                meta = json.loads(m_str) if isinstance(m_str, str) else dict(m_str)
                res = task.verify(p_text, comp_text, meta)
                tracker.add(
                    RolloutRecord(
                        problem_id=str(pid),
                        genome_id=str(gid) if gid else None,
                        score=res.score,
                        passed=res.passed,
                        reason=res.reason,
                        prompt=p_text,
                        completion=comp_text,
                    )
                )
                scores.append(float(res.score))
            return scores

        grpo_init_params = set(inspect.signature(GRPOConfig.__init__).parameters.keys())
        num_gen = max(2, int(self.config.num_generations))

        if "generation_batch_size" in grpo_init_params:
            per_device_bs = 1
            grad_accum = num_gen
            gen_bs_kwargs = {"generation_batch_size": num_gen}
        else:
            per_device_bs = num_gen
            grad_accum = 1
            gen_bs_kwargs = {}

        bf16_ok = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
        raw_cfg = {
            "output_dir": str(output_adapter_dir / "_trl_work"),
            "learning_rate": effective_lr,
            "beta": effective_kl_beta,
            "adam_beta1": 0.9,
            "adam_beta2": 0.99,
            "weight_decay": 0.01,
            "warmup_ratio": 0.1,
            "lr_scheduler_type": "cosine",
            "logging_steps": 1,
            "optim": "paged_adamw_8bit",
            "per_device_train_batch_size": per_device_bs,
            "gradient_accumulation_steps": grad_accum,
            "num_generations": num_gen,
            "max_prompt_length": max(
                256, self.config.max_seq_length - self.config.max_completion_length
            ),
            "max_completion_length": self.config.max_completion_length,
            "max_steps": effective_max_steps,
            "max_grad_norm": 0.2,
            "remove_unused_columns": False,
            "use_vllm": self.config.use_vllm,
            "bf16": bf16_ok,
            "fp16": not bf16_ok,
            "report_to": "none",
            "seed": self.config.seed,
            **gen_bs_kwargs,
        }
        if self.grpo_observer is not None:
            # With two updates, warmup can consume the entire first step.
            raw_cfg.update(warmup_ratio=0.0, warmup_steps=0, lr_scheduler_type="constant")
        training_args = GRPOConfig(**_filter_kwargs_for_callable(GRPOConfig.__init__, raw_cfg))

        trainer_params = set(inspect.signature(GRPOTrainer.__init__).parameters.keys())
        tok_key = "processing_class" if "processing_class" in trainer_params else "tokenizer"
        trainer_kwargs = _filter_kwargs_for_callable(
            GRPOTrainer.__init__,
            {
                "model": self.model,
                tok_key: self.tokenizer,
                "reward_funcs": [reward_func],
                "args": training_args,
                "train_dataset": dataset,
            },
        )
        trainer = GRPOTrainer(**trainer_kwargs)
        if self.grpo_observer is not None:
            self.grpo_observer.observe_grpo(trainer)
        trainer.train()

        self.save_adapter(output_adapter_dir)
        del trainer
        self._cleanup_cuda()

        if precollected_rollouts is not None:
            merged_tracker = RolloutTracker()
            for rec in precollected_rollouts:
                merged_tracker.add(rec)
            for rec in tracker.records:
                merged_tracker.add(rec)
            assert v2_stats is not None
            summary = merged_tracker.summary()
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
                    "skipped_rl": 0.0,
                }
            )
            return merged_tracker.records, summary

        _, _, rl_stats = filter_informative_rollouts(problems, tracker.records)
        summary = tracker.summary()
        summary.update(
            {
                "sft_bridge_examples": float(sft_used),
                "informative_problems": float(rl_stats["informative_problems"]),
                "zero_var_filtered": float(rl_stats["zero_var_filtered"]),
                "all_passed": float(rl_stats["all_passed"]),
                "all_failed": float(rl_stats["all_failed"]),
                "effective_lr": float(effective_lr),
                "effective_kl_beta": float(effective_kl_beta),
                "lr_scale": round(float(lr_scale), 6),
                "kl_scale": round(float(kl_scale), 6),
                "skipped_rl": 0.0,
            }
        )
        return tracker.records, summary
