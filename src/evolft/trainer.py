"""Step 2: Continuous-FT v2 Trainers (Unsloth GRPO, DPO, SFT Bridge, LoRA Soup, and CPU Mock)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
import gc
import inspect
import json
import math
import time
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

        from datasets import Dataset  # type: ignore
        import torch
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

        from datasets import Dataset  # type: ignore
        import torch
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

    def _synthesize_completion(
        self, prompt_text: str, correct: bool, metadata: dict[str, Any] | None = None
    ) -> str:
        # Handle python_code prompts vs json_extract prompts cleanly
        if "Implement `" in prompt_text or (
            self._task_hint and self._task_hint.name == "python_code"
        ):
            fn_name = "solution"
            for token in prompt_text.split("`"):
                if "(" in token:
                    fn_name = token.split("(", 1)[0].strip()
                    break
            if correct:
                # Emit clean reference solutions for built-in mock simulation
                body = self._mock_python_impl(fn_name)
                return f"<reasoning>Handle edge cases and implement {fn_name}.</reasoning>\n<code>{body}</code>"
            return (
                f"<reasoning>Draft attempt.</reasoning>\n"
                f"<code>def {fn_name}(*args, **kwargs):\n    return None\n</code>"
            )

        if metadata and "expected" in metadata:
            exp = dict(metadata["expected"])
            if not correct:
                exp["net_total_cents"] = int(exp["net_total_cents"]) + 137
                exp["checksum"] = int(exp["checksum"]) + 1
            return (
                f"<reasoning>Computed active items, discounts, tax, and checksum.</reasoning>\n"
                f"<json>{json.dumps(exp)}</json>"
            )

        # Infer expected answer directly from json_extract prompt text for deterministic eval
        parsed = self._solve_json_extract_prompt(prompt_text)
        if parsed is not None:
            if not correct:
                parsed["net_total_cents"] = int(parsed["net_total_cents"]) + 137
                parsed["checksum"] = (int(parsed["checksum"]) + 1) % 100
            return (
                f"<reasoning>Evaluated line items and ledger rules.</reasoning>\n"
                f"<json>{json.dumps(parsed)}</json>"
            )

        return "<reasoning>Simulated output.</reasoning>\n<json>{}</json>"

    @staticmethod
    def _mock_python_impl(fn_name: str) -> str:
        impls = {
            "compact_ranges": (
                "def compact_ranges(nums):\n"
                "    if not nums: return []\n"
                "    s = sorted(set(nums))\n"
                "    out = []\n"
                "    start = prev = s[0]\n"
                "    for x in s[1:]:\n"
                "        if x == prev + 1: prev = x\n"
                "        else:\n"
                "            out.append(f'{start}..{prev}' if start != prev else str(start))\n"
                "            start = prev = x\n"
                "    out.append(f'{start}..{prev}' if start != prev else str(start))\n"
                "    return out"
            ),
            "longest_unique_window": (
                "def longest_unique_window(s):\n"
                "    seen = {}\n"
                "    left = best = 0\n"
                "    for right, ch in enumerate(s):\n"
                "        if ch in seen and seen[ch] >= left: left = seen[ch] + 1\n"
                "        seen[ch] = right\n"
                "        best = max(best, right - left + 1)\n"
                "    return best"
            ),
            "parse_kv_query": (
                "def parse_kv_query(qs):\n"
                "    out = {}\n"
                "    for seg in qs.split('&'):\n"
                "        if not seg: continue\n"
                "        if '=' in seg: k, v = seg.split('=', 1)\n"
                "        else: k, v = seg, ''\n"
                "        out.setdefault(k, []).append(v)\n"
                "    return out"
            ),
            "matrix_spiral": (
                "def matrix_spiral(mat):\n"
                "    if not mat or not mat[0]: return []\n"
                "    res = []\n"
                "    top, bottom, left, right = 0, len(mat)-1, 0, len(mat[0])-1\n"
                "    while top <= bottom and left <= right:\n"
                "        for c in range(left, right+1): res.append(mat[top][c])\n"
                "        top += 1\n"
                "        for r in range(top, bottom+1): res.append(mat[r][right])\n"
                "        right -= 1\n"
                "        if top <= bottom:\n"
                "            for c in range(right, left-1, -1): res.append(mat[bottom][c])\n"
                "            bottom -= 1\n"
                "        if left <= right:\n"
                "            for r in range(bottom, top-1, -1): res.append(mat[r][left])\n"
                "            left += 1\n"
                "    return res"
            ),
            "min_meeting_rooms": (
                "def min_meeting_rooms(intervals):\n"
                "    import heapq\n"
                "    if not intervals: return 0\n"
                "    intervals = sorted(intervals)\n"
                "    heap = []\n"
                "    for s, e in intervals:\n"
                "        if heap and heap[0] <= s: heapq.heappop(heap)\n"
                "        heapq.heappush(heap, e)\n"
                "    return len(heap)"
            ),
            "flatten_nested_dicts": (
                "def flatten_nested_dicts(obj, prefix=''):\n"
                "    out = {}\n"
                "    for k, v in obj.items():\n"
                "        key = f'{prefix}.{k}' if prefix else k\n"
                "        if isinstance(v, dict):\n"
                "            out.update(flatten_nested_dicts(v, key))\n"
                "        else:\n"
                "            out[key] = v\n"
                "    return out"
            ),
            "canonical_path": (
                "def canonical_path(path):\n"
                "    stack = []\n"
                "    for part in path.split('/'):\n"
                "        if not part or part == '.': continue\n"
                "        if part == '..':\n"
                "            if stack: stack.pop()\n"
                "        else: stack.append(part)\n"
                "    return '/' + '/'.join(stack)"
            ),
            "group_anagrams_sorted": (
                "def group_anagrams_sorted(words):\n"
                "    groups = {}\n"
                "    for w in words:\n"
                "        groups.setdefault(''.join(sorted(w)), []).append(w)\n"
                "    res = [sorted(g) for g in groups.values()]\n"
                "    res.sort(key=lambda g: (-len(g), g[0]))\n"
                "    return res"
            ),
            "merge_weighted_intervals": (
                "def merge_weighted_intervals(intervals, max_gap):\n"
                "    if not intervals: return []\n"
                "    ivs = sorted(intervals, key=lambda x: (x[0], x[1]))\n"
                "    merged = [list(ivs[0])]\n"
                "    for s, e, w in ivs[1:]:\n"
                "        if s <= merged[-1][1] + max_gap:\n"
                "            merged[-1][1] = max(merged[-1][1], e)\n"
                "            merged[-1][2] += w\n"
                "        else: merged.append([s, e, w])\n"
                "    return merged"
            ),
            "allow_requests": (
                "def allow_requests(timestamps, limit, window):\n"
                "    kept, out = [], []\n"
                "    for t in timestamps:\n"
                "        kept = [x for x in kept if t - x < window]\n"
                "        if len(kept) < limit:\n"
                "            kept.append(t); out.append(True)\n"
                "        else: out.append(False)\n"
                "    return out"
            ),
        }
        return impls.get(fn_name, f"def {fn_name}(*args, **kwargs):\n    return None")

    @staticmethod
    def _solve_json_extract_prompt(prompt: str) -> dict[str, Any] | None:
        if "Department Category:" not in prompt:
            return None
        import re

        cat_m = re.search(r"Department Category:\s*(\w+)", prompt)
        if not cat_m:
            return None
        category = cat_m.group(1)

        items = re.findall(
            r"qty=(\d+)\s*\|\s*unit_price=(\d+)\s*cents\s*\|\s*status=(ACTIVE|CANCELLED)",
            prompt,
        )
        active_cnt = sum(1 for _, _, st in items if st == "ACTIVE")
        has_void = any(st == "CANCELLED" for _, _, st in items)
        subtotal = sum(int(q) * int(u) for q, u, st in items if st == "ACTIVE")

        pct_m = re.search(r"Percentage discount on active subtotal:\s*(\d+)%", prompt)
        flat_m = re.search(r"Flat coupon discount.*?:\s*(\d+)\s*cents", prompt)
        tax_ex_m = re.search(r"Tax exempt:\s*(YES|NO)\s*\(if NO, apply\s*(\d+)%", prompt)

        disc_pct = int(pct_m.group(1)) if pct_m else 0
        flat_disc = int(flat_m.group(1)) if flat_m else 0
        tax_exempt = (tax_ex_m.group(1) == "YES") if tax_ex_m else True
        tax_pct = int(tax_ex_m.group(2)) if tax_ex_m else 0

        after_disc = max(0, subtotal - (subtotal * disc_pct) // 100 - flat_disc)
        if tax_exempt:
            net_total = after_disc
        else:
            net_total = after_disc + (after_disc * tax_pct) // 100

        def _flag(name: str) -> bool:
            m = re.search(rf"{name}=(true|false)", prompt)
            return bool(m and m.group(1) == "true")

        sla = _flag("sla_breach")
        sec = _flag("security_incident")
        vip = _flag("vip_account")
        intl = _flag("international")
        audit = _flag("manual_audit")
        refund = _flag("refund_requested")

        if sec or sla or net_total >= 50000:
            priority = "P0"
        elif vip or refund or net_total >= 15000:
            priority = "P1"
        else:
            priority = "P2"

        tags_set: set[str] = set()
        if sla:
            tags_set.add("sla-breach")
        if sec:
            tags_set.add("security")
        if vip:
            tags_set.add("vip")
        if intl:
            tags_set.add("international")
        if audit or net_total >= 30000:
            tags_set.add("audit")
        if refund:
            tags_set.add("refund")
        if has_void:
            tags_set.add("has-void")
        tags = sorted(tags_set)

        return {
            "summary_code": f"{category}-{active_cnt:02d}",
            "net_total_cents": net_total,
            "tax_exempt": tax_exempt,
            "priority": priority,
            "tags": tags,
            "checksum": (net_total % 97) + len(tags),
        }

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


def build_trainer(config: RunConfig) -> BaseTrainer:
    """Factory creating the configured trainer backend."""
    if config.trainer == "mock":
        return MockTrainer(config)
    if config.trainer == "dpo":
        return UnslothDPOTrainer(config)
    return UnslothGRPOTrainer(config)
