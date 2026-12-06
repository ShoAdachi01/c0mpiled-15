"""Core data models, configuration, and TaskSpec plugin contract for evolft."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable


@dataclass
class Problem:
    """Single prompt/task instance fed into generation, training, or holdout eval."""

    id: str
    prompt: str
    metadata: dict[str, Any] = field(default_factory=dict)
    source_seed_id: str | None = None
    genome_id: str | None = None
    is_replay: bool = False
    source_kind: str = "seed"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Problem:
        return cls(
            id=str(data["id"]),
            prompt=str(data["prompt"]),
            metadata=dict(data.get("metadata", {})),
            source_seed_id=data.get("source_seed_id"),
            genome_id=data.get("genome_id"),
            is_replay=bool(data.get("is_replay", False)),
            source_kind=str(data.get("source_kind", "replay" if data.get("is_replay") else "seed")),
        )


@dataclass
class VerifyResult:
    """Normalized verification output returned by any TaskSpec plugin."""

    passed: bool
    score: float
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)
    stage_reached: str = "deterministic"

    def __post_init__(self) -> None:
        self.score = max(0.0, min(1.0, float(self.score)))


@dataclass
class RolloutRecord:
    """Outcome of a single sampled completion evaluated during exploration or training."""

    problem_id: str
    genome_id: str | None
    score: float
    passed: bool
    reason: str = ""
    prompt: str = ""
    completion: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RolloutRecord:
        return cls(
            problem_id=str(data["problem_id"]),
            genome_id=data.get("genome_id"),
            score=float(data["score"]),
            passed=bool(data["passed"]),
            reason=str(data.get("reason", "")),
            prompt=str(data.get("prompt", "")),
            completion=str(data.get("completion", "")),
        )


@dataclass
class EvalGateDecision:
    """Outcome of Two-Tier Non-Regression Eval Gate + LoRA interpolation search."""

    promoted: bool
    selected_alpha: float
    challenger_score: float
    challenger_pass_rate: float
    effective_score: float
    effective_pass_rate: float
    anchor_regressions: int = 0
    anchor_total: int = 0
    audit_score: float | None = None
    audit_pass_rate: float | None = None
    reason: str = ""
    alpha_trials: list[dict[str, float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvalGateDecision:
        return cls(
            promoted=bool(data["promoted"]),
            selected_alpha=float(data.get("selected_alpha", 1.0 if data.get("promoted") else 0.0)),
            challenger_score=float(data["challenger_score"]),
            challenger_pass_rate=float(data.get("challenger_pass_rate", 0.0)),
            effective_score=float(data.get("effective_score", data["challenger_score"])),
            effective_pass_rate=float(
                data.get("effective_pass_rate", data.get("challenger_pass_rate", 0.0))
            ),
            anchor_regressions=int(data.get("anchor_regressions", 0)),
            anchor_total=int(data.get("anchor_total", 0)),
            audit_score=(
                None if data.get("audit_score") is None else float(data["audit_score"])
            ),
            audit_pass_rate=(
                None if data.get("audit_pass_rate") is None else float(data["audit_pass_rate"])
            ),
            reason=str(data.get("reason", "")),
            alpha_trials=list(data.get("alpha_trials", [])),
        )


@dataclass
class GenerationRecord:
    """One exploration cycle and its optional fine-tuning outcome."""

    generation: int
    timestamp: str
    trainer_mode: str
    model_name: str
    num_train_problems: int
    train_mean_reward: float
    train_pass_rate: float
    champion_score_before: float
    challenger_score: float | None
    promoted: bool
    adapter_path: str | None = None
    top_failure_reasons: list[tuple[str, int]] = field(default_factory=list)
    duration_sec: float = 0.0
    challenger_pass_rate: float | None = None
    effective_score: float | None = None
    selected_alpha: float = 0.0
    gate_reason: str = ""
    anchor_regressions: int = 0
    audit_score: float | None = None
    informative_problems: int = 0
    zero_var_filtered: int = 0
    sft_bridge_examples: int = 0
    rollback_streak: int = 0
    explore_rounds: int = 0
    explored_problems: int = 0
    frontier_passed: int = 0
    dropped_proposals: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GenerationRecord:
        fields = {key: value for key, value in data.items() if key in cls.__dataclass_fields__}
        fields["top_failure_reasons"] = [
            (str(reason), int(count)) for reason, count in data.get("top_failure_reasons", [])
        ]
        return cls(**fields)


@dataclass
class RunConfig:
    """Exploration, training, and promotion settings for one champion."""

    task: str = "power_pcb"
    model_name: str = "unsloth/Qwen2.5-14B-Instruct-bnb-4bit"
    trainer: Literal["grpo", "dpo", "mock"] = "grpo"
    generations: int = 3
    problems_per_gen: int = 8
    replay_ratio: float = 0.20
    num_generations: int = 4
    max_steps_per_gen: int = 8
    learning_rate: float = 5e-6
    lora_rank: int = 32
    max_seq_length: int = 2048
    max_completion_length: int = 1024
    min_promotion_delta: float = 0.0
    holdout_limit: int | None = None
    use_vllm: bool = False
    run_dir: str = "runs/default"
    seed: int = 42

    frontier_base_url: str | None = None
    frontier_model: str | None = None
    openrouter_distillation_provider: str | None = None
    frontier_api_key: str | None = field(default=None, repr=False)
    frontier_retries: int = 2
    enable_frontier_judge: bool = False
    sft_score_margin: float = 0.15
    min_grpo_problems: int = 2
    min_sft_examples: int = 2
    max_explore_rounds_per_cycle: int = 4

    filter_zero_variance: bool = True
    enable_sft_bridge: bool = True
    kl_beta: float = 0.04
    interpolation_alphas: list[float] = field(default_factory=lambda: [1.0, 0.5, 0.25])
    audit_every_n_gens: int = 2
    max_anchor_regressions: int = 0

    def __post_init__(self) -> None:
        for name in (
            "problems_per_gen", "num_generations", "min_grpo_problems",
            "min_sft_examples", "max_explore_rounds_per_cycle",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.frontier_retries < 0:
            raise ValueError("frontier_retries must be nonnegative")
        if self.openrouter_distillation_provider is not None and (
            not self.openrouter_distillation_provider.strip()
            or (self.frontier_base_url or "").rstrip("/") != "https://openrouter.ai/api/v1"
            or not self.frontier_model
        ):
            raise ValueError("OpenRouter distillation routing requires a provider, model, and OpenRouter base URL")
        for name in ("replay_ratio", "sft_score_margin"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be between 0 and 1")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("frontier_api_key")
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunConfig:
        fields = {key: value for key, value in data.items() if key in cls.__dataclass_fields__}
        if fields.get("interpolation_alphas") is not None:
            fields["interpolation_alphas"] = [float(alpha) for alpha in fields["interpolation_alphas"]]
        return cls(**fields)


@runtime_checkable
class TaskSpec(Protocol):
    """Plugin interface defining a domain's seeds, holdout eval, and verifier."""

    name: str
    description: str
    system_prompt: str

    def get_seeds(self) -> list[Problem]:
        """Return seed problems used for Frontier proposals and replay."""
        ...

    def get_holdout(self) -> list[Problem]:
        """Return fixed holdout benchmark problems for the Eval Gate."""
        ...

    def verify(
        self, prompt: str, completion: str, metadata: dict[str, Any]
    ) -> VerifyResult:
        """Score a candidate completion in [0.0, 1.0] and determine pass/fail."""
        ...

    # Optional: `mock_completion(prompt, metadata, correct) -> str | None` lets MockTrainer
    # produce a right or wrong answer for CPU dry runs and tests.
