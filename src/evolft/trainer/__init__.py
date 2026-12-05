"""Continuous-FT trainers: Unsloth GRPO, DPO, SFT bridge, LoRA soup, and a CPU mock."""

from __future__ import annotations

from evolft.trainer.base import (
    BaseTrainer,
    RolloutTracker,
    compute_rollback_schedule,
    filter_informative_rollouts,
)
from evolft.trainer.mock import MockTrainer
from evolft.trainer.unsloth_dpo import UnslothDPOTrainer
from evolft.trainer.unsloth_grpo import UnslothGRPOTrainer
from evolft.types import RunConfig

__all__ = [
    "BaseTrainer",
    "MockTrainer",
    "RolloutTracker",
    "UnslothDPOTrainer",
    "UnslothGRPOTrainer",
    "build_trainer",
    "compute_rollback_schedule",
    "filter_informative_rollouts",
]


def build_trainer(config: RunConfig) -> BaseTrainer:
    """Factory creating the configured trainer backend."""
    if config.trainer == "mock":
        return MockTrainer(config)
    if config.trainer == "dpo":
        return UnslothDPOTrainer(config)
    return UnslothGRPOTrainer(config)
