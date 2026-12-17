"""Fail-closed `Èṣù` reward math, multi-head reward scorer, and GRPO trainer."""

from __future__ import annotations

from typing import Any

from iwapele.reward.esu_gate import (
    CANONICAL_ETHICAL_HEADS,
    EsuWeightSpec,
    compute_effective_iba_gate,
    compute_esu_reward,
    compute_grpo_group_advantages,
    schulman_k3_kl,
    validate_esu_weights,
)

_LAZY_SUBMODULES: dict[str, tuple[str, str]] = {
    "EsuGRPOTrainer": ("iwapele.reward.grpo_trainer", "EsuGRPOTrainer"),
    "GRPOPromptItem": ("iwapele.reward.grpo_trainer", "GRPOPromptItem"),
    "GRPOStepResult": ("iwapele.reward.grpo_trainer", "GRPOStepResult"),
    "build_reward_annotation_samples": (
        "iwapele.reward.grpo_trainer",
        "build_reward_annotation_samples",
    ),
    "compute_grpo_policy_loss": ("iwapele.reward.grpo_trainer", "compute_grpo_policy_loss"),
    "default_deterministic_gate": ("iwapele.reward.grpo_trainer", "default_deterministic_gate"),
    "run_stage3_pipeline": ("iwapele.reward.grpo_trainer", "run_stage3_pipeline"),
    "EsuRewardHeads": ("iwapele.reward.heads", "EsuRewardHeads"),
    "EsuRewardModel": ("iwapele.reward.heads", "EsuRewardModel"),
    "RewardAnnotationSample": ("iwapele.reward.heads", "RewardAnnotationSample"),
    "RewardGateValidationResult": ("iwapele.reward.heads", "RewardGateValidationResult"),
    "RewardHeadOutputs": ("iwapele.reward.heads", "RewardHeadOutputs"),
    "compute_reward_model_loss": ("iwapele.reward.heads", "compute_reward_model_loss"),
    "evaluate_reward_model_gate": ("iwapele.reward.heads", "evaluate_reward_model_gate"),
    "prepare_reward_lora_backbone": ("iwapele.reward.heads", "prepare_reward_lora_backbone"),
    "train_reward_heads_on_vectors": ("iwapele.reward.heads", "train_reward_heads_on_vectors"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        import importlib

        mod_name, attr_name = _LAZY_SUBMODULES[name]
        mod = importlib.import_module(mod_name)
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CANONICAL_ETHICAL_HEADS",
    "EsuGRPOTrainer",
    "EsuRewardHeads",
    "EsuRewardModel",
    "EsuWeightSpec",
    "GRPOPromptItem",
    "GRPOStepResult",
    "RewardAnnotationSample",
    "RewardGateValidationResult",
    "RewardHeadOutputs",
    "build_reward_annotation_samples",
    "compute_effective_iba_gate",
    "compute_esu_reward",
    "compute_grpo_group_advantages",
    "compute_grpo_policy_loss",
    "compute_reward_model_loss",
    "default_deterministic_gate",
    "evaluate_reward_model_gate",
    "prepare_reward_lora_backbone",
    "run_stage3_pipeline",
    "schulman_k3_kl",
    "train_reward_heads_on_vectors",
    "validate_esu_weights",
]
