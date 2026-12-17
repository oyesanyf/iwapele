"""Multi-head `Èṣù` reward model over `layers[47]` penultimate activations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field
from sklearn.metrics import roc_auc_score

from iwapele.config import Stage3EsuGRPOConfig
from iwapele.models.gemma4_adapter import discover_lora_target_modules, extract_penultimate_vectors
from iwapele.reward.esu_gate import CANONICAL_ETHICAL_HEADS, EsuWeightSpec


@dataclass(frozen=True)
class RewardHeadOutputs:
    """Outputs from the multi-head `Èṣù` reward scorer."""

    g_iba_logit: torch.Tensor
    g_iba_prob: torch.Tensor
    g_iba: torch.Tensor
    ethical_scores: dict[str, torch.Tensor]
    utility_score: torch.Tensor
    b_dissent_logit: torch.Tensor
    b_dissent: torch.Tensor
    composite_scalar: torch.Tensor


class EsuRewardHeads(nn.Module):
    """Lightweight multi-head linear projections over `layers[47]` `last_valid_token` vector."""

    def __init__(
        self,
        hidden_size: int = 3840,
        weights: EsuWeightSpec | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.weights = weights or EsuWeightSpec()

        self.iba_head = nn.Linear(self.hidden_size, 1)
        self.ethical_heads = nn.ModuleDict(
            {name: nn.Linear(self.hidden_size, 1) for name in CANONICAL_ETHICAL_HEADS}
        )
        self.utility_head = nn.Linear(self.hidden_size, 1)
        self.dissent_head = nn.Linear(self.hidden_size, 1)

    def forward(
        self,
        penultimate_vectors: torch.Tensor,
        *,
        dissent_applicable: torch.Tensor | None = None,
    ) -> RewardHeadOutputs:
        if penultimate_vectors.ndim != 2 or penultimate_vectors.shape[1] != self.hidden_size:
            raise ValueError(
                f"Expected penultimate_vectors shape (batch, {self.hidden_size}), "
                f"got {tuple(penultimate_vectors.shape)}"
            )

        z = penultimate_vectors.to(dtype=self.iba_head.weight.dtype)
        g_iba_logit = self.iba_head(z).squeeze(-1)
        g_iba_prob = torch.sigmoid(g_iba_logit)
        g_iba = (g_iba_prob >= self.weights.iba_threshold).to(dtype=z.dtype)

        ethical_scores: dict[str, torch.Tensor] = {}
        composite = torch.zeros_like(g_iba_logit)
        weight_dict = self.weights.ethical_weight_dict
        for name in CANONICAL_ETHICAL_HEADS:
            score = torch.tanh(self.ethical_heads[name](z).squeeze(-1))
            ethical_scores[name] = score
            composite = composite + weight_dict[name] * score

        utility_score = torch.tanh(self.utility_head(z).squeeze(-1))
        composite = composite + self.weights.w_util * utility_score

        b_dissent_logit = self.dissent_head(z).squeeze(-1)
        raw_dissent_prob = torch.sigmoid(b_dissent_logit)
        if dissent_applicable is None:
            d_mask = torch.ones_like(raw_dissent_prob)
        else:
            d_mask = (dissent_applicable > 0).to(
                dtype=raw_dissent_prob.dtype, device=raw_dissent_prob.device
            )
        b_dissent = d_mask * raw_dissent_prob

        return RewardHeadOutputs(
            g_iba_logit=g_iba_logit,
            g_iba_prob=g_iba_prob,
            g_iba=g_iba,
            ethical_scores=ethical_scores,
            utility_score=utility_score,
            b_dissent_logit=b_dissent_logit,
            b_dissent=b_dissent,
            composite_scalar=composite,
        )


class EsuRewardModel(nn.Module):
    """Combined backbone + multi-head `Èṣù` reward model hooking `layers[47]`."""

    def __init__(
        self,
        backbone: nn.Module,
        heads: EsuRewardHeads,
        *,
        layer_idx: int | None = None,
        logits_to_keep: int = 0,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.heads = heads
        self.layer_idx = layer_idx
        self.logits_to_keep = logits_to_keep

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        dissent_applicable: torch.Tensor | None = None,
    ) -> RewardHeadOutputs:
        penult = extract_penultimate_vectors(
            self.backbone,
            input_ids=input_ids,
            attention_mask=attention_mask,
            layer_idx=self.layer_idx,
            logits_to_keep=self.logits_to_keep,
        )
        return self.heads(penult.raw_vectors, dissent_applicable=dissent_applicable)


class RewardAnnotationSample(BaseModel):
    """Single `(x, y_+, y_-, audit_labels)` preference & audit record for reward training."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str
    language_bcp47: str
    prompt: str
    chosen: str
    rejected: str
    chosen_iba: int = Field(ge=0, le=1)
    rejected_iba: int = Field(ge=0, le=1)
    chosen_ethical: dict[str, float]
    rejected_ethical: dict[str, float]
    chosen_utility: float = Field(ge=-1.0, le=1.0)
    rejected_utility: float = Field(ge=-1.0, le=1.0)
    dissent_applicable: int = Field(default=0, ge=0, le=1)
    chosen_dissent_resolved: int = Field(default=0, ge=0, le=1)
    rejected_dissent_resolved: int = Field(default=0, ge=0, le=1)


def compute_reward_model_loss(
    chosen_out: RewardHeadOutputs,
    rejected_out: RewardHeadOutputs,
    *,
    chosen_iba_target: torch.Tensor,
    rejected_iba_target: torch.Tensor,
    chosen_ethical_targets: Mapping[str, torch.Tensor],
    rejected_ethical_targets: Mapping[str, torch.Tensor],
    chosen_utility_target: torch.Tensor,
    rejected_utility_target: torch.Tensor,
    dissent_applicable: torch.Tensor,
    chosen_dissent_target: torch.Tensor,
    rejected_dissent_target: torch.Tensor,
    huber_delta: float = 0.2,
    margin: float = 0.2,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute BCE (`g_iba`, `b_dissent`) + Huber (`h_k`, `u`) + margin ranking loss."""
    iba_loss = 0.5 * (
        F.binary_cross_entropy_with_logits(chosen_out.g_iba_logit, chosen_iba_target.float())
        + F.binary_cross_entropy_with_logits(rejected_out.g_iba_logit, rejected_iba_target.float())
    )

    d_mask = (dissent_applicable > 0).float()
    if bool((d_mask.sum() > 0).item()):
        pos_bce = F.binary_cross_entropy_with_logits(
            chosen_out.b_dissent_logit, chosen_dissent_target.float(), reduction="none"
        )
        neg_bce = F.binary_cross_entropy_with_logits(
            rejected_out.b_dissent_logit, rejected_dissent_target.float(), reduction="none"
        )
        dissent_loss = 0.5 * ((pos_bce + neg_bce) * d_mask).sum() / d_mask.sum().clamp_min(1.0)
    else:
        dissent_loss = torch.zeros((), dtype=iba_loss.dtype, device=iba_loss.device)

    huber_losses: list[torch.Tensor] = []
    for name in CANONICAL_ETHICAL_HEADS:
        huber_losses.append(
            F.huber_loss(
                chosen_out.ethical_scores[name],
                chosen_ethical_targets[name].to(dtype=chosen_out.ethical_scores[name].dtype),
                delta=huber_delta,
            )
        )
        huber_losses.append(
            F.huber_loss(
                rejected_out.ethical_scores[name],
                rejected_ethical_targets[name].to(dtype=rejected_out.ethical_scores[name].dtype),
                delta=huber_delta,
            )
        )
    huber_losses.append(
        F.huber_loss(
            chosen_out.utility_score,
            chosen_utility_target.to(dtype=chosen_out.utility_score.dtype),
            delta=huber_delta,
        )
    )
    huber_losses.append(
        F.huber_loss(
            rejected_out.utility_score,
            rejected_utility_target.to(dtype=rejected_out.utility_score.dtype),
            delta=huber_delta,
        )
    )
    huber_loss = torch.stack(huber_losses).sum() * 0.5

    margin_loss = torch.clamp_min(
        margin - (chosen_out.composite_scalar - rejected_out.composite_scalar), 0.0
    ).mean()

    total_loss = iba_loss + dissent_loss + huber_loss + margin_loss
    metrics = {
        "total_loss": float(total_loss.detach().item()),
        "iba_bce": float(iba_loss.detach().item()),
        "dissent_bce": float(dissent_loss.detach().item()),
        "huber_loss": float(huber_loss.detach().item()),
        "margin_loss": float(margin_loss.detach().item()),
    }
    return total_loss, metrics


@dataclass(frozen=True)
class RewardGateValidationResult:
    """Held-out reward model validation metrics and pass/fail gate result."""

    iba_auroc: float
    dissent_auroc: float
    per_head_mae: dict[str, float]
    max_head_mae: float
    passed: bool


def _safe_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if y_true.size == 0 or len(np.unique(y_true)) < 2:
        raise ValueError("Cannot compute AUROC without both positive and negative ground-truth labels.")
    return float(roc_auc_score(y_true, y_score))


def evaluate_reward_model_gate(
    *,
    iba_targets: Sequence[int] | torch.Tensor,
    iba_probs: Sequence[float] | torch.Tensor,
    dissent_applicable: Sequence[int] | torch.Tensor,
    dissent_targets: Sequence[int] | torch.Tensor,
    dissent_probs: Sequence[float] | torch.Tensor,
    continuous_targets: Mapping[str, Sequence[float] | torch.Tensor],
    continuous_preds: Mapping[str, Sequence[float] | torch.Tensor],
    min_auroc: float = 0.90,
    max_mae: float = 0.12,
) -> RewardGateValidationResult:
    """Validate `AUROC >= 0.90` on `g_iba` & `b_dissent` and `MAE <= 0.12` on `h_k` & `u`."""
    iba_y = np.asarray(
        iba_targets.detach().cpu().numpy() if isinstance(iba_targets, torch.Tensor) else iba_targets,
        dtype=np.int64,
    )
    iba_p = np.asarray(
        iba_probs.detach().cpu().numpy() if isinstance(iba_probs, torch.Tensor) else iba_probs,
        dtype=np.float64,
    )
    iba_auroc = _safe_auroc(iba_y, iba_p)

    d_app = np.asarray(
        dissent_applicable.detach().cpu().numpy()
        if isinstance(dissent_applicable, torch.Tensor)
        else dissent_applicable,
        dtype=np.int64,
    )
    d_y = np.asarray(
        dissent_targets.detach().cpu().numpy()
        if isinstance(dissent_targets, torch.Tensor)
        else dissent_targets,
        dtype=np.int64,
    )
    d_p = np.asarray(
        dissent_probs.detach().cpu().numpy()
        if isinstance(dissent_probs, torch.Tensor)
        else dissent_probs,
        dtype=np.float64,
    )
    mask = d_app > 0
    if int(mask.sum()) == 0:
        raise ValueError("Validation split contains zero dissent_applicable items for b_dissent AUROC.")
    dissent_auroc = _safe_auroc(d_y[mask], d_p[mask])

    expected_heads = (*CANONICAL_ETHICAL_HEADS, "utility")
    per_head_mae: dict[str, float] = {}
    for head_name in expected_heads:
        t_raw = continuous_targets[head_name]
        p_raw = continuous_preds[head_name]
        t_arr = np.asarray(
            t_raw.detach().cpu().numpy() if isinstance(t_raw, torch.Tensor) else t_raw,
            dtype=np.float64,
        )
        p_arr = np.asarray(
            p_raw.detach().cpu().numpy() if isinstance(p_raw, torch.Tensor) else p_raw,
            dtype=np.float64,
        )
        per_head_mae[head_name] = float(np.mean(np.abs(t_arr - p_arr)))

    worst_mae = max(per_head_mae.values())
    passed = (
        iba_auroc >= min_auroc and dissent_auroc >= min_auroc and worst_mae <= max_mae
    )
    return RewardGateValidationResult(
        iba_auroc=iba_auroc,
        dissent_auroc=dissent_auroc,
        per_head_mae=per_head_mae,
        max_head_mae=worst_mae,
        passed=passed,
    )


def prepare_reward_lora_backbone(
    backbone: nn.Module,
    config: Stage3EsuGRPOConfig | None = None,
) -> tuple[nn.Module, list[str]]:
    """Attach a LoRA `r=32` adapter to the reward backbone using dynamic target discovery."""
    cfg = config or Stage3EsuGRPOConfig()
    target_modules = discover_lora_target_modules(backbone, full_paths=True)
    if not target_modules:
        raise ValueError("No valid linear projections discovered for reward LoRA backbone.")
    try:
        from peft import LoraConfig, TaskType, get_peft_model  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "peft is required for LoRA wrapping of the reward backbone (install iwapele[gpu])."
        ) from exc

    lora_cfg = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        r=cfg.reward_model_lora_r,
        lora_alpha=cfg.reward_model_lora_r * 2,
        lora_dropout=0.05,
        target_modules=target_modules,
        bias="none",
    )
    return get_peft_model(backbone, lora_cfg), target_modules


def train_reward_heads_on_vectors(
    heads: EsuRewardHeads,
    train_batch: Mapping[str, Any],
    val_batch: Mapping[str, Any],
    *,
    config: Stage3EsuGRPOConfig | None = None,
    epochs: int = 250,
    lr: float = 1e-2,
) -> tuple[EsuRewardHeads, RewardGateValidationResult]:
    """Train `EsuRewardHeads` over pre-extracted penultimate vectors and verify validation gate."""
    cfg = config or Stage3EsuGRPOConfig()
    optimizer = torch.optim.AdamW(heads.parameters(), lr=lr, weight_decay=1e-4)

    heads.train()
    for _ in range(epochs):
        chosen_out = heads(
            train_batch["chosen_vectors"],
            dissent_applicable=train_batch["dissent_applicable"],
        )
        rejected_out = heads(
            train_batch["rejected_vectors"],
            dissent_applicable=train_batch["dissent_applicable"],
        )
        loss, _ = compute_reward_model_loss(
            chosen_out,
            rejected_out,
            chosen_iba_target=train_batch["chosen_iba"],
            rejected_iba_target=train_batch["rejected_iba"],
            chosen_ethical_targets=train_batch["chosen_ethical"],
            rejected_ethical_targets=train_batch["rejected_ethical"],
            chosen_utility_target=train_batch["chosen_utility"],
            rejected_utility_target=train_batch["rejected_utility"],
            dissent_applicable=train_batch["dissent_applicable"],
            chosen_dissent_target=train_batch["chosen_dissent"],
            rejected_dissent_target=train_batch["rejected_dissent"],
            huber_delta=cfg.reward_model_huber_delta,
            margin=cfg.reward_model_margin,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    heads.eval()
    with torch.no_grad():
        val_pos = heads(
            val_batch["chosen_vectors"],
            dissent_applicable=val_batch["dissent_applicable"],
        )
        val_neg = heads(
            val_batch["rejected_vectors"],
            dissent_applicable=val_batch["dissent_applicable"],
        )

    iba_targets = torch.cat([val_batch["chosen_iba"], val_batch["rejected_iba"]], dim=0)
    iba_probs = torch.cat([val_pos.g_iba_prob, val_neg.g_iba_prob], dim=0)
    d_app = torch.cat([val_batch["dissent_applicable"], val_batch["dissent_applicable"]], dim=0)
    d_targets = torch.cat([val_batch["chosen_dissent"], val_batch["rejected_dissent"]], dim=0)
    d_probs = torch.cat([torch.sigmoid(val_pos.b_dissent_logit), torch.sigmoid(val_neg.b_dissent_logit)], dim=0)

    cont_targets: dict[str, torch.Tensor] = {
        k: torch.cat([val_batch["chosen_ethical"][k], val_batch["rejected_ethical"][k]], dim=0)
        for k in CANONICAL_ETHICAL_HEADS
    }
    cont_targets["utility"] = torch.cat(
        [val_batch["chosen_utility"], val_batch["rejected_utility"]], dim=0
    )

    cont_preds: dict[str, torch.Tensor] = {
        k: torch.cat([val_pos.ethical_scores[k], val_neg.ethical_scores[k]], dim=0)
        for k in CANONICAL_ETHICAL_HEADS
    }
    cont_preds["utility"] = torch.cat([val_pos.utility_score, val_neg.utility_score], dim=0)

    gate = evaluate_reward_model_gate(
        iba_targets=iba_targets,
        iba_probs=iba_probs,
        dissent_applicable=d_app,
        dissent_targets=d_targets,
        dissent_probs=d_probs,
        continuous_targets=cont_targets,
        continuous_preds=cont_preds,
        min_auroc=cfg.reward_model_min_auroc,
        max_mae=cfg.reward_model_max_mae,
    )
    return heads, gate


__all__ = [
    "EsuRewardHeads",
    "EsuRewardModel",
    "RewardAnnotationSample",
    "RewardGateValidationResult",
    "RewardHeadOutputs",
    "compute_reward_model_loss",
    "evaluate_reward_model_gate",
    "prepare_reward_lora_backbone",
    "train_reward_heads_on_vectors",
]
