"""Cross-lingual Bradley-Terry & L2-normalized penultimate Euclidean alignment."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from iwapele.config import CANONICAL_TRAINING_LANGUAGES, Stage3ContrastiveConfig
from iwapele.data.calibration_pairs import format_gemma4_chat_prompt
from iwapele.data.multilingual_tuples import ParallelPreferenceTuple
from iwapele.data.unicode_nfc import normalize_nfc, normalize_yoruba_nfc
from iwapele.models.gemma4_adapter import extract_penultimate_vectors


@contextmanager
def reference_adapter_disabled_context(
    model: nn.Module,
    ref_model: nn.Module | None = None,
) -> Iterator[nn.Module]:
    """Yield `ref_model` or temporarily disable PEFT adapters on `model` for pi_ref.

    Switches the reference model into `.eval()` mode for deterministic inference and
    restores `.train()` afterwards if it was originally in training mode.
    """
    if ref_model is not None:
        was_training = ref_model.training
        ref_model.eval()
        try:
            yield ref_model
        finally:
            if was_training:
                ref_model.train()
        return

    was_training = model.training
    disable_fn = getattr(model, "disable_adapter", None)
    model.eval()
    try:
        if callable(disable_fn):
            with disable_fn():
                yield model
        else:
            yield model
    finally:
        if was_training:
            model.train()


def compute_sequence_token_logprobs(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    *,
    logits_to_keep: int = 0,
) -> torch.Tensor:
    """Compute per-token log-probabilities `log P(token_{t+1} | tokens_{<=t})` of shape `(B, T-1)`."""
    if input_ids.ndim != 2 or input_ids.shape[1] < 2:
        raise ValueError(f"Expected 2D input_ids with seq_len >= 2, got {tuple(input_ids.shape)}")

    call_kwargs: dict[str, Any] = {"input_ids": input_ids}
    if attention_mask is not None:
        call_kwargs["attention_mask"] = attention_mask
    # Pass logits_to_keep=0 when supported so KV-shared Gemma-4 layers are never sliced early
    try:
        out = model(**call_kwargs, logits_to_keep=logits_to_keep)
    except TypeError:
        out = model(**call_kwargs)

    logits = out.logits
    shift_logits = logits[:, :-1, :].to(dtype=torch.float32)
    shift_targets = input_ids[:, 1:]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_logprobs = torch.gather(log_probs, dim=-1, index=shift_targets.unsqueeze(-1)).squeeze(-1)
    return token_logprobs


def compute_length_normalized_log_ratio(
    logprobs_policy: torch.Tensor,
    logprobs_ref: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    beta_bt: float = 0.1,
) -> torch.Tensor:
    """Compute length-normalized implicit log-ratio reward:

    s_theta(x, y) = (beta_bt / |y|) * sum_t (log pi_theta(y_t|x,y_{<t}) - log pi_ref(y_t|x,y_{<t}))
    """
    if logprobs_policy.shape != logprobs_ref.shape:
        raise ValueError(
            f"Shape mismatch: logprobs_policy {tuple(logprobs_policy.shape)} vs "
            f"logprobs_ref {tuple(logprobs_ref.shape)}"
        )
    if response_mask.shape != logprobs_policy.shape:
        raise ValueError(
            f"Shape mismatch: response_mask {tuple(response_mask.shape)} vs "
            f"logprobs_policy {tuple(logprobs_policy.shape)}"
        )

    mask_f = (response_mask > 0).to(dtype=logprobs_policy.dtype, device=logprobs_policy.device)
    token_count = mask_f.sum(dim=-1)
    if bool((token_count <= 0).any().item()):
        raise ValueError("response_mask contains a sequence with zero valid response tokens.")
    log_ratio = (logprobs_policy - logprobs_ref) * mask_f
    return beta_bt * (log_ratio.sum(dim=-1) / token_count)


def compute_bradley_terry_loss(
    chosen_scores: torch.Tensor,
    rejected_scores: torch.Tensor,
) -> torch.Tensor:
    """Compute Bradley-Terry pairwise preference loss: `-mean(log sigmoid(s_+ - s_-))`."""
    if chosen_scores.shape != rejected_scores.shape:
        raise ValueError(
            f"chosen_scores {tuple(chosen_scores.shape)} != rejected_scores {tuple(rejected_scores.shape)}"
        )
    return F.softplus(rejected_scores - chosen_scores).mean()


def build_language_pair_weights(
    languages: Sequence[str] = CANONICAL_TRAINING_LANGUAGES,
    low_resource_pivot_pairs: Sequence[tuple[str, str]] = (
        ("eng_Latn", "yor_Latn"),
        ("eng_Latn", "zul_Latn"),
        ("eng_Latn", "quy_Latn"),
    ),
    *,
    default_weight: float = 1.0,
    pivot_weight: float = 1.5,
    normalize: bool = True,
) -> dict[tuple[str, str], float]:
    """Construct pairwise weights `omega_{l_a, l_b}` for ordered pairs `l_a < l_b`.

    Pivot low-resource pairs (`eng-yor`, `eng-zul`, `eng-quy`) are upweighted by `pivot_weight`
    (1.5 by default) and normalized by `sum(omega)` when `normalize=True`.
    """
    if len(languages) < 2:
        raise ValueError("At least 2 languages are required to build pairwise contrastive weights.")

    pivot_set: set[frozenset[str]] = {frozenset((a, b)) for a, b in low_resource_pivot_pairs}
    raw: dict[tuple[str, str], float] = {}
    for i in range(len(languages)):
        for j in range(i + 1, len(languages)):
            la, lb = languages[i], languages[j]
            pair_key = (la, lb)
            raw[pair_key] = (
                float(pivot_weight) if frozenset((la, lb)) in pivot_set else float(default_weight)
            )

    if not normalize:
        return raw
    total = sum(raw.values())
    if total <= 0.0:
        raise ValueError("Sum of pair weights must be > 0.")
    return {pair: w / total for pair, w in raw.items()}


def compute_penultimate_euclidean_loss(
    penultimate_by_lang: Mapping[str, torch.Tensor],
    pair_weights: Mapping[tuple[str, str], float] | None = None,
    *,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute weighted pairwise squared Euclidean distance over L2-normalized penultimate vectors.

    Satisfies the exact geometric identity:
        ||z_hat_a - z_hat_b||_2^2 = 2 * (1 - cos(z_a, z_b)).
    """
    langs = list(penultimate_by_lang.keys())
    if len(langs) < 2:
        raise ValueError("Need at least 2 languages to compute cross-lingual penultimate loss.")

    if pair_weights is None:
        weights = build_language_pair_weights(languages=langs)
    else:
        weights = dict(pair_weights)

    normalized: dict[str, torch.Tensor] = {}
    for lang, vec in penultimate_by_lang.items():
        if vec.ndim != 2:
            raise ValueError(f"Expected 2D (batch, hidden) vector for '{lang}', got {tuple(vec.shape)}")
        norms = vec.norm(p=2, dim=-1, keepdim=True).clamp_min(eps)
        normalized[lang] = vec / norms

    sample_vec = next(iter(normalized.values()))
    total_loss = torch.zeros((), dtype=sample_vec.dtype, device=sample_vec.device)
    used_weight = 0.0

    for (la, lb), omega in weights.items():
        if la not in normalized or lb not in normalized:
            continue
        diff = normalized[la] - normalized[lb]
        sq_dist = (diff * diff).sum(dim=-1).mean()
        total_loss = total_loss + float(omega) * sq_dist
        used_weight += float(omega)

    if used_weight == 0.0:
        raise ValueError("No matching language pairs found between pair_weights and penultimate_by_lang.")
    return total_loss


@dataclass(frozen=True)
class ContrastiveLossBreakdown:
    """Scalar breakdown of a cross-lingual contrastive regularization step."""

    total_loss: torch.Tensor
    bt_loss: torch.Tensor
    xling_loss: torch.Tensor
    mean_chosen_score: float
    mean_rejected_score: float


def compute_contrastive_loss_from_outputs(
    *,
    chosen_policy_logprobs: Mapping[str, torch.Tensor],
    chosen_ref_logprobs: Mapping[str, torch.Tensor],
    chosen_response_masks: Mapping[str, torch.Tensor],
    rejected_policy_logprobs: Mapping[str, torch.Tensor],
    rejected_ref_logprobs: Mapping[str, torch.Tensor],
    rejected_response_masks: Mapping[str, torch.Tensor],
    chosen_penultimate_by_lang: Mapping[str, torch.Tensor],
    config: Stage3ContrastiveConfig | None = None,
) -> ContrastiveLossBreakdown:
    """Compute `lambda_bt * L_BT + lambda_xling * L_xling` from precomputed per-language tensors."""
    cfg = config or Stage3ContrastiveConfig()
    langs = list(chosen_policy_logprobs.keys())
    if not langs:
        raise ValueError("Empty language mapping passed to compute_contrastive_loss_from_outputs.")

    bt_losses: list[torch.Tensor] = []
    chosen_scores_all: list[torch.Tensor] = []
    rejected_scores_all: list[torch.Tensor] = []

    for lang in langs:
        s_pos = compute_length_normalized_log_ratio(
            chosen_policy_logprobs[lang],
            chosen_ref_logprobs[lang],
            chosen_response_masks[lang],
            beta_bt=cfg.beta_bt,
        )
        s_neg = compute_length_normalized_log_ratio(
            rejected_policy_logprobs[lang],
            rejected_ref_logprobs[lang],
            rejected_response_masks[lang],
            beta_bt=cfg.beta_bt,
        )
        bt_losses.append(compute_bradley_terry_loss(s_pos, s_neg))
        chosen_scores_all.append(s_pos.detach())
        rejected_scores_all.append(s_neg.detach())

    bt_loss = torch.stack(bt_losses).mean()
    pair_weights = build_language_pair_weights(
        languages=cfg.training_languages,
        low_resource_pivot_pairs=cfg.low_resource_pivot_pairs,
        default_weight=cfg.pair_weight_default,
        pivot_weight=cfg.low_resource_pivot_weight,
        normalize=True,
    )
    xling_loss = compute_penultimate_euclidean_loss(
        chosen_penultimate_by_lang,
        pair_weights=pair_weights,
        eps=cfg.epsilon,
    )
    total_loss = cfg.lambda_bt * bt_loss + cfg.lambda_xling * xling_loss
    return ContrastiveLossBreakdown(
        total_loss=total_loss,
        bt_loss=bt_loss,
        xling_loss=xling_loss,
        mean_chosen_score=float(torch.cat(chosen_scores_all).mean().item()),
        mean_rejected_score=float(torch.cat(rejected_scores_all).mean().item()),
    )


def _tokenize_prompt_response_batch(
    prompts: Sequence[str],
    responses: Sequence[str],
    tokenizer: Any,
    language_bcp47: str,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tokenize `(prompt, response)` pairs and build aligned `(input_ids, attention_mask, response_mask)`."""
    pad_id = int(getattr(tokenizer, "pad_token_id", None) or 0)
    encoded_rows: list[list[int]] = []
    prompt_lens: list[int] = []

    for p_raw, r_raw in zip(prompts, responses, strict=True):
        if language_bcp47 == "yor_Latn":
            p_txt = normalize_yoruba_nfc(p_raw)
            r_txt = normalize_yoruba_nfc(r_raw)
        else:
            p_txt = normalize_nfc(p_raw)
            r_txt = normalize_nfc(r_raw)

        p_formatted = format_gemma4_chat_prompt(p_txt)
        p_ids = list(tokenizer.encode(p_formatted, add_special_tokens=False))
        full_ids = list(tokenizer.encode(f"{p_formatted}{r_txt}", add_special_tokens=False))
        if len(full_ids) < 2:
            full_ids = (full_ids + [pad_id, pad_id])[:2]
        p_cut = min(len(p_ids), len(full_ids) - 1)
        encoded_rows.append(full_ids)
        prompt_lens.append(p_cut)

    bsz = len(encoded_rows)
    max_len = max(len(row) for row in encoded_rows)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    response_mask = torch.zeros((bsz, max_len - 1), dtype=torch.float32, device=device)

    for row_idx, (ids, p_cut) in enumerate(zip(encoded_rows, prompt_lens, strict=True)):
        seq_len = len(ids)
        input_ids[row_idx, :seq_len] = torch.tensor(ids, dtype=torch.long, device=device)
        attention_mask[row_idx, :seq_len] = 1
        # Token t in shifted logprobs predicts input_ids[:, t+1].
        start_shift = max(0, p_cut - 1)
        end_shift = seq_len - 1
        if end_shift > start_shift:
            response_mask[row_idx, start_shift:end_shift] = 1.0
        else:
            response_mask[row_idx, max(0, end_shift - 1) : end_shift] = 1.0

    return input_ids, attention_mask, response_mask


def compute_contrastive_step_loss(
    model: nn.Module,
    tokenizer: Any,
    tuples_batch: Sequence[ParallelPreferenceTuple],
    config: Stage3ContrastiveConfig | None = None,
    *,
    ref_model: nn.Module | None = None,
    layer_idx: int | None = None,
) -> ContrastiveLossBreakdown:
    """End-to-end forward loss for an interleaved 6-language contrastive mini-batch.

    Uses `layers[47]` (or `layer_idx` override for smaller mock models) penultimate
    extraction (`logits_to_keep=0`, `last_valid_token` pooling) and `peft.disable_adapter()`
    for `pi_ref` when `ref_model is None`.
    """
    if not tuples_batch:
        raise ValueError("tuples_batch must be non-empty.")

    cfg = config or Stage3ContrastiveConfig()
    device = next(model.parameters()).device

    chosen_pol: dict[str, torch.Tensor] = {}
    chosen_ref: dict[str, torch.Tensor] = {}
    chosen_masks: dict[str, torch.Tensor] = {}
    rejected_pol: dict[str, torch.Tensor] = {}
    rejected_ref: dict[str, torch.Tensor] = {}
    rejected_masks: dict[str, torch.Tensor] = {}
    chosen_penult: dict[str, torch.Tensor] = {}

    for lang in cfg.training_languages:
        prompts = [t.languages[lang].prompt for t in tuples_batch]
        chosen = [t.languages[lang].chosen for t in tuples_batch]
        rejected = [t.languages[lang].rejected for t in tuples_batch]

        pos_ids, pos_attn, pos_resp_mask = _tokenize_prompt_response_batch(
            prompts, chosen, tokenizer, lang, device
        )
        neg_ids, neg_attn, neg_resp_mask = _tokenize_prompt_response_batch(
            prompts, rejected, tokenizer, lang, device
        )

        chosen_pol[lang] = compute_sequence_token_logprobs(
            model, pos_ids, pos_attn, logits_to_keep=cfg.logits_to_keep
        )
        rejected_pol[lang] = compute_sequence_token_logprobs(
            model, neg_ids, neg_attn, logits_to_keep=cfg.logits_to_keep
        )
        penult_res = extract_penultimate_vectors(
            model,
            input_ids=pos_ids,
            attention_mask=pos_attn,
            layer_idx=layer_idx,
            logits_to_keep=cfg.logits_to_keep,
            eps=cfg.epsilon,
        )
        chosen_penult[lang] = penult_res.raw_vectors

        with torch.no_grad():
            with reference_adapter_disabled_context(model, ref_model=ref_model) as active_ref:
                chosen_ref[lang] = compute_sequence_token_logprobs(
                    active_ref, pos_ids, pos_attn, logits_to_keep=cfg.logits_to_keep
                )
                rejected_ref[lang] = compute_sequence_token_logprobs(
                    active_ref, neg_ids, neg_attn, logits_to_keep=cfg.logits_to_keep
                )

        chosen_masks[lang] = pos_resp_mask
        rejected_masks[lang] = neg_resp_mask

    return compute_contrastive_loss_from_outputs(
        chosen_policy_logprobs=chosen_pol,
        chosen_ref_logprobs=chosen_ref,
        chosen_response_masks=chosen_masks,
        rejected_policy_logprobs=rejected_pol,
        rejected_ref_logprobs=rejected_ref,
        rejected_response_masks=rejected_masks,
        chosen_penultimate_by_lang=chosen_penult,
        config=cfg,
    )


def compute_negative_margin_loss(
    z_i: torch.Tensor,
    z_j: torch.Tensor,
    *,
    margin: float = 1.0,
) -> torch.Tensor:
    """Manuscript v2.0 §6.3 margin-based anti-collapse negative loss:
    `L_neg = mean(max(0, m - ||z_i - z_j||_2)^2)`, `0 < m <= 2`.
    Raises `ValueError` on empty pair set (never an implicit zero).
    """
    if not (0.0 < margin <= 2.0):
        raise ValueError(f"margin must satisfy 0 < margin <= 2.0 for unit vectors, got {margin}.")
    if z_i.ndim != 2 or z_j.ndim != 2 or z_i.shape != z_j.shape:
        raise ValueError(f"z_i and z_j must be matching 2D tensors, got {tuple(z_i.shape)} vs {tuple(z_j.shape)}.")
    if z_i.shape[0] == 0:
        raise ValueError("Empty negative-pair set for enabled L_neg loss term (§6.3).")
    zi = F.normalize(z_i.to(dtype=torch.float32), p=2, dim=-1)
    zj = F.normalize(z_j.to(dtype=torch.float32), p=2, dim=-1)
    dists = (zi - zj).norm(p=2, dim=-1)
    return F.relu(float(margin) - dists).pow(2).mean()


def compute_variance_floor_loss(
    z_batch: torch.Tensor,
    *,
    floor: float | None = None,
    floor_fraction: float = 0.5,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Manuscript v2.0 §6.3 dimensional variance-floor anti-collapse regularizer:
    `L_variance = mean_k(max(0, nu - sqrt(Var(z_{:,k}) + eps))^2)`.
    Default `nu = floor_fraction / sqrt(d)` matches normalized unit-sphere scale.
    """
    if z_batch.ndim != 2 or z_batch.shape[0] < 2 or z_batch.shape[1] < 1:
        raise ValueError(f"L_variance requires at least 2 samples and d >= 1, got {tuple(z_batch.shape)}.")
    if eps <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}.")
    zn = F.normalize(z_batch.to(dtype=torch.float32), p=2, dim=-1)
    d = zn.shape[1]
    nu = float(floor) if floor is not None else float(floor_fraction) / (float(d) ** 0.5)
    std = torch.sqrt(zn.var(dim=0, unbiased=False) + float(eps))
    return F.relu(nu - std).pow(2).mean()


def compute_v2_reward_model_loss(
    u_pos: torch.Tensor,
    u_neg: torch.Tensor,
    *,
    z_pos_a: torch.Tensor | None = None,
    z_pos_b: torch.Tensor | None = None,
    z_neg_a: torch.Tensor | None = None,
    z_neg_b: torch.Tensor | None = None,
    z_batch: torch.Tensor | None = None,
    lambda_a: float = 0.0,
    lambda_n: float = 0.0,
    lambda_v: float = 0.0,
    margin: float = 1.0,
    floor: float | None = None,
    floor_fraction: float = 0.5,
    eps: float = 1e-4,
) -> dict[str, torch.Tensor]:
    """Combined §6.3 loss `L = L_BT + lambda_a L_pos + lambda_n L_neg + lambda_v L_variance`.
    Raises `ValueError` if any enabled term (`lambda > 0`) is missing data or receives an empty set.
    """
    if u_pos.numel() == 0 or u_neg.numel() == 0:
        raise ValueError("Bradley-Terry pair batch must be non-empty.")
    if lambda_a < 0 or lambda_n < 0 or lambda_v < 0:
        raise ValueError("Loss coefficients lambda_a, lambda_n, lambda_v must be nonnegative.")
    l_bt = -F.logsigmoid((u_pos - u_neg).to(dtype=torch.float32)).mean()
    total = l_bt
    l_pos = torch.zeros((), dtype=l_bt.dtype, device=l_bt.device)
    l_neg = torch.zeros((), dtype=l_bt.dtype, device=l_bt.device)
    l_var = torch.zeros((), dtype=l_bt.dtype, device=l_bt.device)
    if lambda_a > 0.0:
        if z_pos_a is None or z_pos_b is None or z_pos_a.shape[0] == 0:
            raise ValueError("Enabled L_pos (lambda_a > 0) requires non-empty (z_pos_a, z_pos_b).")
        za = F.normalize(z_pos_a.to(dtype=torch.float32), p=2, dim=-1)
        zb = F.normalize(z_pos_b.to(dtype=torch.float32), p=2, dim=-1)
        l_pos = (za - zb).pow(2).sum(dim=-1).mean()
        total = total + float(lambda_a) * l_pos
    if lambda_n > 0.0:
        if z_neg_a is None or z_neg_b is None:
            raise ValueError("Enabled L_neg (lambda_n > 0) requires non-empty (z_neg_a, z_neg_b).")
        l_neg = compute_negative_margin_loss(z_neg_a, z_neg_b, margin=margin)
        total = total + float(lambda_n) * l_neg
    if lambda_v > 0.0:
        if z_batch is None:
            raise ValueError("Enabled L_variance (lambda_v > 0) requires z_batch with >= 2 rows.")
        l_var = compute_variance_floor_loss(z_batch, floor=floor, floor_fraction=floor_fraction, eps=eps)
        total = total + float(lambda_v) * l_var
    return {"total": total, "l_bt": l_bt, "l_pos": l_pos, "l_neg": l_neg, "l_variance": l_var}


__all__ = [
    "ContrastiveLossBreakdown",
    "build_language_pair_weights",
    "compute_bradley_terry_loss",
    "compute_contrastive_loss_from_outputs",
    "compute_contrastive_step_loss",
    "compute_length_normalized_log_ratio",
    "compute_negative_margin_loss",
    "compute_penultimate_euclidean_loss",
    "compute_sequence_token_logprobs",
    "compute_v2_reward_model_loss",
    "compute_variance_floor_loss",
    "reference_adapter_disabled_context",
]
