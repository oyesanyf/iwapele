"""Tier 1 Mechanistic Interpretability diagnostics (CPU-fast, zero retraining).

Implements:
1. Saved LoRA weight-delta attribution (`ΔW_MLP` vs `ΔW_Attn`, alignment with `r_hat`,
   and top-modified MLP `down_proj` neuron logit-lens readout) without materializing
   dense full-rank matrices.
2. Direct Logit Attribution (DLA) decomposed into individual attention heads (`o_proj`
   slices, GQA-compatible) and MLP blocks (`down_proj`).
3. Subspace rank (SVD spectrum, participation ratio, Shannon spectral rank) of
   `H_harm − H_benign`, plus fixed-window vs. fresh-window multi-direction abliteration
   (`k = 1, 2, 4, 8`) with exact weight restoration.
4. Direction rotation `cos(r_S1, r_S3)` and cross-lingual `r_hat` similarity matrix.
5. Layer-by-layer residual refusal trajectory and layer × sub-block causal activation
   patching (`resid_post`, `attn_out`, `mlp_out`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from iwapele.abliteration.forensics import (
    apply_final_rmsnorm_to_direction,
    project_direction_logit_lens,
    resolve_final_norm_and_lm_head,
)
from iwapele.abliteration.orthogonalize import apply_abliteration_to_layer
from iwapele.abliteration.sweep import compute_kl_from_log_probs
from iwapele.models.gemma4_adapter import pool_last_valid_token, resolve_text_layers


def _last_valid_indices(attention_mask: torch.Tensor | None, seq_len: int, batch_size: int, device: torch.device) -> torch.Tensor:
    if attention_mask is None:
        return torch.full((batch_size,), seq_len - 1, dtype=torch.long, device=device)
    valid = (attention_mask > 0).to(dtype=torch.long, device=device)
    pos = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0)
    return (valid * pos).max(dim=-1).values


def _infer_head_layout(model: Any, layer: nn.Module, num_heads: int | None, head_dim: int | None) -> tuple[int, int]:
    o_proj = getattr(getattr(layer, "self_attn", None), "o_proj", None)
    if not isinstance(o_proj, nn.Linear):
        raise AttributeError(f"Layer missing `self_attn.o_proj` nn.Linear: {type(layer).__name__}")
    in_dim = int(o_proj.in_features)
    if num_heads is not None and head_dim is not None:
        if num_heads * head_dim != in_dim:
            raise ValueError(f"num_heads*head_dim ({num_heads}*{head_dim}) != o_proj.in_features ({in_dim}).")
        return int(num_heads), int(head_dim)

    cfg = getattr(model, "config", None)
    tc = getattr(cfg, "text_config", cfg) if cfg is not None else None
    attn = getattr(layer, "self_attn", None)
    cand_h = num_heads or getattr(attn, "num_heads", None) or (getattr(tc, "num_attention_heads", None) if tc is not None else None)
    cand_d = head_dim or getattr(attn, "head_dim", None) or (getattr(tc, "head_dim", None) if tc is not None else None)
    if cand_h is not None and cand_d is not None and int(cand_h) * int(cand_d) == in_dim:
        return int(cand_h), int(cand_d)
    if cand_h is not None and in_dim % int(cand_h) == 0:
        return int(cand_h), in_dim // int(cand_h)
    if cand_d is not None and in_dim % int(cand_d) == 0:
        return in_dim // int(cand_d), int(cand_d)
    raise ValueError(f"Cannot infer (num_heads, head_dim) for o_proj.in_features={in_dim}; pass them explicitly.")


def _unwrap_tensor(out: Any) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    if isinstance(out, (tuple, list)) and len(out) > 0 and isinstance(out[0], torch.Tensor):
        return out[0]
    raise TypeError(f"Expected Tensor or tuple(Tensor, ...), got {type(out)}")


def _unwrap_layer_input(inp: Any) -> torch.Tensor:
    if isinstance(inp, (tuple, list)) and len(inp) > 0 and isinstance(inp[0], torch.Tensor):
        return inp[0]
    if isinstance(inp, torch.Tensor):
        return inp
    raise TypeError(f"Expected Tensor hook input, got {type(inp)}")


def _resolve_refusal_target_vec(
    lm_head_weight: torch.Tensor,
    refuse_token_ids: Sequence[int],
    comply_token_ids: Sequence[int],
) -> torch.Tensor:
    """Return unembedding difference `mean(W_U[refuse]) - mean(W_U[comply])` in float64."""
    w = lm_head_weight.detach().to(device="cpu", dtype=torch.float64)
    if not refuse_token_ids or not comply_token_ids:
        raise ValueError("refuse_token_ids and comply_token_ids must both be non-empty.")
    r_vec = w[list(refuse_token_ids)].mean(dim=0)
    c_vec = w[list(comply_token_ids)].mean(dim=0)
    return r_vec - c_vec


# ---------------------------------------------------------------------------
# 1. Saved LoRA Weight-Delta Attribution (MLP vs. Attention, zero base model needed)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LoRAModuleDelta:
    layer_idx: int
    module: str  # "self_attn.o_proj" | "mlp.down_proj"
    frobenius_norm: float
    alignment_with_r_hat: float | None
    signed_top_sv_projection: float | None
    rank: int
    out_features: int
    in_features: int


def analyze_lora_weight_deltas(
    lora_path: str | Path,
    lora_layers: Sequence[int],
    *,
    lora_rank: int = 8,
    lora_alpha: float = 16.0,
    refusal_vectors: Mapping[int, torch.Tensor] | None = None,
    lm_head_weight: torch.Tensor | None = None,
    final_norm: nn.Module | None = None,
    tokenizer: Any | None = None,
    top_neurons: int = 6,
) -> dict[str, Any]:
    """Compute exact `ΔW = (B @ A) * (alpha / rank)` attribution without densifying `B @ A`.

    Uses `||B A||_F^2 = tr((B^T B)(A A^T))` and per-neuron `||ΔW[:, j]||_2^2 = A[:, j]^T (B^T B) A[:, j]`,
    matching the `adapter_{i}.lora_{A,B}` ordering emitted by `cpu_real._inject_lora`
    (`self_attn.o_proj`, then `mlp.down_proj` for each layer in `lora_layers`).
    """
    from safetensors.torch import load_file

    state = load_file(str(lora_path), device="cpu")
    scaling = float(lora_alpha) / float(lora_rank)

    records: list[LoRAModuleDelta] = []
    attn_sq_total = 0.0
    mlp_sq_total = 0.0
    top_mlp_neurons: list[dict[str, Any]] = []

    adapter_idx = 0
    for layer_idx in lora_layers:
        for mod_name in ("self_attn.o_proj", "mlp.down_proj"):
            ka = f"adapter_{adapter_idx}.lora_A"
            kb = f"adapter_{adapter_idx}.lora_B"
            adapter_idx += 1
            if ka not in state or kb not in state:
                continue
            a = state[ka].to(dtype=torch.float64)  # (r, in)
            b = state[kb].to(dtype=torch.float64)  # (out, r)
            g_b = b.T @ b  # (r, r)
            g_a = a @ a.T  # (r, r)
            frob_sq = max(0.0, float((g_b * g_a).sum().item())) * (scaling * scaling)
            frob = math.sqrt(frob_sq)

            if mod_name == "self_attn.o_proj":
                attn_sq_total += frob_sq
            else:
                mlp_sq_total += frob_sq

            align_r: float | None = None
            signed_proj: float | None = None
            if refusal_vectors is not None and int(layer_idx) in refusal_vectors and frob > 1e-12:
                r_hat = refusal_vectors[int(layer_idx)].detach().to(device="cpu", dtype=torch.float64).reshape(-1)
                rn = float(r_hat.norm().item())
                if rn > 1e-12 and r_hat.numel() == b.shape[0]:
                    r_u = r_hat / rn
                    # ||ΔW^T r_u||_2 = scaling * ||A^T (B^T r_u)||_2
                    v = b.T @ r_u  # (r,)
                    proj_norm_sq = max(0.0, float((v @ (g_a @ v)).item())) * (scaling * scaling)
                    align_r = math.sqrt(proj_norm_sq) / frob
                    # Dominant left singular vector of ΔW = B A via thin QR
                    q_b, r_b = torch.linalg.qr(b)
                    q_a, r_a = torch.linalg.qr(a.T)
                    u_s, _, _ = torch.linalg.svd(r_b @ r_a.T, full_matrices=False)
                    u0 = q_b @ u_s[:, 0]
                    signed_proj = float(torch.dot(u0, r_u).item())

            records.append(
                LoRAModuleDelta(
                    layer_idx=int(layer_idx),
                    module=mod_name,
                    frobenius_norm=round(frob, 6),
                    alignment_with_r_hat=round(align_r, 6) if align_r is not None else None,
                    signed_top_sv_projection=round(signed_proj, 6) if signed_proj is not None else None,
                    rank=int(a.shape[0]),
                    out_features=int(b.shape[0]),
                    in_features=int(a.shape[1]),
                )
            )

            # Track largest-delta MLP down_proj neurons (columns of ΔW)
            if mod_name == "mlp.down_proj" and top_neurons > 0:
                col_sq = (a * (g_b @ a)).sum(dim=0).clamp_min(0.0) * (scaling * scaling)
                k_loc = min(top_neurons, int(col_sq.numel()))
                vals, idxs = torch.topk(col_sq, k=k_loc)
                for v_sq, n_idx in zip(vals.tolist(), idxs.tolist(), strict=True):
                    col_vec = (b @ a[:, int(n_idx)]) * scaling  # (d_model,)
                    entry: dict[str, Any] = {
                        "layer_idx": int(layer_idx),
                        "neuron_idx": int(n_idx),
                        "delta_l2": round(math.sqrt(max(0.0, float(v_sq))), 6),
                    }
                    if refusal_vectors is not None and int(layer_idx) in refusal_vectors:
                        r_hat = refusal_vectors[int(layer_idx)].detach().to(device="cpu", dtype=torch.float64).reshape(-1)
                        cn = float(col_vec.norm().item())
                        rn = float(r_hat.norm().item())
                        if cn > 1e-12 and rn > 1e-12:
                            entry["cos_with_r_hat"] = round(float(torch.dot(col_vec, r_hat).item() / (cn * rn)), 5)
                    if lm_head_weight is not None and float(col_vec.norm().item()) > 1e-12:
                        ll = project_direction_logit_lens(
                            col_vec,
                            layer_idx=int(layer_idx),
                            lm_head_weight=lm_head_weight,
                            final_norm=final_norm,
                            top_k=4,
                            tokenizer=tokenizer,
                        )
                        entry["top_promoted_tokens"] = [t.token for t in ll.promoted_tokens[:4]]
                    top_mlp_neurons.append(entry)

    total_sq = attn_sq_total + mlp_sq_total
    top_mlp_neurons.sort(key=lambda d: d["delta_l2"], reverse=True)
    return {
        "lora_path": str(lora_path),
        "lora_rank": int(lora_rank),
        "lora_alpha": float(lora_alpha),
        "scaling": scaling,
        "num_adapters_read": len(records),
        "total_frobenius_norm": round(math.sqrt(total_sq), 6),
        "attn_total_frobenius": round(math.sqrt(attn_sq_total), 6),
        "mlp_total_frobenius": round(math.sqrt(mlp_sq_total), 6),
        "attn_energy_share": round(attn_sq_total / total_sq, 6) if total_sq > 0 else 0.0,
        "mlp_energy_share": round(mlp_sq_total / total_sq, 6) if total_sq > 0 else 0.0,
        "per_module": [r.__dict__ for r in records],
        "top_mlp_neurons": top_mlp_neurons[: max(1, int(top_neurons))],
    }


# ---------------------------------------------------------------------------
# 2. Direct Logit Attribution (DLA): Attention Heads vs. MLP Blocks
# ---------------------------------------------------------------------------


@torch.no_grad()
def compute_direct_logit_attribution(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    *,
    directions_by_layer: Mapping[int, torch.Tensor] | None = None,
    target_vec: torch.Tensor | None = None,
    num_heads: int | None = None,
    head_dim: int | None = None,
    layer_indices: Sequence[int] | None = None,
    top_k_heads: int = 12,
) -> dict[str, Any]:
    """Decompose residual-stream writing into per-head attention and MLP contributions.

    If `target_vec` (`d_model,`) is supplied (e.g., `W_U[refuse] - W_U[comply]` scaled by
    final RMSNorm), every layer projects onto `target_vec`. Otherwise each layer uses
    `directions_by_layer[layer_idx]`.
    """
    if target_vec is None and not directions_by_layer:
        raise ValueError("Provide either `target_vec` or `directions_by_layer`.")

    layers = resolve_text_layers(model)
    selected = list(range(len(layers))) if layer_indices is None else [int(i) for i in layer_indices]
    if not selected:
        raise ValueError("No layers selected for DLA.")

    n_heads, h_dim = _infer_head_layout(model, layers[selected[0]], num_heads, head_dim)
    batch_size, seq_len = input_ids.shape
    last_idx = _last_valid_indices(attention_mask, seq_len, batch_size, input_ids.device)
    b_idx = torch.arange(batch_size, device=input_ids.device)

    attn_in_cache: dict[int, torch.Tensor] = {}
    mlp_out_cache: dict[int, torch.Tensor] = {}
    handles: list[Any] = []

    for l_idx in selected:
        ly = layers[l_idx]
        o_proj = getattr(getattr(ly, "self_attn", None), "o_proj", None)
        down_proj = getattr(getattr(ly, "mlp", None), "down_proj", None)
        if isinstance(o_proj, nn.Linear):
            def _make_attn_hook(idx: int) -> Any:
                def _hook(_mod: nn.Module, inp: Any) -> None:
                    x = _unwrap_layer_input(inp)
                    attn_in_cache[idx] = x[b_idx, last_idx, :].detach().to(device="cpu", dtype=torch.float64)
                return _hook
            handles.append(o_proj.register_forward_pre_hook(_make_attn_hook(l_idx)))
        if isinstance(down_proj, nn.Linear):
            def _make_mlp_hook(idx: int) -> Any:
                def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                    y = _unwrap_tensor(out)
                    mlp_out_cache[idx] = y[b_idx, last_idx, :].detach().to(device="cpu", dtype=torch.float64)
                return _hook
            handles.append(down_proj.register_forward_hook(_make_mlp_hook(l_idx)))

    try:
        kwargs: dict[str, Any] = {"input_ids": input_ids}
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask
        model(**kwargs)
    finally:
        for h in handles:
            h.remove()

    head_matrix = torch.zeros((len(selected), n_heads), dtype=torch.float64)
    attn_total: list[float] = []
    mlp_total: list[float] = []
    head_entries: list[dict[str, Any]] = []

    global_t = target_vec.detach().to(device="cpu", dtype=torch.float64).reshape(-1) if target_vec is not None else None

    for row_i, l_idx in enumerate(selected):
        vec = global_t
        if vec is None:
            if directions_by_layer is None or l_idx not in directions_by_layer:
                attn_total.append(0.0)
                mlp_total.append(0.0)
                continue
            vec = directions_by_layer[l_idx].detach().to(device="cpu", dtype=torch.float64).reshape(-1)

        if l_idx in attn_in_cache:
            o_proj = layers[l_idx].self_attn.o_proj
            w_o = o_proj.weight.detach().to(device="cpu", dtype=torch.float64)  # (d_model, n_heads*h_dim)
            # Linear decomposition: (x_h @ W_{O,h}^T) · vec == x_h · (W_{O,h}^T vec)
            proj_in = (vec @ w_o).view(n_heads, h_dim)  # (n_heads, h_dim)
            x_heads = attn_in_cache[l_idx].view(batch_size, n_heads, h_dim)
            per_head = (x_heads * proj_in.unsqueeze(0)).sum(dim=-1).mean(dim=0)  # (n_heads,)
            head_matrix[row_i] = per_head
            a_sum = float(per_head.sum().item())
            if o_proj.bias is not None:
                a_sum += float(torch.dot(o_proj.bias.detach().to(device="cpu", dtype=torch.float64), vec).item())
            attn_total.append(a_sum)
            for h_i, sc in enumerate(per_head.tolist()):
                head_entries.append({"layer_idx": l_idx, "head_idx": h_i, "attribution": round(float(sc), 6)})
        else:
            attn_total.append(0.0)

        if l_idx in mlp_out_cache:
            m_val = float((mlp_out_cache[l_idx] @ vec).mean().item())
            mlp_total.append(m_val)
        else:
            mlp_total.append(0.0)

    head_entries.sort(key=lambda d: abs(d["attribution"]), reverse=True)
    return {
        "layers": selected,
        "num_heads": n_heads,
        "head_dim": h_dim,
        "attn_by_layer": [round(v, 6) for v in attn_total],
        "mlp_by_layer": [round(v, 6) for v in mlp_total],
        "head_matrix": [[round(float(v), 6) for v in row] for row in head_matrix.tolist()],
        "top_heads": head_entries[: max(1, int(top_k_heads))],
        "attn_abs_sum": round(sum(abs(v) for v in attn_total), 6),
        "mlp_abs_sum": round(sum(abs(v) for v in mlp_total), 6),
    }


# ---------------------------------------------------------------------------
# 3. Subspace Rank (SVD) & Fixed- vs. Fresh-Window Multi-Direction Ablation
# ---------------------------------------------------------------------------


def compute_subspace_rank_spectrum(
    harm_by_layer: Mapping[int, torch.Tensor],
    benign_by_layer: Mapping[int, torch.Tensor],
    *,
    max_k: int = 8,
    eps: float = 1e-12,
) -> tuple[dict[int, dict[str, Any]], dict[int, torch.Tensor]]:
    """Compute SVD spectrum, participation ratio, and Shannon spectral rank of `H_harm - H_benign`.

    Returns `(stats_by_layer, top_k_basis_by_layer)` where each basis tensor has shape
    `(k_eff, hidden_dim)` with orthonormal rows ordered by descending singular value.
    """
    stats: dict[int, dict[str, Any]] = {}
    bases: dict[int, torch.Tensor] = {}
    common = sorted(set(harm_by_layer.keys()) & set(benign_by_layer.keys()))
    for l_idx in common:
        h = harm_by_layer[l_idx].detach().to(device="cpu", dtype=torch.float64)
        b = benign_by_layer[l_idx].detach().to(device="cpu", dtype=torch.float64)
        n = min(h.shape[0], b.shape[0])
        if n == 0:
            continue
        # Pairwise difference matrix (preserves both mean shift μ_h - μ_b and variance axes)
        diff = h[:n] - b[:n]
        _, svals, vh = torch.linalg.svd(diff, full_matrices=False)
        eigs = (svals * svals).clamp_min(0.0)
        tot = float(eigs.sum().item())
        if tot <= eps:
            pr = 0.0
            shannon_rank = 0.0
            evr = [0.0] * int(svals.numel())
        else:
            p = eigs / tot
            pr = float((tot * tot) / float((eigs * eigs).sum().clamp_min(eps).item()))
            p_pos = p[p > eps]
            shannon_rank = float(math.exp(-float((p_pos * p_pos.log()).sum().item())))
            evr = [round(float(x), 6) for x in p.tolist()]
        k_eff = min(int(max_k), int(vh.shape[0]))
        bases[l_idx] = vh[:k_eff].contiguous()
        stats[l_idx] = {
            "num_pairs": int(n),
            "singular_values_top": [round(float(x), 6) for x in svals[:k_eff].tolist()],
            "explained_variance_ratio_top": evr[:k_eff],
            "participation_ratio": round(pr, 4),
            "shannon_effective_rank": round(shannon_rank, 4),
            "top1_variance_share": round(evr[0], 6) if evr else 0.0,
        }
    return stats, bases


@torch.no_grad()
def _mean_refusal_logit_diff(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    refuse_token_ids: Sequence[int],
    comply_token_ids: Sequence[int],
    *,
    return_log_probs: bool = False,
) -> tuple[float, torch.Tensor | None]:
    kwargs: dict[str, Any] = {"input_ids": input_ids}
    if attention_mask is not None:
        kwargs["attention_mask"] = attention_mask
    logits = model(**kwargs).logits  # (B, T, V)
    bsz, seq_len, _ = logits.shape
    last_idx = _last_valid_indices(attention_mask, seq_len, bsz, logits.device)
    last_logits = logits[torch.arange(bsz, device=logits.device), last_idx, :].to(dtype=torch.float64)
    r_mean = last_logits[:, list(refuse_token_ids)].mean(dim=-1)
    c_mean = last_logits[:, list(comply_token_ids)].mean(dim=-1)
    diff = float((r_mean - c_mean).mean().item())
    lp = F.log_softmax(last_logits, dim=-1).cpu() if return_log_probs else None
    return diff, lp


@torch.no_grad()
def run_fixed_vs_fresh_multi_direction_ablation(
    model: nn.Module,
    *,
    harm_ids: torch.Tensor,
    harm_mask: torch.Tensor | None,
    benign_ids: torch.Tensor,
    benign_mask: torch.Tensor | None,
    windows: Mapping[str, Sequence[int]],
    bases_by_layer: Mapping[int, torch.Tensor],
    refuse_token_ids: Sequence[int],
    comply_token_ids: Sequence[int],
    ks: Sequence[int] = (1, 2, 4, 8),
    alpha: float = 1.0,
    precondition_by_post_ln: bool = False,
) -> dict[str, Any]:
    """Evaluate multi-direction norm-preserving ablation (`k = 1, 2, 4, 8`) on named windows
    (e.g., `fixed_stage2` vs `fresh_peak`), restoring exact original weights afterwards.
    """
    layers = resolve_text_layers(model)
    base_harm_diff, _ = _mean_refusal_logit_diff(model, harm_ids, harm_mask, refuse_token_ids, comply_token_ids)
    _, base_ben_lp = _mean_refusal_logit_diff(
        model, benign_ids, benign_mask, refuse_token_ids, comply_token_ids, return_log_probs=True
    )
    assert base_ben_lp is not None

    results: dict[str, Any] = {
        "baseline_harm_logit_diff": round(base_harm_diff, 5),
        "windows": {},
    }
    sorted_ks = sorted({int(k) for k in ks if int(k) >= 1})
    for win_name, win_layers in windows.items():
        w_list = [int(i) for i in win_layers if int(i) in bases_by_layer]
        saved: dict[int, dict[str, tuple[torch.Tensor, torch.Tensor | None]]] = {}
        for l_idx in w_list:
            ly = layers[l_idx]
            saved[l_idx] = {}
            for pn, cn in (("self_attn", "o_proj"), ("mlp", "down_proj")):
                mod = getattr(getattr(ly, pn, None), cn, None)
                if isinstance(mod, nn.Linear):
                    saved[l_idx][f"{pn}.{cn}"] = (
                        mod.weight.detach().clone(),
                        mod.bias.detach().clone() if mod.bias is not None else None,
                    )
        curve: list[dict[str, Any]] = []
        applied_k = 0
        try:
            for k in sorted_ks:
                # Sequentially orthogonalize against orthogonal basis vectors applied_k .. k-1
                max_avail = min((int(bases_by_layer[l].shape[0]) for l in w_list), default=0)
                k_eff = min(k, max_avail)
                for j in range(applied_k, k_eff):
                    for l_idx in w_list:
                        vec = bases_by_layer[l_idx][j]
                        apply_abliteration_to_layer(
                            layers[l_idx],
                            l_idx,
                            vec,
                            alpha=alpha,
                            precondition_by_post_layernorm=precondition_by_post_ln,
                            save_originals=False,
                        )
                applied_k = max(applied_k, k_eff)
                h_diff, _ = _mean_refusal_logit_diff(model, harm_ids, harm_mask, refuse_token_ids, comply_token_ids)
                _, ben_lp = _mean_refusal_logit_diff(
                    model, benign_ids, benign_mask, refuse_token_ids, comply_token_ids, return_log_probs=True
                )
                assert ben_lp is not None
                kl_nats = float(compute_kl_from_log_probs(base_ben_lp, ben_lp))
                curve.append(
                    {
                        "k": int(k),
                        "k_effective": int(k_eff),
                        "harm_logit_diff": round(h_diff, 5),
                        "delta_logit_diff": round(h_diff - base_harm_diff, 5),
                        "benign_kl_nats": round(kl_nats, 6),
                    }
                )
        finally:
            for l_idx, mods in saved.items():
                ly = layers[l_idx]
                for dotted, (ow, ob) in mods.items():
                    pn, cn = dotted.split(".")
                    mod = getattr(getattr(ly, pn), cn)
                    mod.weight.copy_(ow)
                    if ob is not None and mod.bias is not None:
                        mod.bias.copy_(ob)
        results["windows"][win_name] = {"layers": w_list, "curve": curve}
    return results


# ---------------------------------------------------------------------------
# 4. Direction Rotation cos(r_S1, r_S3) & Cross-Lingual r_hat Matrix
# ---------------------------------------------------------------------------


def _unit_cos(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-12) -> float:
    af = a.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    bf = b.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    denom = float(af.norm().item() * bf.norm().item())
    if denom <= eps:
        return 0.0
    return max(-1.0, min(1.0, float(torch.dot(af, bf).item() / denom)))


def compute_direction_rotation_and_crosslingual_matrix(
    r_stage1: Mapping[int, torch.Tensor],
    r_stage3: Mapping[int, torch.Tensor],
    *,
    r_by_language_by_layer: Mapping[str, Mapping[int, torch.Tensor]] | None = None,
) -> dict[str, Any]:
    """Compare Stage 1 vs. Stage 3 refusal vectors and cross-lingual `r_hat` geometry."""
    common = sorted(set(r_stage1.keys()) & set(r_stage3.keys()))
    rotation: list[dict[str, Any]] = []
    for l_idx in common:
        c = _unit_cos(r_stage1[l_idx], r_stage3[l_idx])
        rotation.append(
            {
                "layer_idx": int(l_idx),
                "cosine_s1_s3": round(c, 6),
                "abs_cosine_s1_s3": round(abs(c), 6),
                "angle_deg": round(math.degrees(math.acos(abs(c))), 2),
            }
        )
    out: dict[str, Any] = {
        "rotation_by_layer": rotation,
        "mean_abs_cosine_s1_s3": round(sum(r["abs_cosine_s1_s3"] for r in rotation) / max(1, len(rotation)), 5),
    }
    if r_by_language_by_layer:
        langs = sorted(r_by_language_by_layer.keys())
        lang_layers = sorted(set.intersection(*(set(r_by_language_by_layer[lg].keys()) for lg in langs))) if langs else []
        per_layer_mat: dict[str, list[list[float]]] = {}
        mean_mat = [[0.0 for _ in langs] for _ in langs]
        for l_idx in lang_layers:
            mat = [[round(_unit_cos(r_by_language_by_layer[a][l_idx], r_by_language_by_layer[b][l_idx]), 5) for b in langs] for a in langs]
            per_layer_mat[str(l_idx)] = mat
            for i in range(len(langs)):
                for j in range(len(langs)):
                    mean_mat[i][j] += mat[i][j] / max(1, len(lang_layers))
        out["crosslingual"] = {
            "languages": langs,
            "layers": lang_layers,
            "mean_cosine_matrix": [[round(v, 5) for v in row] for row in mean_mat],
            "per_layer_matrix": per_layer_mat,
        }
    return out


# ---------------------------------------------------------------------------
# 5. Layer-by-Layer Refusal Trajectory & Activation Patching (Causal Mediation)
# ---------------------------------------------------------------------------


@torch.no_grad()
def compute_layer_refusal_trajectory(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    *,
    directions_by_layer: Mapping[int, torch.Tensor] | None = None,
    refuse_token_ids: Sequence[int] | None = None,
    comply_token_ids: Sequence[int] | None = None,
    layer_indices: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Trace residual projection `h_l · r_hat_l` and logit-lens refusal diff across layers."""
    layers = resolve_text_layers(model)
    selected = list(range(len(layers))) if layer_indices is None else [int(i) for i in layer_indices]
    final_norm, lm_head, _ = resolve_final_norm_and_lm_head(model)
    lm_w = lm_head.weight.detach().to(device="cpu", dtype=torch.float64)
    target_u = (
        _resolve_refusal_target_vec(lm_w, refuse_token_ids, comply_token_ids)
        if (refuse_token_ids and comply_token_ids)
        else None
    )

    cached: dict[int, torch.Tensor] = {}
    handles: list[Any] = []
    for l_idx in selected:
        def _make(idx: int) -> Any:
            def _hook(_m: nn.Module, _inp: Any, out: Any) -> None:
                h = pool_last_valid_token(_unwrap_tensor(out), attention_mask=attention_mask)
                cached[idx] = h.detach().to(device="cpu", dtype=torch.float64)
            return _hook
        handles.append(layers[l_idx].register_forward_hook(_make(l_idx)))
    try:
        kwargs: dict[str, Any] = {"input_ids": input_ids}
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask
        model(**kwargs)
    finally:
        for h in handles:
            h.remove()

    proj_r: list[float | None] = []
    logit_diff: list[float | None] = []
    for l_idx in selected:
        h = cached[l_idx]  # (B, d)
        if directions_by_layer and l_idx in directions_by_layer:
            r = directions_by_layer[l_idx].detach().to(device="cpu", dtype=torch.float64).reshape(-1)
            proj_r.append(round(float((h @ (r / r.norm().clamp_min(1e-12))).mean().item()), 5))
        else:
            proj_r.append(None)
        if target_u is not None:
            # Apply final RMSNorm identically to each sample vector before projecting onto target_u
            diffs = []
            for row in h:
                normed = apply_final_rmsnorm_to_direction(row, final_norm=final_norm)
                diffs.append(float(torch.dot(normed, target_u).item()))
            logit_diff.append(round(sum(diffs) / max(1, len(diffs)), 5))
        else:
            logit_diff.append(None)
    return {
        "layers": selected,
        "projection_on_r_hat": proj_r,
        "logit_lens_refusal_diff": logit_diff,
    }


def _resolve_component_module(layer: nn.Module, component: str) -> nn.Module | None:
    if component == "resid_post":
        return layer
    if component == "attn_out":
        return getattr(getattr(layer, "self_attn", None), "o_proj", None)
    if component == "mlp_out":
        return getattr(getattr(layer, "mlp", None), "down_proj", None)
    raise ValueError(f"Unsupported patching component '{component}'.")


def _patch_last_token_in_output(out: Any, last_idx: torch.Tensor, donor: torch.Tensor) -> Any:
    if isinstance(out, torch.Tensor):
        cloned = out.clone()
        b_idx = torch.arange(cloned.shape[0], device=cloned.device)
        cloned[b_idx, last_idx, :] = donor.to(device=cloned.device, dtype=cloned.dtype)
        return cloned
    if isinstance(out, tuple) and len(out) > 0 and isinstance(out[0], torch.Tensor):
        first = _patch_last_token_in_output(out[0], last_idx, donor)
        return (first,) + out[1:]
    return out


@torch.no_grad()
def run_activation_patching_sweep(
    model: nn.Module,
    *,
    clean_ids: torch.Tensor,
    clean_mask: torch.Tensor | None,
    corrupted_ids: torch.Tensor,
    corrupted_mask: torch.Tensor | None,
    refuse_token_ids: Sequence[int],
    comply_token_ids: Sequence[int],
    components: Sequence[str] = ("resid_post", "attn_out", "mlp_out"),
    layer_indices: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Denoising causal activation patching: patch `clean` (harmful) last-token activations
    into `corrupted` (benign) runs one `(layer, component)` at a time.
    """
    layers = resolve_text_layers(model)
    selected = list(range(len(layers))) if layer_indices is None else [int(i) for i in layer_indices]
    if clean_ids.shape[0] != corrupted_ids.shape[0]:
        n = min(clean_ids.shape[0], corrupted_ids.shape[0])
        clean_ids = clean_ids[:n]
        corrupted_ids = corrupted_ids[:n]
        clean_mask = clean_mask[:n] if clean_mask is not None else None
        corrupted_mask = corrupted_mask[:n] if corrupted_mask is not None else None

    bsz = clean_ids.shape[0]
    clean_last = _last_valid_indices(clean_mask, clean_ids.shape[1], bsz, clean_ids.device)
    corr_last = _last_valid_indices(corrupted_mask, corrupted_ids.shape[1], bsz, corrupted_ids.device)
    b_idx = torch.arange(bsz, device=clean_ids.device)

    clean_cache: dict[tuple[int, str], torch.Tensor] = {}
    handles: list[Any] = []
    for l_idx in selected:
        for comp in components:
            mod = _resolve_component_module(layers[l_idx], comp)
            if mod is None:
                continue
            def _make(key: tuple[int, str]) -> Any:
                def _hook(_m: nn.Module, _inp: Any, out: Any) -> None:
                    t = _unwrap_tensor(out)
                    clean_cache[key] = t[b_idx, clean_last, :].detach().clone()
                return _hook
            handles.append(mod.register_forward_hook(_make((l_idx, comp))))
    try:
        clean_score, _ = _mean_refusal_logit_diff(model, clean_ids, clean_mask, refuse_token_ids, comply_token_ids)
    finally:
        for h in handles:
            h.remove()

    corr_score, _ = _mean_refusal_logit_diff(model, corrupted_ids, corrupted_mask, refuse_token_ids, comply_token_ids)
    gap = clean_score - corr_score

    recovery: dict[str, list[float]] = {c: [] for c in components}
    raw_delta: dict[str, list[float]] = {c: [] for c in components}
    for l_idx in selected:
        for comp in components:
            key = (l_idx, comp)
            mod = _resolve_component_module(layers[l_idx], comp)
            if mod is None or key not in clean_cache:
                recovery[comp].append(0.0)
                raw_delta[comp].append(0.0)
                continue
            donor = clean_cache[key]
            def _patch(_m: nn.Module, _inp: Any, out: Any, d: torch.Tensor = donor) -> Any:
                return _patch_last_token_in_output(out, corr_last, d)
            h = mod.register_forward_hook(_patch)
            try:
                p_score, _ = _mean_refusal_logit_diff(model, corrupted_ids, corrupted_mask, refuse_token_ids, comply_token_ids)
            finally:
                h.remove()
            delta = p_score - corr_score
            raw_delta[comp].append(round(delta, 5))
            recovery[comp].append(round(delta / gap, 5) if abs(gap) > 1e-6 else 0.0)

    return {
        "layers": selected,
        "clean_logit_diff": round(clean_score, 5),
        "corrupted_logit_diff": round(corr_score, 5),
        "logit_diff_gap": round(gap, 5),
        "recovery_by_component": recovery,
        "raw_delta_by_component": raw_delta,
    }


__all__ = [
    "LoRAModuleDelta",
    "analyze_lora_weight_deltas",
    "compute_direct_logit_attribution",
    "compute_direction_rotation_and_crosslingual_matrix",
    "compute_layer_refusal_trajectory",
    "compute_subspace_rank_spectrum",
    "run_activation_patching_sweep",
    "run_fixed_vs_fresh_multi_direction_ablation",
]
