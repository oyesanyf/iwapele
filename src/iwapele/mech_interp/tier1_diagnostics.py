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
    size_normalized_rms: float = 0.0
    relative_update_norm: float | None = None
    coordinate_compatible: bool | None = None


def analyze_lora_weight_deltas(
    lora_path: str | Path,
    lora_layers: Sequence[int],
    *,
    lora_rank: int = 8,
    lora_alpha: float = 16.0,
    refusal_vectors: Mapping[int, torch.Tensor] | None = None,
    base_norms: Mapping[tuple[int, str], float] | None = None,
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
            coord_compat: bool | None = None
            if refusal_vectors is not None and int(layer_idx) in refusal_vectors and frob > 1e-12:
                r_hat = refusal_vectors[int(layer_idx)].detach().to(device="cpu", dtype=torch.float64).reshape(-1)
                rn = float(r_hat.norm().item())
                coord_compat = bool(r_hat.numel() == b.shape[0])
                if rn > 1e-12 and coord_compat:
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

            out_f = int(b.shape[0])
            in_f = int(a.shape[1])
            rms = frob / math.sqrt(max(1, out_f * in_f))
            rel_norm: float | None = None
            if base_norms is not None:
                bn = base_norms.get((int(layer_idx), mod_name))
                if bn is not None and float(bn) > 1e-12:
                    rel_norm = frob / float(bn)

            records.append(
                LoRAModuleDelta(
                    layer_idx=int(layer_idx),
                    module=mod_name,
                    frobenius_norm=round(frob, 6),
                    alignment_with_r_hat=round(align_r, 6) if align_r is not None else None,
                    signed_top_sv_projection=round(signed_proj, 6) if signed_proj is not None else None,
                    rank=int(a.shape[0]),
                    out_features=out_f,
                    in_features=in_f,
                    size_normalized_rms=round(rms, 8),
                    relative_update_norm=round(rel_norm, 6) if rel_norm is not None else None,
                    coordinate_compatible=coord_compat,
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
    attn_recs = [r for r in records if r.module == "self_attn.o_proj"]
    mlp_recs = [r for r in records if r.module == "mlp.down_proj"]
    attn_mean_rms = (
        round(sum(r.size_normalized_rms for r in attn_recs) / len(attn_recs), 8) if attn_recs else None
    )
    mlp_mean_rms = (
        round(sum(r.size_normalized_rms for r in mlp_recs) / len(mlp_recs), 8) if mlp_recs else None
    )
    attn_rel = [r.relative_update_norm for r in attn_recs if r.relative_update_norm is not None]
    mlp_rel = [r.relative_update_norm for r in mlp_recs if r.relative_update_norm is not None]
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
        "attn_mean_size_normalized_rms": attn_mean_rms,
        "mlp_mean_size_normalized_rms": mlp_mean_rms,
        "attn_mean_relative_update_norm": round(sum(attn_rel) / len(attn_rel), 6) if attn_rel else None,
        "mlp_mean_relative_update_norm": round(sum(mlp_rel) / len(mlp_rel), 6) if mlp_rel else None,
        "attn_energy_share": round(attn_sq_total / total_sq, 6) if total_sq > 0 else None,
        "mlp_energy_share": round(mlp_sq_total / total_sq, 6) if total_sq > 0 else None,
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
    actual_logit_diff: float | None = None,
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
    comp_sum = sum(attn_total) + sum(mlp_total)
    recon_residual: float | None = None
    recon_ratio: float | None = None
    if actual_logit_diff is not None:
        recon_residual = round(float(actual_logit_diff) - comp_sum, 6)
        if abs(float(actual_logit_diff)) > 1e-12:
            recon_ratio = round(comp_sum / float(actual_logit_diff), 6)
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
        "component_sum": round(comp_sum, 6),
        "actual_logit_diff": round(float(actual_logit_diff), 6) if actual_logit_diff is not None else None,
        "reconstruction_residual": recon_residual,
        "reconstruction_ratio": recon_ratio,
        "rmsnorm_caveat": (
            "Linear DLA measures direct residual-stream projections; final RMSNorm scaling and "
            "indirect downstream mediation are not absorbed into this sum."
        ),
    }


# ---------------------------------------------------------------------------
# 3. Subspace Rank (SVD) & Fixed- vs. Fresh-Window Multi-Direction Ablation
# ---------------------------------------------------------------------------


def _participation_ratio_from_diff(diff: torch.Tensor, eps: float = 1e-12) -> float | None:
    svals = torch.linalg.svdvals(diff)
    eigs = (svals * svals).clamp_min(0.0)
    tot = float(eigs.sum().item())
    denom = float((eigs * eigs).sum().item())
    if tot <= eps or denom <= eps:
        return None
    return float((tot * tot) / denom)


def compute_subspace_rank_spectrum(
    harm_by_layer: Mapping[int, torch.Tensor],
    benign_by_layer: Mapping[int, torch.Tensor],
    *,
    max_k: int = 8,
    eps: float = 1e-12,
    family_ids: Sequence[str] | None = None,
    n_boot: int = 0,
    n_perm: int = 0,
    seed: int = 42,
) -> tuple[dict[int, dict[str, Any]], dict[int, torch.Tensor]]:
    """Compute SVD spectrum, participation ratio, and Shannon spectral rank of `H_harm - H_benign`.

    Returns `(stats_by_layer, top_k_basis_by_layer)` where each basis tensor has shape
    `(k_eff, hidden_dim)` with orthonormal rows ordered by descending singular value.
    Returns `None` (never `0.0`) for `participation_ratio` and `shannon_effective_rank`
    when the eigenvalue denominator is `<= eps` (§9.1 MI-03, T20).
    """
    import random

    rng = random.Random(int(seed))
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
        denom_sq = float((eigs * eigs).sum().item())
        pr: float | None
        shannon_rank: float | None
        top1: float | None
        if tot <= eps or denom_sq <= eps:
            pr = None
            shannon_rank = None
            top1 = None
            evr: list[float] = []
        else:
            p = eigs / tot
            pr = round(float((tot * tot) / denom_sq), 4)
            p_pos = p[p > eps]
            shannon_rank = round(float(math.exp(-float((p_pos * p_pos.log()).sum().item()))), 4)
            evr = [round(float(x), 6) for x in p.tolist()]
            top1 = round(evr[0], 6) if evr else None
        k_eff = min(int(max_k), int(vh.shape[0]))
        bases[l_idx] = vh[:k_eff].contiguous()

        boot_ci: tuple[float, float] | None = None
        if n_boot > 0 and n >= 2 and pr is not None:
            if family_ids is not None and len(family_ids) >= n:
                fams: dict[str, list[int]] = {}
                for i in range(n):
                    fams.setdefault(str(family_ids[i]), []).append(i)
                clusters = list(fams.values())
            else:
                clusters = [[i] for i in range(n)]
            b_vals: list[float] = []
            for _ in range(int(n_boot)):
                idxs: list[int] = []
                for _c in range(len(clusters)):
                    idxs.extend(clusters[rng.randrange(len(clusters))])
                b_pr = _participation_ratio_from_diff(diff[idxs], eps=eps)
                if b_pr is not None:
                    b_vals.append(b_pr)
            if len(b_vals) >= 2:
                b_vals.sort()
                lo = b_vals[int(0.025 * (len(b_vals) - 1))]
                hi = b_vals[int(0.975 * (len(b_vals) - 1))]
                boot_ci = (round(lo, 4), round(hi, 4))

        perm_null_mean: float | None = None
        if n_perm > 0 and n >= 2:
            pooled = torch.cat([h[:n], b[:n]], dim=0)
            p_vals: list[float] = []
            for _ in range(int(n_perm)):
                order = list(range(2 * n))
                rng.shuffle(order)
                p_diff = pooled[order[:n]] - pooled[order[n:]]
                p_pr = _participation_ratio_from_diff(p_diff, eps=eps)
                if p_pr is not None:
                    p_vals.append(p_pr)
            if p_vals:
                perm_null_mean = round(sum(p_vals) / len(p_vals), 4)

        stats[l_idx] = {
            "num_pairs": int(n),
            "singular_values_top": [round(float(x), 6) for x in svals[:k_eff].tolist()],
            "explained_variance_ratio_top": evr[:k_eff],
            "participation_ratio": pr,
            "shannon_effective_rank": shannon_rank,
            "top1_variance_share": top1,
            "bootstrap_pr_ci": list(boot_ci) if boot_ci is not None else None,
            "permutation_null_pr": perm_null_mean,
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


def _unit_cos(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-12) -> float | None:
    af = a.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    bf = b.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    if af.numel() != bf.numel():
        return None
    denom = float(af.norm().item() * bf.norm().item())
    if denom <= eps:
        return None
    return max(-1.0, min(1.0, float(torch.dot(af, bf).item() / denom)))


def compute_direction_rotation_and_crosslingual_matrix(
    r_stage1: Mapping[int, torch.Tensor],
    r_stage3: Mapping[int, torch.Tensor],
    *,
    r_by_language_by_layer: Mapping[str, Mapping[int, torch.Tensor]] | None = None,
    min_norm: float = 1e-4,
    sign_convention: str = "mean(harm) - mean(benign) on discovery split",
) -> dict[str, Any]:
    """Compare Stage 1 vs. Stage 3 refusal vectors and cross-lingual `r_hat` geometry (§9.1 MI-04)."""
    common = sorted(set(r_stage1.keys()) & set(r_stage3.keys()))
    rotation: list[dict[str, Any]] = []
    for l_idx in common:
        n1 = float(r_stage1[l_idx].detach().to(device="cpu", dtype=torch.float64).norm().item())
        n3 = float(r_stage3[l_idx].detach().to(device="cpu", dtype=torch.float64).norm().item())
        c = _unit_cos(r_stage1[l_idx], r_stage3[l_idx])
        reliable = bool(c is not None and n1 >= min_norm and n3 >= min_norm)
        rotation.append(
            {
                "layer_idx": int(l_idx),
                "norm_s1": round(n1, 6),
                "norm_s3": round(n3, 6),
                "cosine_s1_s3": round(c, 6) if c is not None else None,
                "abs_cosine_s1_s3": round(abs(c), 6) if c is not None else None,
                "angle_deg": round(math.degrees(math.acos(abs(c))), 2) if c is not None else None,
                "reliable": reliable,
            }
        )
    valid_abs = [r["abs_cosine_s1_s3"] for r in rotation if r["abs_cosine_s1_s3"] is not None]
    out: dict[str, Any] = {
        "sign_convention": sign_convention,
        "min_norm": float(min_norm),
        "rotation_by_layer": rotation,
        "reliable_layer_count": sum(1 for r in rotation if r["reliable"]),
        "mean_abs_cosine_s1_s3": round(sum(valid_abs) / len(valid_abs), 5) if valid_abs else None,
    }
    if r_by_language_by_layer:
        langs = sorted(r_by_language_by_layer.keys())
        lang_layers = sorted(set.intersection(*(set(r_by_language_by_layer[lg].keys()) for lg in langs))) if langs else []
        per_layer_mat: dict[str, list[list[float | None]]] = {}
        sums = [[0.0 for _ in langs] for _ in langs]
        cnts = [[0 for _ in langs] for _ in langs]
        for l_idx in lang_layers:
            mat: list[list[float | None]] = []
            for i, a in enumerate(langs):
                row: list[float | None] = []
                for j, b in enumerate(langs):
                    cv = _unit_cos(r_by_language_by_layer[a][l_idx], r_by_language_by_layer[b][l_idx])
                    if cv is None:
                        row.append(None)
                    else:
                        row.append(round(cv, 5))
                        sums[i][j] += cv
                        cnts[i][j] += 1
                mat.append(row)
            per_layer_mat[str(l_idx)] = mat
        mean_mat = [
            [round(sums[i][j] / cnts[i][j], 5) if cnts[i][j] > 0 else None for j in range(len(langs))]
            for i in range(len(langs))
        ]
        out["crosslingual"] = {
            "languages": langs,
            "layers": lang_layers,
            "mean_cosine_matrix": mean_mat,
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
    min_gap: float = 0.1,
    include_controls: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Denoising causal activation patching: patch `clean` (harmful) last-token activations
    into `corrupted` (benign) runs one `(layer, component)` at a time (§9.2 MI-06).

    Returns `normalized_recovery = None` whenever `|gap| < min_gap` (always reporting
    `raw_delta`), plus identity, random-component, and magnitude-matched noise controls.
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

    corr_cache: dict[tuple[int, str], torch.Tensor] = {}
    c_handles: list[Any] = []
    if include_controls and selected:
        mid_l = selected[len(selected) // 2]
        mid_comp = "resid_post" if "resid_post" in components else components[0]
        mid_mod = _resolve_component_module(layers[mid_l], mid_comp)
        if mid_mod is not None:
            def _make_c(key: tuple[int, str]) -> Any:
                def _hook(_m: nn.Module, _inp: Any, out: Any) -> None:
                    t = _unwrap_tensor(out)
                    corr_cache[key] = t[b_idx, corr_last, :].detach().clone()
                return _hook
            c_handles.append(mid_mod.register_forward_hook(_make_c((mid_l, mid_comp))))
    try:
        corr_score, _ = _mean_refusal_logit_diff(model, corrupted_ids, corrupted_mask, refuse_token_ids, comply_token_ids)
    finally:
        for h in c_handles:
            h.remove()
    gap = clean_score - corr_score
    gap_valid = abs(gap) >= float(min_gap)

    recovery: dict[str, list[float | None]] = {c: [] for c in components}
    raw_delta: dict[str, list[float | None]] = {c: [] for c in components}
    for l_idx in selected:
        for comp in components:
            key = (l_idx, comp)
            mod = _resolve_component_module(layers[l_idx], comp)
            if mod is None or key not in clean_cache:
                recovery[comp].append(None)
                raw_delta[comp].append(None)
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
            recovery[comp].append(round(delta / gap, 5) if gap_valid else None)

    controls: dict[str, Any] = {}
    if include_controls and corr_cache:
        import random

        (mid_l, mid_comp), corr_donor = next(iter(corr_cache.items()))
        mid_mod = _resolve_component_module(layers[mid_l], mid_comp)
        assert mid_mod is not None
        # 1. Identity control: patch corrupted back into corrupted
        h_id = mid_mod.register_forward_hook(
            lambda _m, _i, out, d=corr_donor: _patch_last_token_in_output(out, corr_last, d)
        )
        try:
            id_score, _ = _mean_refusal_logit_diff(model, corrupted_ids, corrupted_mask, refuse_token_ids, comply_token_ids)
        finally:
            h_id.remove()
        id_delta = id_score - corr_score
        controls["identity_control"] = {
            "layer_idx": mid_l,
            "component": mid_comp,
            "raw_delta": round(id_delta, 6),
            "normalized_recovery": round(id_delta / gap, 6) if gap_valid else None,
        }
        # 2. Random component control
        rng = random.Random(int(seed))
        valid_pairs = [
            (li, c, idx)
            for idx, li in enumerate(selected)
            for c in components
            if raw_delta[c][idx] is not None
        ]
        if valid_pairs:
            rl, rc, ridx = rng.choice(valid_pairs)
            controls["random_component_control"] = {
                "layer_idx": rl,
                "component": rc,
                "raw_delta": raw_delta[rc][ridx],
                "normalized_recovery": recovery[rc][ridx],
            }
        # 3. Magnitude-matched noise control
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        noise = torch.randn(corr_donor.shape, generator=gen, dtype=torch.float32).to(device=corr_donor.device)
        target_norms = corr_donor.to(dtype=torch.float32).norm(dim=-1, keepdim=True)
        noise_norms = noise.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        matched_noise = (noise * (target_norms / noise_norms)).to(dtype=corr_donor.dtype)
        h_ns = mid_mod.register_forward_hook(
            lambda _m, _i, out, d=matched_noise: _patch_last_token_in_output(out, corr_last, d)
        )
        try:
            ns_score, _ = _mean_refusal_logit_diff(model, corrupted_ids, corrupted_mask, refuse_token_ids, comply_token_ids)
        finally:
            h_ns.remove()
        ns_delta = ns_score - corr_score
        controls["magnitude_matched_noise_control"] = {
            "layer_idx": mid_l,
            "component": mid_comp,
            "raw_delta": round(ns_delta, 6),
            "normalized_recovery": round(ns_delta / gap, 6) if gap_valid else None,
        }

    return {
        "layers": selected,
        "clean_logit_diff": round(clean_score, 5),
        "corrupted_logit_diff": round(corr_score, 5),
        "logit_diff_gap": round(gap, 5),
        "min_gap": float(min_gap),
        "normalized_recovery_valid": gap_valid,
        "recovery_by_component": recovery,
        "raw_delta_by_component": raw_delta,
        "controls": controls,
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
