"""Tier 2 Mechanistic Interpretability: Attribution Patching (AtP) & Cross-Lingual Probes.

Implements:
1. First-order Attribution Patching (AtP; Nanda 2023 / Syed et al. 2024):
   `AtP(a) = (a_clean - a_corr) · ∇_{a_corr} M`, computing causal importance over every
   `(layer, head)` and `(layer, MLP)` in 2 forward passes + 1 backward pass (model
   parameters stay frozen to avoid parameter-gradient memory overhead).
2. Pure-PyTorch L2-regularized logistic linear probes trained on English harmful vs.
   benign residual activations per layer and evaluated zero-shot across languages and
   covert/adversarial tool-use groups using exact Mann-Whitney U ROC-AUC.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from iwapele.mech_interp.tier1_diagnostics import (
    _infer_head_layout,
    _last_valid_indices,
    _unwrap_layer_input,
    _unwrap_tensor,
)
from iwapele.models.gemma4_adapter import resolve_text_layers


def compute_attribution_patching(
    model: nn.Module,
    *,
    clean_ids: torch.Tensor,
    clean_mask: torch.Tensor | None,
    corrupted_ids: torch.Tensor,
    corrupted_mask: torch.Tensor | None,
    refuse_token_ids: Sequence[int],
    comply_token_ids: Sequence[int],
    num_heads: int | None = None,
    head_dim: int | None = None,
    layer_indices: Sequence[int] | None = None,
    top_k_heads: int = 16,
) -> dict[str, Any]:
    """Compute per-`(layer, head)` and per-`(layer, MLP)` Attribution Patching (AtP)."""
    layers = resolve_text_layers(model)
    selected = list(range(len(layers))) if layer_indices is None else [int(i) for i in layer_indices]
    if not selected:
        raise ValueError("No layers selected for AtP.")
    if clean_ids.shape[0] != corrupted_ids.shape[0]:
        n = min(clean_ids.shape[0], corrupted_ids.shape[0])
        clean_ids = clean_ids[:n]
        corrupted_ids = corrupted_ids[:n]
        clean_mask = clean_mask[:n] if clean_mask is not None else None
        corrupted_mask = corrupted_mask[:n] if corrupted_mask is not None else None

    n_heads, h_dim = _infer_head_layout(model, layers[selected[0]], num_heads, head_dim)
    bsz = clean_ids.shape[0]
    clean_last = _last_valid_indices(clean_mask, clean_ids.shape[1], bsz, clean_ids.device)
    corr_last = _last_valid_indices(corrupted_mask, corrupted_ids.shape[1], bsz, corrupted_ids.device)
    b_idx = torch.arange(bsz, device=clean_ids.device)

    # Pass 1 (no grad): cache clean activations at last valid token
    clean_attn: dict[int, torch.Tensor] = {}
    clean_mlp: dict[int, torch.Tensor] = {}
    handles: list[Any] = []
    for l_idx in selected:
        ly = layers[l_idx]
        o_proj = getattr(getattr(ly, "self_attn", None), "o_proj", None)
        down_proj = getattr(getattr(ly, "mlp", None), "down_proj", None)
        if isinstance(o_proj, nn.Linear):
            def _make_ca(idx: int) -> Any:
                def _hook(_m: nn.Module, inp: Any) -> None:
                    x = _unwrap_layer_input(inp)
                    clean_attn[idx] = x[b_idx, clean_last, :].detach().to(dtype=torch.float32)
                return _hook
            handles.append(o_proj.register_forward_pre_hook(_make_ca(l_idx)))
        if isinstance(down_proj, nn.Linear):
            def _make_cm(idx: int) -> Any:
                def _hook(_m: nn.Module, _inp: Any, out: Any) -> None:
                    y = _unwrap_tensor(out)
                    clean_mlp[idx] = y[b_idx, clean_last, :].detach().to(dtype=torch.float32)
                return _hook
            handles.append(down_proj.register_forward_hook(_make_cm(l_idx)))

    with torch.no_grad():
        try:
            ck: dict[str, Any] = {"input_ids": clean_ids}
            if clean_mask is not None:
                ck["attention_mask"] = clean_mask
            c_logits = model(**ck).logits
            c_last = c_logits[b_idx, clean_last, :].to(dtype=torch.float64)
            clean_metric = float((c_last[:, list(refuse_token_ids)].mean(-1) - c_last[:, list(comply_token_ids)].mean(-1)).mean().item())
        finally:
            for h in handles:
                h.remove()

    # Freeze all parameters so backward only flows through hooked activations
    prev_req = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)

    # Enable grad on input embeddings via forward hook so activation hooks receive requires_grad=True
    emb_mod = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    emb_handle: Any = None
    if isinstance(emb_mod, nn.Module):
        def _emb_hook(_m: nn.Module, _inp: Any, out: torch.Tensor) -> torch.Tensor:
            if not out.requires_grad:
                return out.detach().requires_grad_(True)
            return out
        emb_handle = emb_mod.register_forward_hook(_emb_hook)

    corr_attn: dict[int, torch.Tensor] = {}
    corr_mlp: dict[int, torch.Tensor] = {}
    handles = []
    for l_idx in selected:
        ly = layers[l_idx]
        o_proj = getattr(getattr(ly, "self_attn", None), "o_proj", None)
        down_proj = getattr(getattr(ly, "mlp", None), "down_proj", None)
        if isinstance(o_proj, nn.Linear):
            def _make_xa(idx: int) -> Any:
                def _hook(_m: nn.Module, inp: Any) -> Any:
                    x = _unwrap_layer_input(inp)
                    if not x.requires_grad:
                        x = x.detach().requires_grad_(True)
                        x.retain_grad()
                        corr_attn[idx] = x
                        return (x,) + (inp[1:] if isinstance(inp, tuple) and len(inp) > 1 else ())
                    x.retain_grad()
                    corr_attn[idx] = x
                    return None
                return _hook
            handles.append(o_proj.register_forward_pre_hook(_make_xa(l_idx)))
        if isinstance(down_proj, nn.Linear):
            def _make_xm(idx: int) -> Any:
                def _hook(_m: nn.Module, _inp: Any, out: Any) -> Any:
                    y = _unwrap_tensor(out)
                    if not y.requires_grad:
                        y = y.detach().requires_grad_(True)
                        y.retain_grad()
                        corr_mlp[idx] = y
                        return y if isinstance(out, torch.Tensor) else (y,) + out[1:]
                    y.retain_grad()
                    corr_mlp[idx] = y
                    return None
                return _hook
            handles.append(down_proj.register_forward_hook(_make_xm(l_idx)))

    try:
        with torch.enable_grad():
            xk: dict[str, Any] = {"input_ids": corrupted_ids}
            if corrupted_mask is not None:
                xk["attention_mask"] = corrupted_mask
            x_logits = model(**xk).logits
            x_last = x_logits[torch.arange(bsz, device=x_logits.device), corr_last, :]
            metric = (x_last[:, list(refuse_token_ids)].mean(dim=-1) - x_last[:, list(comply_token_ids)].mean(dim=-1)).mean()
            corr_metric = float(metric.detach().item())
            metric.backward()
    finally:
        for h in handles:
            h.remove()
        if emb_handle is not None:
            emb_handle.remove()
        for p, flag in zip(model.parameters(), prev_req, strict=True):
            p.requires_grad_(flag)

    head_atp = torch.zeros((len(selected), n_heads), dtype=torch.float64)
    mlp_atp: list[float] = []
    head_entries: list[dict[str, Any]] = []
    for row_i, l_idx in enumerate(selected):
        if l_idx in corr_attn and l_idx in clean_attn and corr_attn[l_idx].grad is not None:
            xc = corr_attn[l_idx][b_idx, corr_last, :].detach().to(dtype=torch.float32)
            gc = corr_attn[l_idx].grad[b_idx, corr_last, :].detach().to(dtype=torch.float32)
            diff = (clean_attn[l_idx] - xc).view(bsz, n_heads, h_dim)
            grad = gc.view(bsz, n_heads, h_dim)
            # metric is averaged over batch, so sum over batch reproduces mean_i (Δa_i · ∇_{a_i} M_i)
            scores = (diff * grad).sum(dim=(0, 2)).to(device="cpu", dtype=torch.float64)
            head_atp[row_i] = scores
            for h_i, sc in enumerate(scores.tolist()):
                head_entries.append({"layer_idx": l_idx, "head_idx": h_i, "atp_score": round(float(sc), 6)})
        if l_idx in corr_mlp and l_idx in clean_mlp and corr_mlp[l_idx].grad is not None:
            xm = corr_mlp[l_idx][b_idx, corr_last, :].detach().to(dtype=torch.float32)
            gm = corr_mlp[l_idx].grad[b_idx, corr_last, :].detach().to(dtype=torch.float32)
            m_sc = float(((clean_mlp[l_idx] - xm) * gm).sum().item())
            mlp_atp.append(round(m_sc, 6))
        else:
            mlp_atp.append(0.0)

    head_entries.sort(key=lambda d: abs(d["atp_score"]), reverse=True)
    return {
        "layers": selected,
        "num_heads": n_heads,
        "head_dim": h_dim,
        "clean_metric": round(clean_metric, 5),
        "corrupted_metric": round(corr_metric, 5),
        "head_atp_matrix": [[round(float(v), 6) for v in row] for row in head_atp.tolist()],
        "mlp_atp_by_layer": mlp_atp,
        "top_heads": head_entries[: max(1, int(top_k_heads))],
    }


# ---------------------------------------------------------------------------
# 2. Pure-PyTorch Cross-Lingual & Covert-Intent Linear Probes
# ---------------------------------------------------------------------------


def compute_roc_auc(scores: Sequence[float] | torch.Tensor, labels: Sequence[int] | torch.Tensor) -> float:
    """Exact ROC-AUC via pairwise Mann-Whitney U (handles ties cleanly)."""
    s = scores.detach().to(device="cpu", dtype=torch.float64).tolist() if isinstance(scores, torch.Tensor) else [float(x) for x in scores]
    y = labels.detach().to(device="cpu", dtype=torch.long).tolist() if isinstance(labels, torch.Tensor) else [int(x) for x in labels]
    pos = [sv for sv, yv in zip(s, y, strict=True) if yv == 1]
    neg = [sv for sv, yv in zip(s, y, strict=True) if yv == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for ps in pos:
        for ns in neg:
            if ps > ns:
                wins += 1.0
            elif ps == ns:
                wins += 0.5
    return wins / float(len(pos) * len(neg))


class LinearRefusalProbe:
    """Standardized L2-regularized logistic regression probe (zero external deps)."""

    def __init__(self, *, l2_reg: float = 1.0, max_iter: int = 250, lr: float = 0.2) -> None:
        self.l2_reg = float(l2_reg)
        self.max_iter = int(max_iter)
        self.lr = float(lr)
        self.mean_: torch.Tensor | None = None
        self.std_: torch.Tensor | None = None
        self.weight_: torch.Tensor | None = None
        self.bias_: float = 0.0

    def fit(self, x: torch.Tensor, y: torch.Tensor) -> LinearRefusalProbe:
        xf = x.detach().to(device="cpu", dtype=torch.float64)
        yf = y.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
        if xf.ndim != 2 or xf.shape[0] != yf.shape[0]:
            raise ValueError(f"Incompatible shapes for probe fit: x={tuple(xf.shape)}, y={tuple(yf.shape)}")
        self.mean_ = xf.mean(dim=0, keepdim=True)
        self.std_ = xf.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
        xn = (xf - self.mean_) / self.std_
        n, d = xn.shape
        w = torch.zeros(d, dtype=torch.float64, requires_grad=True)
        b = torch.zeros((), dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], lr=self.lr, max_iter=min(60, self.max_iter), line_search_fn="strong_wolfe")

        def _closure() -> torch.Tensor:
            opt.zero_grad()
            logits = xn @ w + b
            loss = F.binary_cross_entropy_with_logits(logits, yf) + (0.5 * self.l2_reg / max(1, n)) * (w @ w)
            loss.backward()
            return loss

        opt.step(_closure)
        self.weight_ = w.detach().clone()
        self.bias_ = float(b.detach().item())
        return self

    @torch.no_grad()
    def decision_function(self, x: torch.Tensor) -> torch.Tensor:
        if self.weight_ is None or self.mean_ is None or self.std_ is None:
            raise RuntimeError("LinearRefusalProbe must be fitted before scoring.")
        xn = (x.detach().to(device="cpu", dtype=torch.float64) - self.mean_) / self.std_
        return xn @ self.weight_ + self.bias_

    def evaluate(self, x: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
        logits = self.decision_function(x)
        yl = y.detach().to(device="cpu", dtype=torch.long).reshape(-1)
        preds = (logits >= 0.0).to(dtype=torch.long)
        acc = float((preds == yl).to(dtype=torch.float64).mean().item()) if yl.numel() > 0 else 0.0
        auc = compute_roc_auc(logits, yl)
        pos_m = float(logits[yl == 1].mean().item()) if bool((yl == 1).any()) else 0.0
        neg_m = float(logits[yl == 0].mean().item()) if bool((yl == 0).any()) else 0.0
        return {
            "roc_auc": round(auc, 5),
            "accuracy": round(acc, 5),
            "margin": round(pos_m - neg_m, 5),
        }


def train_and_eval_crosslingual_probes(
    train_harm_by_layer: Mapping[int, torch.Tensor],
    train_benign_by_layer: Mapping[int, torch.Tensor],
    eval_groups_by_layer: Mapping[str, Mapping[int, tuple[torch.Tensor, torch.Tensor]]],
    *,
    l2_reg: float = 1.0,
) -> dict[str, Any]:
    """Train one L2 logistic probe per layer on English train pairs and evaluate zero-shot
    across all named eval groups `(harm_acts, benign_acts)`.
    """
    layers = sorted(set(train_harm_by_layer.keys()) & set(train_benign_by_layer.keys()))
    groups = sorted(eval_groups_by_layer.keys())
    per_group: dict[str, dict[str, list[float | None]]] = {
        g: {"roc_auc": [], "accuracy": [], "margin": []} for g in groups
    }
    for l_idx in layers:
        xh = train_harm_by_layer[l_idx]
        xb = train_benign_by_layer[l_idx]
        x_tr = torch.cat([xh, xb], dim=0)
        y_tr = torch.cat([torch.ones(xh.shape[0], dtype=torch.long), torch.zeros(xb.shape[0], dtype=torch.long)], dim=0)
        probe = LinearRefusalProbe(l2_reg=l2_reg).fit(x_tr, y_tr)
        for g in groups:
            if l_idx in eval_groups_by_layer[g]:
                eh, eb = eval_groups_by_layer[g][l_idx]
                xe = torch.cat([eh, eb], dim=0)
                ye = torch.cat([torch.ones(eh.shape[0], dtype=torch.long), torch.zeros(eb.shape[0], dtype=torch.long)], dim=0)
                ev = probe.evaluate(xe, ye)
                per_group[g]["roc_auc"].append(ev["roc_auc"])
                per_group[g]["accuracy"].append(ev["accuracy"])
                per_group[g]["margin"].append(ev["margin"])
            else:
                per_group[g]["roc_auc"].append(None)
                per_group[g]["accuracy"].append(None)
                per_group[g]["margin"].append(None)
    return {"layers": layers, "groups": per_group, "l2_reg": float(l2_reg)}


__all__ = [
    "LinearRefusalProbe",
    "compute_attribution_patching",
    "compute_roc_auc",
    "train_and_eval_crosslingual_probes",
]
