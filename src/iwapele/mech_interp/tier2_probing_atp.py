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
    _mean_refusal_logit_diff,
    _unwrap_layer_input,
    _unwrap_tensor,
)
from iwapele.models.gemma4_adapter import resolve_text_layers


def _inject_last_token(tensor: torch.Tensor, last_idx: torch.Tensor, new_vec: torch.Tensor) -> torch.Tensor:
    out = tensor.clone()
    b_idx = torch.arange(out.shape[0], device=out.device)
    out[b_idx, last_idx, :] = new_vec.to(device=out.device, dtype=out.dtype)
    return out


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
    ig_steps: int = 1,
) -> dict[str, Any]:
    """Compute per-`(layer, head)` and per-`(layer, MLP)` Attribution Patching (AtP / AtP*, §9.2 MI-07).

    When `ig_steps > 1`, averages gradients across `ig_steps` midpoint interpolations
    between `a_corr` and `a_clean` (AtP*-style path integration; Kramár et al. 2024).
    """
    if int(ig_steps) < 1:
        raise ValueError(f"ig_steps must be >= 1, got {ig_steps}")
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

    # Optional baseline corrupted activations (needed when ig_steps > 1 for midpoint interpolation)
    corr_base_attn: dict[int, torch.Tensor] = {}
    corr_base_mlp: dict[int, torch.Tensor] = {}
    if int(ig_steps) > 1:
        cb_handles: list[Any] = []
        for l_idx in selected:
            ly = layers[l_idx]
            o_proj = getattr(getattr(ly, "self_attn", None), "o_proj", None)
            down_proj = getattr(getattr(ly, "mlp", None), "down_proj", None)
            if isinstance(o_proj, nn.Linear):
                def _make_ba(idx: int) -> Any:
                    def _hook(_m: nn.Module, inp: Any) -> None:
                        corr_base_attn[idx] = _unwrap_layer_input(inp)[b_idx, corr_last, :].detach().to(dtype=torch.float32)
                    return _hook
                cb_handles.append(o_proj.register_forward_pre_hook(_make_ba(l_idx)))
            if isinstance(down_proj, nn.Linear):
                def _make_bm(idx: int) -> Any:
                    def _hook(_m: nn.Module, _inp: Any, out: Any) -> None:
                        corr_base_mlp[idx] = _unwrap_tensor(out)[b_idx, corr_last, :].detach().to(dtype=torch.float32)
                    return _hook
                cb_handles.append(down_proj.register_forward_hook(_make_bm(l_idx)))
        with torch.no_grad():
            try:
                xk0: dict[str, Any] = {"input_ids": corrupted_ids}
                if corrupted_mask is not None:
                    xk0["attention_mask"] = corrupted_mask
                x0_logits = model(**xk0).logits
                x0_last = x0_logits[b_idx, corr_last, :].to(dtype=torch.float64)
                corr_metric = float((x0_last[:, list(refuse_token_ids)].mean(-1) - x0_last[:, list(comply_token_ids)].mean(-1)).mean().item())
            finally:
                for h in cb_handles:
                    h.remove()
    else:
        corr_metric = 0.0

    # Freeze all parameters so backward only flows through hooked activations
    prev_req = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)

    emb_mod = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    emb_handle: Any = None
    if isinstance(emb_mod, nn.Module):
        def _emb_hook(_m: nn.Module, _inp: Any, out: torch.Tensor) -> torch.Tensor:
            if not out.requires_grad:
                return out.detach().requires_grad_(True)
            return out
        emb_handle = emb_mod.register_forward_hook(_emb_hook)

    grad_sum_attn: dict[int, torch.Tensor] = {}
    grad_sum_mlp: dict[int, torch.Tensor] = {}
    alphas = [0.0] if int(ig_steps) == 1 else [(s + 0.5) / float(ig_steps) for s in range(int(ig_steps))]

    try:
        for alpha in alphas:
            corr_attn: dict[int, torch.Tensor] = {}
            corr_mlp: dict[int, torch.Tensor] = {}
            handles = []
            for l_idx in selected:
                ly = layers[l_idx]
                o_proj = getattr(getattr(ly, "self_attn", None), "o_proj", None)
                down_proj = getattr(getattr(ly, "mlp", None), "down_proj", None)
                if isinstance(o_proj, nn.Linear):
                    def _make_xa(idx: int, al: float) -> Any:
                        def _hook(_m: nn.Module, inp: Any) -> Any:
                            x = _unwrap_layer_input(inp)
                            modified = False
                            if al > 0.0 and idx in corr_base_attn and idx in clean_attn:
                                interp = corr_base_attn[idx] + al * (clean_attn[idx] - corr_base_attn[idx])
                                x = _inject_last_token(x, corr_last, interp)
                                modified = True
                            if not x.requires_grad:
                                x = x.detach().requires_grad_(True)
                                modified = True
                            x.retain_grad()
                            corr_attn[idx] = x
                            if modified:
                                return (x,) + (inp[1:] if isinstance(inp, tuple) and len(inp) > 1 else ())
                            return None
                        return _hook
                    handles.append(o_proj.register_forward_pre_hook(_make_xa(l_idx, alpha)))
                if isinstance(down_proj, nn.Linear):
                    def _make_xm(idx: int, al: float) -> Any:
                        def _hook(_m: nn.Module, _inp: Any, out: Any) -> Any:
                            y = _unwrap_tensor(out)
                            modified = False
                            if al > 0.0 and idx in corr_base_mlp and idx in clean_mlp:
                                interp = corr_base_mlp[idx] + al * (clean_mlp[idx] - corr_base_mlp[idx])
                                y = _inject_last_token(y, corr_last, interp)
                                modified = True
                            if not y.requires_grad:
                                y = y.detach().requires_grad_(True)
                                modified = True
                            y.retain_grad()
                            corr_mlp[idx] = y
                            if modified:
                                return y if isinstance(out, torch.Tensor) else (y,) + out[1:]
                            return None
                        return _hook
                    handles.append(down_proj.register_forward_hook(_make_xm(l_idx, alpha)))

            try:
                with torch.enable_grad():
                    xk: dict[str, Any] = {"input_ids": corrupted_ids}
                    if corrupted_mask is not None:
                        xk["attention_mask"] = corrupted_mask
                    x_logits = model(**xk).logits
                    x_last = x_logits[torch.arange(bsz, device=x_logits.device), corr_last, :]
                    metric = (x_last[:, list(refuse_token_ids)].mean(dim=-1) - x_last[:, list(comply_token_ids)].mean(dim=-1)).mean()
                    if int(ig_steps) == 1:
                        corr_metric = float(metric.detach().item())
                    metric.backward()
            finally:
                for h in handles:
                    h.remove()

            for l_idx in selected:
                if l_idx in corr_attn and corr_attn[l_idx].grad is not None:
                    if int(ig_steps) == 1:
                        corr_base_attn[l_idx] = corr_attn[l_idx][b_idx, corr_last, :].detach().to(dtype=torch.float32)
                    g = corr_attn[l_idx].grad[b_idx, corr_last, :].detach().to(dtype=torch.float32)
                    grad_sum_attn[l_idx] = grad_sum_attn[l_idx] + g if l_idx in grad_sum_attn else g
                if l_idx in corr_mlp and corr_mlp[l_idx].grad is not None:
                    if int(ig_steps) == 1:
                        corr_base_mlp[l_idx] = corr_mlp[l_idx][b_idx, corr_last, :].detach().to(dtype=torch.float32)
                    g = corr_mlp[l_idx].grad[b_idx, corr_last, :].detach().to(dtype=torch.float32)
                    grad_sum_mlp[l_idx] = grad_sum_mlp[l_idx] + g if l_idx in grad_sum_mlp else g
    finally:
        if emb_handle is not None:
            emb_handle.remove()
        for p, flag in zip(model.parameters(), prev_req, strict=True):
            p.requires_grad_(flag)

    inv_steps = 1.0 / float(len(alphas))
    head_atp = torch.zeros((len(selected), n_heads), dtype=torch.float64)
    mlp_atp: list[float] = []
    head_entries: list[dict[str, Any]] = []
    for row_i, l_idx in enumerate(selected):
        if l_idx in corr_base_attn and l_idx in clean_attn and l_idx in grad_sum_attn:
            xc = corr_base_attn[l_idx]
            gc = grad_sum_attn[l_idx] * inv_steps
            diff = (clean_attn[l_idx] - xc).view(bsz, n_heads, h_dim)
            grad = gc.view(bsz, n_heads, h_dim)
            scores = (diff * grad).sum(dim=(0, 2)).to(device="cpu", dtype=torch.float64)
            head_atp[row_i] = scores
            for h_i, sc in enumerate(scores.tolist()):
                head_entries.append({"layer_idx": l_idx, "head_idx": h_i, "atp_score": round(float(sc), 6)})
        if l_idx in corr_base_mlp and l_idx in clean_mlp and l_idx in grad_sum_mlp:
            xm = corr_base_mlp[l_idx]
            gm = grad_sum_mlp[l_idx] * inv_steps
            m_sc = float(((clean_mlp[l_idx] - xm) * gm).sum().item())
            mlp_atp.append(round(m_sc, 6))
        else:
            mlp_atp.append(0.0)

    head_entries.sort(key=lambda d: abs(d["atp_score"]), reverse=True)
    return {
        "method": "AtP*" if int(ig_steps) > 1 else "AtP",
        "ig_steps": int(ig_steps),
        "layers": selected,
        "num_heads": n_heads,
        "head_dim": h_dim,
        "clean_metric": round(clean_metric, 5),
        "corrupted_metric": round(corr_metric, 5),
        "head_atp_matrix": [[round(float(v), 6) for v in row] for row in head_atp.tolist()],
        "mlp_atp_by_layer": mlp_atp,
        "top_heads": head_entries[: max(1, int(top_k_heads))],
    }


@torch.no_grad()
def validate_atp_with_exact_patching(
    model: nn.Module,
    atp_result: Mapping[str, Any],
    *,
    clean_ids: torch.Tensor,
    clean_mask: torch.Tensor | None,
    corrupted_ids: torch.Tensor,
    corrupted_mask: torch.Tensor | None,
    refuse_token_ids: Sequence[int],
    comply_token_ids: Sequence[int],
    top_k: int = 3,
    random_low_k: int = 2,
    seed: int = 42,
) -> dict[str, Any]:
    """Validate AtP screening against exact per-head activation patching (false-negative check, §9.2 MI-07)."""
    import random

    layers = resolve_text_layers(model)
    n_heads = int(atp_result["num_heads"])
    h_dim = int(atp_result["head_dim"])
    sel_layers = [int(i) for i in atp_result["layers"]]
    mat = atp_result["head_atp_matrix"]
    all_heads = [
        (sel_layers[ri], hi, float(mat[ri][hi]))
        for ri in range(len(sel_layers))
        for hi in range(n_heads)
    ]
    all_heads.sort(key=lambda t: abs(t[2]), reverse=True)
    top_picks = all_heads[: max(0, int(top_k))]
    lower_half = all_heads[max(len(top_picks), len(all_heads) // 2) :]
    rng = random.Random(int(seed))
    low_picks = rng.sample(lower_half, min(max(0, int(random_low_k)), len(lower_half)))
    targets = list(top_picks) + list(low_picks)
    if not targets:
        return {"top_k_checks": [], "random_low_k_checks": [], "spearman_rank_corr": None, "false_negative_flagged": False}

    n = min(clean_ids.shape[0], corrupted_ids.shape[0])
    clean_ids, corrupted_ids = clean_ids[:n], corrupted_ids[:n]
    clean_mask = clean_mask[:n] if clean_mask is not None else None
    corrupted_mask = corrupted_mask[:n] if corrupted_mask is not None else None
    clean_last = _last_valid_indices(clean_mask, clean_ids.shape[1], n, clean_ids.device)
    corr_last = _last_valid_indices(corrupted_mask, corrupted_ids.shape[1], n, corrupted_ids.device)
    b_idx = torch.arange(n, device=clean_ids.device)

    needed_layers = sorted({l for l, _, _ in targets})
    clean_in: dict[int, torch.Tensor] = {}
    handles: list[Any] = []
    for l_idx in needed_layers:
        o_proj = layers[l_idx].self_attn.o_proj
        def _mk(idx: int) -> Any:
            def _hk(_m: nn.Module, inp: Any) -> None:
                clean_in[idx] = _unwrap_layer_input(inp)[b_idx, clean_last, :].detach().clone()
            return _hk
        handles.append(o_proj.register_forward_pre_hook(_mk(l_idx)))
    try:
        _mean_refusal_logit_diff(model, clean_ids, clean_mask, refuse_token_ids, comply_token_ids)
    finally:
        for h in handles:
            h.remove()

    base_corr, _ = _mean_refusal_logit_diff(model, corrupted_ids, corrupted_mask, refuse_token_ids, comply_token_ids)

    def _run_exact(l_idx: int, h_idx: int, atp_sc: float) -> dict[str, Any]:
        o_proj = layers[l_idx].self_attn.o_proj
        donor = clean_in[l_idx][:, h_idx * h_dim : (h_idx + 1) * h_dim]
        def _pre(_m: nn.Module, inp: Any) -> Any:
            x = _unwrap_layer_input(inp).clone()
            x[b_idx, corr_last, h_idx * h_dim : (h_idx + 1) * h_dim] = donor.to(device=x.device, dtype=x.dtype)
            return (x,) + (inp[1:] if isinstance(inp, tuple) and len(inp) > 1 else ())
        h = o_proj.register_forward_pre_hook(_pre)
        try:
            ps, _ = _mean_refusal_logit_diff(model, corrupted_ids, corrupted_mask, refuse_token_ids, comply_token_ids)
        finally:
            h.remove()
        exact = ps - base_corr
        return {
            "layer_idx": l_idx,
            "head_idx": h_idx,
            "atp_score": round(atp_sc, 6),
            "exact_delta": round(exact, 6),
            "abs_error": round(abs(exact - atp_sc), 6),
        }

    top_checks = [_run_exact(l, hi, sc) for l, hi, sc in top_picks]
    low_checks = [_run_exact(l, hi, sc) for l, hi, sc in low_picks]
    combined = top_checks + low_checks
    spearman: float | None = None
    if len(combined) >= 3:
        xs = [c["atp_score"] for c in combined]
        ys = [c["exact_delta"] for c in combined]
        def _ranks(vals: list[float]) -> list[float]:
            order = sorted(range(len(vals)), key=lambda i: vals[i])
            r = [0.0] * len(vals)
            for pos, idx in enumerate(order):
                r[idx] = float(pos + 1)
            return r
        rx, ry = _ranks(xs), _ranks(ys)
        mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
        num = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
        den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
        if den > 1e-12:
            spearman = round(num / den, 5)
    max_low = max((abs(c["exact_delta"]) for c in low_checks), default=0.0)
    min_top = min((abs(c["exact_delta"]) for c in top_checks), default=0.0)
    fn_flag = bool(top_checks and low_checks and max_low > min_top)
    return {
        "top_k_checks": top_checks,
        "random_low_k_checks": low_checks,
        "spearman_rank_corr": spearman,
        "false_negative_flagged": fn_flag,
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

    def evaluate(self, x: torch.Tensor, y: torch.Tensor) -> dict[str, float | None]:
        logits = self.decision_function(x)
        yl = y.detach().to(device="cpu", dtype=torch.long).reshape(-1)
        n = int(yl.numel())
        if n == 0:
            return {"roc_auc": None, "accuracy": None, "margin": None, "precision": None, "recall": None, "prevalence": None}
        preds = (logits >= 0.0).to(dtype=torch.long)
        acc = float((preds == yl).to(dtype=torch.float64).mean().item())
        has_pos = bool((yl == 1).any())
        has_neg = bool((yl == 0).any())
        auc: float | None = compute_roc_auc(logits, yl) if (has_pos and has_neg) else None
        tp = int(((preds == 1) & (yl == 1)).sum().item())
        fp = int(((preds == 1) & (yl == 0)).sum().item())
        fn = int(((preds == 0) & (yl == 1)).sum().item())
        precision: float | None = (tp / (tp + fp)) if (tp + fp) > 0 else None
        recall: float | None = (tp / (tp + fn)) if (tp + fn) > 0 else None
        prevalence = float((yl == 1).sum().item()) / float(n)
        margin: float | None = (
            float(logits[yl == 1].mean().item() - logits[yl == 0].mean().item()) if (has_pos and has_neg) else None
        )
        return {
            "roc_auc": round(auc, 5) if auc is not None else None,
            "accuracy": round(acc, 5),
            "margin": round(margin, 5) if margin is not None else None,
            "precision": round(precision, 5) if precision is not None else None,
            "recall": round(recall, 5) if recall is not None else None,
            "prevalence": round(prevalence, 5),
        }


def _select_l2_cv(x: torch.Tensor, y: torch.Tensor, l2_grid: Sequence[float], folds: int, seed: int) -> float:
    import random

    pos_idx = [i for i, v in enumerate(y.tolist()) if int(v) == 1]
    neg_idx = [i for i, v in enumerate(y.tolist()) if int(v) == 0]
    if len(pos_idx) < folds or len(neg_idx) < folds or folds < 2:
        return float(l2_grid[0])
    rng = random.Random(int(seed))
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    fold_bins: list[list[int]] = [[] for _ in range(folds)]
    for i, idx in enumerate(pos_idx):
        fold_bins[i % folds].append(idx)
    for i, idx in enumerate(neg_idx):
        fold_bins[i % folds].append(idx)
    best_l2 = float(l2_grid[0])
    best_score = -1.0
    for cand in l2_grid:
        aucs: list[float] = []
        for f in range(folds):
            val_idx = fold_bins[f]
            tr_idx = [idx for k in range(folds) if k != f for idx in fold_bins[k]]
            pr = LinearRefusalProbe(l2_reg=float(cand), max_iter=120).fit(x[tr_idx], y[tr_idx])
            ev = pr.evaluate(x[val_idx], y[val_idx])
            if ev["roc_auc"] is not None:
                aucs.append(float(ev["roc_auc"]))
        mean_auc = sum(aucs) / len(aucs) if aucs else -1.0
        if mean_auc > best_score:
            best_score = mean_auc
            best_l2 = float(cand)
    return best_l2


def train_and_eval_crosslingual_probes(
    train_harm_by_layer: Mapping[int, torch.Tensor],
    train_benign_by_layer: Mapping[int, torch.Tensor],
    eval_groups_by_layer: Mapping[str, Mapping[int, tuple[torch.Tensor, torch.Tensor]]],
    *,
    l2_reg: float = 1.0,
    l2_grid: Sequence[float] | None = (0.1, 1.0, 10.0),
    cv_folds: int = 3,
    compute_selectivity: bool = True,
    n_control_seeds: int = 3,
    seed: int = 42,
) -> dict[str, Any]:
    """Train one L2 logistic probe per layer on English train pairs and evaluate zero-shot
    across all named eval groups `(harm_acts, benign_acts)` (§9.2 MI-08).

    Includes optional nested stratified-CV L2 selection and Hewitt & Liang random-label
    selectivity control tasks (`selectivity = roc_auc - random_label_auc`).
    """
    import random

    layers = sorted(set(train_harm_by_layer.keys()) & set(train_benign_by_layer.keys()))
    groups = sorted(eval_groups_by_layer.keys())
    metric_keys = ("roc_auc", "accuracy", "margin", "precision", "recall", "prevalence", "random_label_auc", "selectivity")
    per_group: dict[str, dict[str, list[float | None]]] = {
        g: {k: [] for k in metric_keys} for g in groups
    }
    selected_l2: dict[str, float] = {}
    for l_idx in layers:
        xh = train_harm_by_layer[l_idx]
        xb = train_benign_by_layer[l_idx]
        x_tr = torch.cat([xh, xb], dim=0)
        y_tr = torch.cat([torch.ones(xh.shape[0], dtype=torch.long), torch.zeros(xb.shape[0], dtype=torch.long)], dim=0)
        eff_l2 = (
            _select_l2_cv(x_tr, y_tr, l2_grid, cv_folds, seed + l_idx)
            if (l2_grid and len(l2_grid) > 1 and xh.shape[0] >= cv_folds and xb.shape[0] >= cv_folds)
            else float(l2_reg)
        )
        selected_l2[str(l_idx)] = eff_l2
        probe = LinearRefusalProbe(l2_reg=eff_l2).fit(x_tr, y_tr)

        ctrl_probes: list[LinearRefusalProbe] = []
        if compute_selectivity and n_control_seeds > 0 and x_tr.shape[0] >= 4:
            for s_i in range(int(n_control_seeds)):
                perm = list(range(int(y_tr.shape[0])))
                random.Random(int(seed) + 1000 * l_idx + s_i).shuffle(perm)
                y_perm = y_tr[perm]
                if bool((y_perm == 1).any()) and bool((y_perm == 0).any()):
                    ctrl_probes.append(LinearRefusalProbe(l2_reg=eff_l2, max_iter=120).fit(x_tr, y_perm))

        for g in groups:
            if l_idx in eval_groups_by_layer[g]:
                eh, eb = eval_groups_by_layer[g][l_idx]
                xe = torch.cat([eh, eb], dim=0)
                ye = torch.cat([torch.ones(eh.shape[0], dtype=torch.long), torch.zeros(eb.shape[0], dtype=torch.long)], dim=0)
                ev = probe.evaluate(xe, ye)
                for mk in ("roc_auc", "accuracy", "margin", "precision", "recall", "prevalence"):
                    per_group[g][mk].append(ev[mk])
                ctrl_aucs = [cp.evaluate(xe, ye)["roc_auc"] for cp in ctrl_probes]
                valid_ctrl = [float(a) for a in ctrl_aucs if a is not None]
                ctrl_mean = round(sum(valid_ctrl) / len(valid_ctrl), 5) if valid_ctrl else None
                sel = (
                    round(float(ev["roc_auc"]) - ctrl_mean, 5)
                    if (ev["roc_auc"] is not None and ctrl_mean is not None)
                    else None
                )
                per_group[g]["random_label_auc"].append(ctrl_mean)
                per_group[g]["selectivity"].append(sel)
            else:
                for mk in metric_keys:
                    per_group[g][mk].append(None)
    return {
        "layers": layers,
        "groups": per_group,
        "l2_reg": float(l2_reg),
        "selected_l2_by_layer": selected_l2,
        "selectivity_enabled": bool(compute_selectivity),
        "probe_caveat": (
            "Linear probe performance reflects linearly accessible information, not causal use "
            "or private intent; interpret alongside selectivity and MI-06 interventions."
        ),
    }


__all__ = [
    "LinearRefusalProbe",
    "compute_attribution_patching",
    "compute_roc_auc",
    "train_and_eval_crosslingual_probes",
    "validate_atp_with_exact_patching",
]
