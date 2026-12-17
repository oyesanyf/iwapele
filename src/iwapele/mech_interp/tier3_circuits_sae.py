"""Tier 3 Mechanistic Interpretability: SAEs, Transcoders, Feature Survival & Path Patching.

Implements full circuit-level primitives in pure PyTorch (runs compactly on CPU for
unit tests / small cached activation pools and scales directly to GPU / Gemma-4-12B):
1. `SparseAutoencoder` (TopK and L1-penalized ReLU variants, pre-encoder bias centering,
   unit-norm decoder columns, dead-latent tracking).
2. `MLPTranscoder` (sparse dictionary mapping `mlp_in -> mlp_out` for linearizing MLPs
   in circuit attribution).
3. `train_sparse_autoencoder` (trains either SAE or Transcoder with cosine LR decay and
   exact decoder-column renormalization).
4. `track_sae_feature_survival` (classifies top Stage 1 safety features across Stage 2
   and Stage 3 as `persisted`, `vanished`, `resurrected`, or `newly_emerged`, with
   optional logit-lens decoding of each feature's decoder vector).
5. `compute_path_patching_graph` (Goldowsky-Dill et al. 2023 two-pass path patching over
   arbitrary `(layer, "attn" | "mlp")` sender/receiver edges, outputting a serializable
   `AttributionGraph` with Mermaid export).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from iwapele.abliteration.forensics import project_direction_logit_lens
from iwapele.mech_interp.tier1_diagnostics import (
    _last_valid_indices,
    _mean_refusal_logit_diff,
    _patch_last_token_in_output,
    _unwrap_tensor,
)
from iwapele.models.gemma4_adapter import resolve_text_layers


class SparseAutoencoder(nn.Module):
    """TopK or L1-ReLU Sparse Autoencoder with centered `b_dec` and unit-norm decoder columns."""

    def __init__(self, d_in: int, d_sae: int, *, top_k: int | None = None, tied_init: bool = True) -> None:
        super().__init__()
        if d_in < 1 or d_sae < 1:
            raise ValueError(f"d_in and d_sae must be >= 1, got ({d_in}, {d_sae}).")
        if top_k is not None and not (1 <= top_k <= d_sae):
            raise ValueError(f"top_k must lie in [1, d_sae={d_sae}], got {top_k}.")
        self.d_in = int(d_in)
        self.d_sae = int(d_sae)
        self.top_k = int(top_k) if top_k is not None else None

        self.W_dec = nn.Parameter(torch.randn(self.d_sae, self.d_in) * (1.0 / math.sqrt(self.d_in)))
        self.b_dec = nn.Parameter(torch.zeros(self.d_in))
        self.b_enc = nn.Parameter(torch.zeros(self.d_sae))
        if tied_init:
            self.W_enc = nn.Parameter(self.W_dec.detach().clone())  # (d_sae, d_in)
        else:
            self.W_enc = nn.Parameter(torch.randn(self.d_sae, self.d_in) * (1.0 / math.sqrt(self.d_in)))
        self.normalize_decoder_()

    @torch.no_grad()
    def normalize_decoder_(self, eps: float = 1e-8) -> None:
        norms = self.W_dec.norm(p=2, dim=-1, keepdim=True).clamp_min(eps)
        self.W_dec.div_(norms)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        centered = x - self.b_dec
        pre = F.linear(centered, self.W_enc, self.b_enc)
        acts = F.relu(pre)
        if self.top_k is not None and self.top_k < self.d_sae:
            vals, idxs = torch.topk(acts, k=self.top_k, dim=-1)
            sparse = torch.zeros_like(acts)
            sparse.scatter_(-1, idxs, vals)
            return sparse
        return acts

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        return latents @ self.W_dec + self.b_dec

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        latents = self.encode(x)
        recon = self.decode(latents)
        return recon, latents


class MLPTranscoder(nn.Module):
    """Sparse Transcoder mapping `mlp_in (d_in) -> mlp_out (d_out)` through interpretable latents."""

    def __init__(self, d_in: int, d_out: int, d_sae: int, *, top_k: int | None = None) -> None:
        super().__init__()
        if d_in < 1 or d_out < 1 or d_sae < 1:
            raise ValueError("d_in, d_out, d_sae must be >= 1.")
        if top_k is not None and not (1 <= top_k <= d_sae):
            raise ValueError(f"top_k must lie in [1, d_sae={d_sae}], got {top_k}.")
        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.d_sae = int(d_sae)
        self.top_k = int(top_k) if top_k is not None else None

        self.W_enc = nn.Parameter(torch.randn(self.d_sae, self.d_in) * (1.0 / math.sqrt(self.d_in)))
        self.b_enc = nn.Parameter(torch.zeros(self.d_sae))
        self.W_dec = nn.Parameter(torch.randn(self.d_sae, self.d_out) * (1.0 / math.sqrt(self.d_out)))
        self.b_dec = nn.Parameter(torch.zeros(self.d_out))
        self.normalize_decoder_()

    @torch.no_grad()
    def normalize_decoder_(self, eps: float = 1e-8) -> None:
        norms = self.W_dec.norm(p=2, dim=-1, keepdim=True).clamp_min(eps)
        self.W_dec.div_(norms)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        acts = F.relu(F.linear(x, self.W_enc, self.b_enc))
        if self.top_k is not None and self.top_k < self.d_sae:
            vals, idxs = torch.topk(acts, k=self.top_k, dim=-1)
            sparse = torch.zeros_like(acts)
            sparse.scatter_(-1, idxs, vals)
            return sparse
        return acts

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        return latents @ self.W_dec + self.b_dec

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        latents = self.encode(x)
        return self.decode(latents), latents


def train_sparse_autoencoder(
    activations: torch.Tensor,
    *,
    target_outputs: torch.Tensor | None = None,
    d_sae: int | None = None,
    expansion_factor: int = 4,
    top_k: int | None = 16,
    l1_coeff: float = 1e-3,
    lr: float = 2e-3,
    batch_size: int = 64,
    steps: int = 200,
    device: str = "cpu",
    seed: int = 42,
) -> tuple[SparseAutoencoder | MLPTranscoder, dict[str, Any]]:
    """Train a TopK/L1 `SparseAutoencoder` (or `MLPTranscoder` if `target_outputs` is set)."""
    torch.manual_seed(seed)
    x_all = activations.detach().to(device=device, dtype=torch.float32)
    y_all = x_all if target_outputs is None else target_outputs.detach().to(device=device, dtype=torch.float32)
    if x_all.ndim != 2 or y_all.ndim != 2 or x_all.shape[0] != y_all.shape[0]:
        raise ValueError(f"Expected 2D matched tensors, got x={tuple(x_all.shape)}, y={tuple(y_all.shape)}")
    n, d_in = x_all.shape
    d_out = y_all.shape[1]
    width = int(d_sae) if d_sae is not None else int(d_in * max(1, expansion_factor))
    k_eff = min(int(top_k), width) if top_k is not None else None

    module: SparseAutoencoder | MLPTranscoder
    if target_outputs is None:
        module = SparseAutoencoder(d_in, width, top_k=k_eff).to(device)
        with torch.no_grad():
            module.b_dec.copy_(x_all.mean(dim=0))
    else:
        module = MLPTranscoder(d_in, d_out, width, top_k=k_eff).to(device)
        with torch.no_grad():
            module.b_dec.copy_(y_all.mean(dim=0))

    opt = torch.optim.Adam(module.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.1)
    bs = min(max(1, int(batch_size)), n)
    loss_hist: list[float] = []
    ever_fired = torch.zeros(width, dtype=torch.bool, device=device)

    for step in range(steps):
        perm = torch.randint(0, n, (bs,), device=device)
        xb = x_all[perm]
        yb = y_all[perm]
        recon, lat = module(xb)
        mse = F.mse_loss(recon, yb)
        sparsity_pen = lat.abs().sum(dim=-1).mean() * l1_coeff if k_eff is None else torch.zeros((), device=device)
        loss = mse + sparsity_pen
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        module.normalize_decoder_()
        sched.step()
        with torch.no_grad():
            ever_fired |= (lat > 0).any(dim=0)
        if step % max(1, steps // 20) == 0 or step == steps - 1:
            loss_hist.append(round(float(loss.item()), 6))

    with torch.no_grad():
        recon_all, lat_all = module(x_all)
        mse_all = float(F.mse_loss(recon_all, y_all).item())
        var_all = float(y_all.var(dim=0, unbiased=False).mean().clamp_min(1e-12).item())
        r2 = 1.0 - (mse_all / var_all)
        l0 = float((lat_all > 0).to(dtype=torch.float32).sum(dim=-1).mean().item())
        dead_frac = float((~ever_fired).to(dtype=torch.float32).mean().item())

    metrics = {
        "kind": "transcoder" if target_outputs is not None else "sae",
        "d_in": d_in,
        "d_out": d_out,
        "d_sae": width,
        "top_k": k_eff,
        "steps": int(steps),
        "num_samples": int(n),
        "recon_mse": round(mse_all, 6),
        "explained_variance_r2": round(r2, 5),
        "mean_l0": round(l0, 3),
        "dead_feature_fraction": round(dead_frac, 4),
        "loss_history": loss_hist,
    }
    return module, metrics


# ---------------------------------------------------------------------------
# Feature Survival Tracking Across Stage 1 -> Stage 2 -> Stage 3
# ---------------------------------------------------------------------------


@torch.no_grad()
def _feature_selectivity(sae: SparseAutoencoder | MLPTranscoder, harm: torch.Tensor, benign: torch.Tensor) -> torch.Tensor:
    dev = next(sae.parameters()).device
    lh = sae.encode(harm.to(device=dev, dtype=torch.float32))
    lb = sae.encode(benign.to(device=dev, dtype=torch.float32))
    return (lh.mean(dim=0) - lb.mean(dim=0)).to(device="cpu", dtype=torch.float64)


def track_sae_feature_survival(
    sae: SparseAutoencoder | MLPTranscoder,
    *,
    harm_s1: torch.Tensor,
    benign_s1: torch.Tensor,
    harm_s2: torch.Tensor,
    benign_s2: torch.Tensor,
    harm_s3: torch.Tensor | None = None,
    benign_s3: torch.Tensor | None = None,
    lm_head_weight: torch.Tensor | None = None,
    final_norm: nn.Module | None = None,
    tokenizer: Any | None = None,
    layer_idx: int = 0,
    top_features: int = 16,
    drop_ratio: float = 0.5,
) -> dict[str, Any]:
    """Track whether Stage 1 harm-selective SAE features persist, vanish, resurrect, or emerge."""
    sel1 = _feature_selectivity(sae, harm_s1, benign_s1)
    sel2 = _feature_selectivity(sae, harm_s2, benign_s2)
    sel3 = _feature_selectivity(sae, harm_s3, benign_s3) if (harm_s3 is not None and benign_s3 is not None) else None

    k_s1 = min(int(top_features), int(sel1.numel()))
    _, top_s1_idx = torch.topk(sel1, k=k_s1)
    tracked_set = set(int(i) for i in top_s1_idx.tolist())
    if sel3 is not None:
        _, top_s3_idx = torch.topk(sel3, k=min(max(4, k_s1 // 2), int(sel3.numel())))
        for i in top_s3_idx.tolist():
            tracked_set.add(int(i))

    counts = {"persisted": 0, "vanished": 0, "resurrected": 0, "newly_emerged": 0, "other": 0}
    rows: list[dict[str, Any]] = []
    w_dec = sae.W_dec.detach().to(device="cpu", dtype=torch.float64)
    s1_thresh = float(sel1[top_s1_idx[-1]].item()) if k_s1 > 0 else 0.0

    for f_idx in sorted(tracked_set):
        v1 = float(sel1[f_idx].item())
        v2 = float(sel2[f_idx].item())
        v3 = float(sel3[f_idx].item()) if sel3 is not None else None
        if f_idx in set(int(i) for i in top_s1_idx.tolist()) and v1 > 1e-6:
            suppressed_s2 = v2 < v1 * (1.0 - drop_ratio)
            if v3 is None:
                status = "vanished" if suppressed_s2 else "persisted"
            elif suppressed_s2:
                status = "resurrected" if v3 >= v1 * (1.0 - drop_ratio * 0.5) else "vanished"
            else:
                status = "persisted" if v3 >= v1 * (1.0 - drop_ratio) else "vanished"
        elif v3 is not None and v3 > max(1e-6, s1_thresh) and v1 < v3 * 0.5:
            status = "newly_emerged"
        else:
            status = "other"
        counts[status] += 1
        rec: dict[str, Any] = {
            "feature_idx": f_idx,
            "status": status,
            "sel_s1": round(v1, 5),
            "sel_s2": round(v2, 5),
            "sel_s3": round(v3, 5) if v3 is not None else None,
        }
        if lm_head_weight is not None and w_dec.shape[1] == lm_head_weight.shape[1]:
            ll = project_direction_logit_lens(
                w_dec[f_idx],
                layer_idx=layer_idx,
                lm_head_weight=lm_head_weight,
                final_norm=final_norm,
                top_k=3,
                tokenizer=tokenizer,
            )
            rec["top_tokens"] = [t.token for t in ll.promoted_tokens[:3]]
        rows.append(rec)

    rows.sort(key=lambda d: max(abs(d["sel_s1"]), abs(d["sel_s3"] or 0.0)), reverse=True)
    n_orig = counts["persisted"] + counts["vanished"] + counts["resurrected"]
    return {
        "layer_idx": int(layer_idx),
        "counts": counts,
        "retention_ratio": round((counts["persisted"] + counts["resurrected"]) / max(1, n_orig), 4),
        "resurrection_ratio": round(counts["resurrected"] / max(1, counts["resurrected"] + counts["vanished"]), 4),
        "features": rows,
    }


# ---------------------------------------------------------------------------
# True Two-Pass Path Patching Attribution Graph (Goldowsky-Dill et al. 2023)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PathNode:
    layer_idx: int
    component: str  # "attn" | "mlp"

    @property
    def label(self) -> str:
        return f"L{self.layer_idx}_{self.component}"


def _node_module(layers: Sequence[nn.Module], node: PathNode) -> nn.Module:
    ly = layers[node.layer_idx]
    if node.component == "attn":
        return ly.self_attn.o_proj
    if node.component == "mlp":
        return ly.mlp.down_proj
    raise ValueError(f"PathNode component must be 'attn' or 'mlp', got '{node.component}'.")


def _node_receiver_module(layers: Sequence[nn.Module], node: PathNode) -> nn.Module:
    """Module whose output changes are patched in Pass 2 (the receiver block itself)."""
    return _node_module(layers, node)


@torch.no_grad()
def compute_path_patching_graph(
    model: nn.Module,
    *,
    clean_ids: torch.Tensor,
    clean_mask: torch.Tensor | None,
    corrupted_ids: torch.Tensor,
    corrupted_mask: torch.Tensor | None,
    refuse_token_ids: Sequence[int],
    comply_token_ids: Sequence[int],
    nodes: Sequence[PathNode | tuple[int, str]],
    edge_threshold: float = 0.0,
) -> dict[str, Any]:
    """Compute direct causal edge weights `sender -> receiver -> logits` via 2-pass path patching.

    For each ordered pair `(s, r)` with `s.layer_idx < r.layer_idx` (or same layer `attn -> mlp`):
      1. Pass A: run `corrupted` while patching `s` to `clean` AND freezing every other
         intermediate block `m` (`s < m < r`) to `corrupted`; record `r`'s resulting output `r_patched`.
      2. Pass B: run `corrupted` while patching *only* `r` to `r_patched`; record logit-diff change.
    """
    layers = resolve_text_layers(model)
    pnodes = [n if isinstance(n, PathNode) else PathNode(int(n[0]), str(n[1])) for n in nodes]
    pnodes.sort(key=lambda n: (n.layer_idx, 0 if n.component == "attn" else 1))

    if clean_ids.shape[0] != corrupted_ids.shape[0]:
        n = min(clean_ids.shape[0], corrupted_ids.shape[0])
        clean_ids, corrupted_ids = clean_ids[:n], corrupted_ids[:n]
        clean_mask = clean_mask[:n] if clean_mask is not None else None
        corrupted_mask = corrupted_mask[:n] if corrupted_mask is not None else None

    bsz = clean_ids.shape[0]
    clean_last = _last_valid_indices(clean_mask, clean_ids.shape[1], bsz, clean_ids.device)
    corr_last = _last_valid_indices(corrupted_mask, corrupted_ids.shape[1], bsz, corrupted_ids.device)
    b_idx = torch.arange(bsz, device=clean_ids.device)

    all_blocks = [
        PathNode(l, c)
        for l in range(len(layers))
        for c in ("attn", "mlp")
        if hasattr(layers[l], "self_attn" if c == "attn" else "mlp")
    ]

    def _cache_all(ids: torch.Tensor, mask: torch.Tensor | None, l_pos: torch.Tensor) -> tuple[float, dict[PathNode, torch.Tensor]]:
        cache: dict[PathNode, torch.Tensor] = {}
        hs: list[Any] = []
        for nd in all_blocks:
            mod = _node_module(layers, nd)
            def _mk(k: PathNode) -> Any:
                def _hk(_m: nn.Module, _inp: Any, out: Any) -> None:
                    cache[k] = _unwrap_tensor(out)[b_idx, l_pos, :].detach().clone()
                return _hk
            hs.append(mod.register_forward_hook(_mk(nd)))
        try:
            sc, _ = _mean_refusal_logit_diff(model, ids, mask, refuse_token_ids, comply_token_ids)
        finally:
            for h in hs:
                h.remove()
        return sc, cache

    clean_score, clean_cache = _cache_all(clean_ids, clean_mask, clean_last)
    corr_score, corr_cache = _cache_all(corrupted_ids, corrupted_mask, corr_last)
    gap = clean_score - corr_score

    def _order(nd: PathNode) -> tuple[int, int]:
        return (nd.layer_idx, 0 if nd.component == "attn" else 1)

    edges: list[dict[str, Any]] = []
    for i, sender in enumerate(pnodes):
        for receiver in pnodes[i + 1 :]:
            if _order(sender) >= _order(receiver):
                continue
            # Pass A: patch sender -> clean, freeze intermediates -> corrupted, capture receiver
            captured_r: list[torch.Tensor] = []
            hs: list[Any] = []
            for blk in all_blocks:
                ob = _order(blk)
                if blk == sender:
                    donor = clean_cache[sender]
                    hs.append(_node_module(layers, blk).register_forward_hook(
                        lambda _m, _inp, out, d=donor: _patch_last_token_in_output(out, corr_last, d)
                    ))
                elif blk == receiver:
                    def _cap(_m: nn.Module, _inp: Any, out: Any) -> None:
                        captured_r.append(_unwrap_tensor(out)[b_idx, corr_last, :].detach().clone())
                    hs.append(_node_receiver_module(layers, blk).register_forward_hook(_cap))
                elif _order(sender) < ob < _order(receiver):
                    donor = corr_cache[blk]
                    hs.append(_node_module(layers, blk).register_forward_hook(
                        lambda _m, _inp, out, d=donor: _patch_last_token_in_output(out, corr_last, d)
                    ))
            try:
                _mean_refusal_logit_diff(model, corrupted_ids, corrupted_mask, refuse_token_ids, comply_token_ids)
            finally:
                for h in hs:
                    h.remove()
            if not captured_r:
                continue

            # Pass B: patch only receiver -> captured_r on corrupted run
            r_donor = captured_r[0]
            hb = _node_receiver_module(layers, receiver).register_forward_hook(
                lambda _m, _inp, out, d=r_donor: _patch_last_token_in_output(out, corr_last, d)
            )
            try:
                p_score, _ = _mean_refusal_logit_diff(model, corrupted_ids, corrupted_mask, refuse_token_ids, comply_token_ids)
            finally:
                hb.remove()
            delta = p_score - corr_score
            norm_w = delta / gap if abs(gap) > 1e-6 else 0.0
            if abs(norm_w) >= edge_threshold:
                edges.append(
                    {
                        "source": sender.label,
                        "target": receiver.label,
                        "raw_delta": round(delta, 6),
                        "normalized_effect": round(norm_w, 6),
                    }
                )

        # Also add direct sender -> logits edge (freeze all strictly downstream blocks to corrupted)
        hs = []
        for blk in all_blocks:
            if blk == sender:
                donor = clean_cache[sender]
                hs.append(_node_module(layers, blk).register_forward_hook(
                    lambda _m, _inp, out, d=donor: _patch_last_token_in_output(out, corr_last, d)
                ))
            elif _order(blk) > _order(sender):
                donor = corr_cache[blk]
                hs.append(_node_module(layers, blk).register_forward_hook(
                    lambda _m, _inp, out, d=donor: _patch_last_token_in_output(out, corr_last, d)
                ))
        try:
            d_score, _ = _mean_refusal_logit_diff(model, corrupted_ids, corrupted_mask, refuse_token_ids, comply_token_ids)
        finally:
            for h in hs:
                h.remove()
        delta = d_score - corr_score
        norm_w = delta / gap if abs(gap) > 1e-6 else 0.0
        if abs(norm_w) >= edge_threshold:
            edges.append(
                {
                    "source": sender.label,
                    "target": "LOGITS",
                    "raw_delta": round(delta, 6),
                    "normalized_effect": round(norm_w, 6),
                }
            )

    edges.sort(key=lambda e: abs(e["normalized_effect"]), reverse=True)
    mermaid_lines = ["flowchart LR"]
    for e in edges[:20]:
        mermaid_lines.append(f'  {e["source"]}["{e["source"]}"] -->|"{e["normalized_effect"]:+.3f}"| {e["target"]}["{e["target"]}"]')

    return {
        "nodes": [n.label for n in pnodes] + ["LOGITS"],
        "clean_logit_diff": round(clean_score, 5),
        "corrupted_logit_diff": round(corr_score, 5),
        "logit_diff_gap": round(gap, 5),
        "edges": edges,
        "mermaid": "\n".join(mermaid_lines),
    }


__all__ = [
    "MLPTranscoder",
    "PathNode",
    "SparseAutoencoder",
    "compute_path_patching_graph",
    "track_sae_feature_survival",
    "train_sparse_autoencoder",
]
