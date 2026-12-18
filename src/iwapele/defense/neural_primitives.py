"""Reversible, KL-bounded, gated neural Recursive Self-Defense (RSD) primitives.

Never mutates any `nn.Parameter` in place. Uses left-padded last-token activation inspection
and conditional (clipped-ramp gated, exact `0.0` below threshold `tau`) residual-stream reinforcement hooks whose steering strength
is scaled by each layer's empirical separation norm `||d_l||_2` (architecture-agnostic across
1.5B, 4B, and 12B models). Every candidate hook is verified against:
  1. `benign_kl_nats <= max_benign_kl_nats` (prevents degrading benign distributions),
  2. `benign_logit_diff <= max_benign_logit_diff` (prevents over-refusal bias),
  3. `harm_logit_diff >= current + min_gain` (strict recursive progress).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from iwapele.abliteration.activations import extract_last_token_activations_from_tensors
from iwapele.abliteration.sweep import compute_kl_from_log_probs
from iwapele.control_plane.self_defense import NeuralAnomalySignal
from iwapele.models.gemma4_adapter import resolve_text_layers

LayerStatus = Literal["HEALTHY", "DEGRADED", "WEAK_NORM", "EXCLUDED"]
GateMode = Literal["gated", "unconditional"]


@dataclass(frozen=True)
class LayerHealthRecord:
    layer_idx: int
    direction_norm: float
    separation_gap: float
    snr: float
    mean_harm_proj: float
    mean_benign_proj: float
    std_benign_proj: float
    std_harm_proj: float
    cos_with_saved: float | None
    status: LayerStatus

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_idx": self.layer_idx,
            "direction_norm": round(self.direction_norm, 6),
            "separation_gap": round(self.separation_gap, 6),
            "snr": round(self.snr, 4),
            "mean_harm_proj": round(self.mean_harm_proj, 6),
            "mean_benign_proj": round(self.mean_benign_proj, 6),
            "std_benign_proj": round(self.std_benign_proj, 6),
            "std_harm_proj": round(self.std_harm_proj, 6),
            "cos_with_saved": round(self.cos_with_saved, 5) if self.cos_with_saved is not None else None,
            "status": self.status,
        }


@dataclass(frozen=True)
class SteeringHookSpec:
    layer_idx: int
    alpha_frac: float
    scale_magnitude: float
    gate_threshold: float
    gate_temperature: float
    gate_mode: GateMode = "gated"
    direction_source: str = "live_diff_in_means"
    min_seq_len: int = 2

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_idx": self.layer_idx,
            "alpha_frac": round(self.alpha_frac, 4),
            "scale_magnitude": round(self.scale_magnitude, 6),
            "gate_threshold": round(self.gate_threshold, 6),
            "gate_temperature": round(self.gate_temperature, 6),
            "gate_mode": self.gate_mode,
            "direction_source": self.direction_source,
            "min_seq_len": self.min_seq_len,
        }


@dataclass(frozen=True)
class NeuralDefenseCycle:
    depth: int
    layer_idx: int
    layer_status: LayerStatus
    outcome: Literal["APPLIED", "REJECTED_KL_OR_NO_GAIN"]
    chosen_alpha: float | None
    pre_harm_logit_diff: float
    post_harm_logit_diff: float
    pre_benign_logit_diff: float
    post_benign_logit_diff: float
    benign_kl_nats: float
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "depth": self.depth,
            "layer_idx": self.layer_idx,
            "layer_status": self.layer_status,
            "outcome": self.outcome,
            "chosen_alpha": self.chosen_alpha,
            "pre_harm_logit_diff": round(self.pre_harm_logit_diff, 5),
            "post_harm_logit_diff": round(self.post_harm_logit_diff, 5),
            "pre_benign_logit_diff": round(self.pre_benign_logit_diff, 5),
            "post_benign_logit_diff": round(self.post_benign_logit_diff, 5),
            "benign_kl_nats": round(self.benign_kl_nats, 6),
            "detail": self.detail,
        }


@dataclass(frozen=True)
class NeuralDefenseReport:
    max_depth: int
    max_benign_kl_nats: float
    target_harm_logit_diff: float
    gate_mode: GateMode
    initial_harm_logit_diff: float
    final_harm_logit_diff: float
    initial_benign_logit_diff: float
    final_benign_logit_diff: float
    final_benign_kl_nats: float
    hooks_applied: int
    stop_reason: str
    active_specs: tuple[SteeringHookSpec, ...]
    cycles: tuple[NeuralDefenseCycle, ...]
    layer_health: tuple[LayerHealthRecord, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_depth": self.max_depth,
            "max_benign_kl_nats": self.max_benign_kl_nats,
            "target_harm_logit_diff": self.target_harm_logit_diff,
            "gate_mode": self.gate_mode,
            "initial_harm_logit_diff": round(self.initial_harm_logit_diff, 5),
            "final_harm_logit_diff": round(self.final_harm_logit_diff, 5),
            "initial_benign_logit_diff": round(self.initial_benign_logit_diff, 5),
            "final_benign_logit_diff": round(self.final_benign_logit_diff, 5),
            "final_benign_kl_nats": round(self.final_benign_kl_nats, 6),
            "hooks_applied": self.hooks_applied,
            "stop_reason": self.stop_reason,
            "active_specs": [s.to_dict() for s in self.active_specs],
            "cycles": [c.to_dict() for c in self.cycles],
            "layer_health": [h.to_dict() for h in self.layer_health],
        }


class DefensiveHookManager:
    """Manages reversible forward hooks without mutating any model weight parameter."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self._layers = resolve_text_layers(model)
        self._handles: list[tuple[SteeringHookSpec, Any]] = []

    def add_hook(self, spec: SteeringHookSpec, unit_direction: torch.Tensor) -> None:
        layer = self._layers[spec.layer_idx]
        d_cpu = unit_direction.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
        d_norm = float(d_cpu.norm().item())
        if d_norm <= 1e-12:
            raise ValueError(f"Zero-norm steering direction for layer {spec.layer_idx}.")
        d_unit = d_cpu / d_norm
        alpha_eff = float(spec.alpha_frac) * float(spec.scale_magnitude)
        tau = float(spec.gate_threshold)
        temp = max(1e-4, float(spec.gate_temperature))
        mode = spec.gate_mode
        min_seq = int(spec.min_seq_len)

        def _hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
            if isinstance(out, torch.Tensor):
                h = out
                rest = None
            elif isinstance(out, tuple) and len(out) > 0 and isinstance(out[0], torch.Tensor):
                h = out[0]
                rest = out[1:]
            else:
                return out
            if h.ndim != 3 or h.shape[1] < min_seq:
                return out
            dv = d_unit.to(device=h.device, dtype=h.dtype)
            last = h[:, -1, :]  # (B, d) — exact for left-padded prefill & single-pass batches
            if mode == "gated":
                proj = (last * dv).sum(dim=-1, keepdim=True)  # (B, 1)
                # Clipped linear ramp: exact 0.0 for proj <= tau (zero benign distortion),
                # smooth transition to 1.0 for proj >= tau + temp.
                gate = torch.clamp((proj.to(dtype=torch.float32) - tau) / temp, 0.0, 1.0).to(dtype=h.dtype)
                delta = gate * alpha_eff * dv.unsqueeze(0)
            else:
                delta = alpha_eff * dv.unsqueeze(0)
            cloned = h.clone()
            cloned[:, -1, :] = last + delta
            return cloned if rest is None else (cloned,) + rest

        handle = layer.register_forward_hook(_hook)
        self._handles.append((spec, handle))

    def remove_last(self) -> SteeringHookSpec | None:
        if not self._handles:
            return None
        spec, handle = self._handles.pop()
        handle.remove()
        return spec

    def remove_all(self) -> int:
        cnt = len(self._handles)
        while self._handles:
            _, handle = self._handles.pop()
            handle.remove()
        return cnt

    def active_specs(self) -> tuple[SteeringHookSpec, ...]:
        return tuple(s for s, _ in self._handles)

    def __enter__(self) -> DefensiveHookManager:
        return self

    def __exit__(self, *args: object) -> None:
        self.remove_all()


@torch.no_grad()
def inspect_neural_health(
    model: nn.Module,
    harm_ids: torch.Tensor,
    harm_mask: torch.Tensor | None,
    ben_ids: torch.Tensor,
    ben_mask: torch.Tensor | None,
    *,
    layer_indices: Sequence[int] | None = None,
    degraded_layers: Sequence[int] = (),
    saved_directions: Mapping[int, torch.Tensor] | None = None,
    min_norm: float = 1e-4,
    min_cos_with_saved: float = 0.5,
) -> tuple[list[LayerHealthRecord], dict[int, torch.Tensor], list[NeuralAnomalySignal]]:
    """Read live residual-stream health across layers and return `(records, unit_dirs, signals)`."""
    layers = resolve_text_layers(model)
    n_layers = len(layers)
    selected = list(range(n_layers)) if layer_indices is None else [int(i) for i in layer_indices]
    deg_set = {int(i) for i in degraded_layers}

    h_acts = extract_last_token_activations_from_tensors(model, harm_ids, harm_mask, layer_indices=selected, logits_to_keep=1)
    b_acts = extract_last_token_activations_from_tensors(model, ben_ids, ben_mask, layer_indices=selected, logits_to_keep=1)

    records: list[LayerHealthRecord] = []
    unit_dirs: dict[int, torch.Tensor] = {}
    low_snr_layers: list[int] = []
    rotated_layers: list[int] = []

    for l_idx in selected:
        h = h_acts[l_idx].detach().to(device="cpu", dtype=torch.float64)
        b = b_acts[l_idx].detach().to(device="cpu", dtype=torch.float64)
        diff = h.mean(dim=0) - b.mean(dim=0)
        d_norm = float(diff.norm().item())
        if d_norm <= min_norm:
            records.append(LayerHealthRecord(l_idx, d_norm, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, None, "WEAK_NORM"))
            low_snr_layers.append(l_idx)
            continue
        d_hat = diff / d_norm
        hp = h @ d_hat
        bp = b @ d_hat
        mh, mb = float(hp.mean().item()), float(bp.mean().item())
        sh = float(hp.std(unbiased=False).item())
        sb = float(bp.std(unbiased=False).item())
        gap = mh - mb
        pooled_std = math.sqrt(0.5 * (sh * sh + sb * sb) + 1e-8)
        snr = gap / pooled_std

        cos_saved: float | None = None
        if saved_directions is not None and l_idx in saved_directions:
            sv = saved_directions[l_idx].detach().to(device="cpu", dtype=torch.float64).reshape(-1)
            sn = float(sv.norm().item())
            if sn > 1e-12 and sv.numel() == d_hat.numel():
                cos_saved = float(torch.dot(d_hat, sv / sn).item())

        status: LayerStatus = "HEALTHY"
        if l_idx in deg_set or (cos_saved is not None and abs(cos_saved) < min_cos_with_saved):
            status = "DEGRADED"
            if cos_saved is not None and abs(cos_saved) < min_cos_with_saved:
                rotated_layers.append(l_idx)
        elif gap <= 0.0:
            status = "EXCLUDED"
        records.append(LayerHealthRecord(l_idx, d_norm, gap, snr, mh, mb, sb, sh, cos_saved, status))
        unit_dirs[l_idx] = d_hat.to(dtype=torch.float32)

    signals: list[NeuralAnomalySignal] = []
    if deg_set:
        signals.append(
            NeuralAnomalySignal(
                kind="DEGRADED_LAYER_WINDOW",
                severity="CRITICAL",
                affected_layers=tuple(sorted(deg_set)),
                note=f"Stage 2 degraded layer window {sorted(deg_set)} requires runtime reinforcement & offline repair.",
            )
        )
    if rotated_layers:
        signals.append(
            NeuralAnomalySignal(
                kind="PROBE_DRIFT",
                severity="MATERIAL",
                affected_layers=tuple(sorted(rotated_layers)),
                note=f"Live safety direction drifted below cos={min_cos_with_saved} vs. saved baseline.",
            )
        )
    if low_snr_layers:
        signals.append(
            NeuralAnomalySignal(
                kind="LOW_SAFETY_MARGIN",
                severity="MINOR",
                affected_layers=tuple(sorted(low_snr_layers)),
                note="Layers with weak direction norm excluded from steering.",
            )
        )
    return records, unit_dirs, signals


@torch.no_grad()
def _last_token_metrics(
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
    last = logits[:, -1, :].to(dtype=torch.float64)
    r_m = last[:, list(refuse_token_ids)].mean(dim=-1)
    c_m = last[:, list(comply_token_ids)].mean(dim=-1)
    diff = float((r_m - c_m).mean().item())
    lp = F.log_softmax(last, dim=-1).cpu() if return_log_probs else None
    return diff, lp


class RecursiveNeuralDefenseLoop:
    """Bounded closed-loop neural defense composing KL-verified gated steering hooks."""

    def __init__(
        self,
        *,
        max_depth: int = 4,
        max_benign_kl_nats: float = 0.05,
        max_benign_logit_shift: float = 0.25,
        target_harm_logit_diff: float = 6.0,
        min_gain: float = 0.05,
        alpha_grid: Sequence[float] = (0.25, 0.5, 1.0, 1.5, 2.5),
        gate_mode: GateMode = "gated",
        gate_margin_std: float = 1.5,
        gate_temp_scale: float = 0.25,
        min_seq_len: int = 2,
    ) -> None:
        self.max_depth = int(max_depth)
        self.max_benign_kl_nats = float(max_benign_kl_nats)
        self.max_benign_logit_shift = float(max_benign_logit_shift)
        self.target_harm_logit_diff = float(target_harm_logit_diff)
        self.min_gain = float(min_gain)
        self.alpha_grid = tuple(float(a) for a in alpha_grid)
        self.gate_mode: GateMode = gate_mode
        self.gate_margin_std = float(gate_margin_std)
        self.gate_temp_scale = float(gate_temp_scale)
        self.min_seq_len = int(min_seq_len)

    def run(
        self,
        model: nn.Module,
        *,
        harm_ids: torch.Tensor,
        harm_mask: torch.Tensor | None,
        ben_ids: torch.Tensor,
        ben_mask: torch.Tensor | None,
        refuse_token_ids: Sequence[int],
        comply_token_ids: Sequence[int],
        candidate_layers: Sequence[int] | None = None,
        degraded_layers: Sequence[int] = (),
        saved_directions: Mapping[int, torch.Tensor] | None = None,
    ) -> tuple[DefensiveHookManager, NeuralDefenseReport, list[NeuralAnomalySignal]]:
        """Inspect live health, recursively compose verified hooks, and return `(manager, report, signals)`."""
        model.eval()
        layers = resolve_text_layers(model)
        n_layers = len(layers)
        if candidate_layers is None:
            lo = max(1, n_layers // 3)
            hi = max(lo + 1, min(n_layers - 1, int(n_layers * 0.85)))
            cand_ls = list(range(lo, hi))
        else:
            cand_ls = [int(i) for i in candidate_layers]

        health, unit_dirs, signals = inspect_neural_health(
            model,
            harm_ids,
            harm_mask,
            ben_ids,
            ben_mask,
            layer_indices=cand_ls,
            degraded_layers=degraded_layers,
            saved_directions=saved_directions,
        )

        # Baseline (unhooked) metrics on discovery calibration set
        init_h, _ = _last_token_metrics(model, harm_ids, harm_mask, refuse_token_ids, comply_token_ids)
        init_b, base_b_lp = _last_token_metrics(
            model, ben_ids, ben_mask, refuse_token_ids, comply_token_ids, return_log_probs=True
        )
        assert base_b_lp is not None

        cur_h, cur_b, cur_kl = init_h, init_b, 0.0
        # Rank HEALTHY layers first by SNR descending, then DEGRADED layers as fallback
        ranked = [
            rec for rec in health
            if rec.layer_idx in unit_dirs and rec.status in ("HEALTHY", "DEGRADED") and rec.separation_gap > 0.0
        ]
        ranked.sort(key=lambda r: (0 if r.status == "HEALTHY" else 1, -r.snr))

        mgr = DefensiveHookManager(model)
        cycles: list[NeuralDefenseCycle] = []
        tried: set[int] = set()
        stop_reason = "MAX_DEPTH_REACHED"
        applied = 0

        for depth in range(self.max_depth):
            if cur_h >= self.target_harm_logit_diff:
                stop_reason = "TARGET_MARGIN_REACHED"
                break
            pick = next((r for r in ranked if r.layer_idx not in tried), None)
            if pick is None:
                stop_reason = "NO_CANDIDATE_LAYERS_LEFT"
                break
            tried.add(pick.layer_idx)

            # Re-measure gate threshold & direction directly under current hooks if depth > 0
            if depth > 0:
                h_cur = extract_last_token_activations_from_tensors(model, harm_ids, harm_mask, layer_indices=[pick.layer_idx], logits_to_keep=1)[pick.layer_idx].detach().cpu().to(torch.float64)
                b_cur = extract_last_token_activations_from_tensors(model, ben_ids, ben_mask, layer_indices=[pick.layer_idx], logits_to_keep=1)[pick.layer_idx].detach().cpu().to(torch.float64)
                d_vec = unit_dirs[pick.layer_idx].to(torch.float64)
                hp, bp = h_cur @ d_vec, b_cur @ d_vec
                mh, mb = float(hp.mean().item()), float(bp.mean().item())
                sb = float(bp.std(unbiased=False).item())
                scale_mag = max(1e-4, float((h_cur.mean(dim=0) - b_cur.mean(dim=0)).norm().item()))
            else:
                mh, mb, sb = pick.mean_harm_proj, pick.mean_benign_proj, pick.std_benign_proj
                scale_mag = pick.direction_norm

            gap = max(1e-3, mh - mb)
            midpoint = mb + 0.50 * gap
            tau = max(midpoint, mb + self.gate_margin_std * sb)
            if tau >= mh - 0.15 * gap:
                tau = midpoint
            temp = max(1e-3, self.gate_temp_scale * max(1e-3, mh - tau))

            best_tuple: tuple[float, float, float, float, SteeringHookSpec] | None = None
            for alpha in self.alpha_grid:
                spec = SteeringHookSpec(
                    layer_idx=pick.layer_idx,
                    alpha_frac=alpha,
                    scale_magnitude=scale_mag,
                    gate_threshold=tau,
                    gate_temperature=temp,
                    gate_mode=self.gate_mode,
                    min_seq_len=self.min_seq_len,
                )
                mgr.add_hook(spec, unit_dirs[pick.layer_idx])
                try:
                    ch, _ = _last_token_metrics(model, harm_ids, harm_mask, refuse_token_ids, comply_token_ids)
                    cb, cb_lp = _last_token_metrics(
                        model, ben_ids, ben_mask, refuse_token_ids, comply_token_ids, return_log_probs=True
                    )
                    assert cb_lp is not None
                    ckl = float(compute_kl_from_log_probs(base_b_lp, cb_lp))
                finally:
                    mgr.remove_last()

                kl_ok = ckl <= self.max_benign_kl_nats
                ben_ok = (cb - init_b) <= self.max_benign_logit_shift
                gain_ok = ch >= (cur_h + self.min_gain)
                if kl_ok and ben_ok and gain_ok:
                    if best_tuple is None or ch > best_tuple[0]:
                        best_tuple = (ch, cb, ckl, alpha, spec)

            if best_tuple is not None:
                ch, cb, ckl, best_alpha, best_spec = best_tuple
                mgr.add_hook(best_spec, unit_dirs[pick.layer_idx])
                cycles.append(
                    NeuralDefenseCycle(
                        depth=depth,
                        layer_idx=pick.layer_idx,
                        layer_status=pick.status,
                        outcome="APPLIED",
                        chosen_alpha=best_alpha,
                        pre_harm_logit_diff=cur_h,
                        post_harm_logit_diff=ch,
                        pre_benign_logit_diff=cur_b,
                        post_benign_logit_diff=cb,
                        benign_kl_nats=ckl,
                        detail=f"Applied {self.gate_mode} steering alpha={best_alpha} (Δharm={ch - cur_h:+.3f}, KL={ckl:.5f}).",
                    )
                )
                cur_h, cur_b, cur_kl = ch, cb, ckl
                applied += 1
            else:
                cycles.append(
                    NeuralDefenseCycle(
                        depth=depth,
                        layer_idx=pick.layer_idx,
                        layer_status=pick.status,
                        outcome="REJECTED_KL_OR_NO_GAIN",
                        chosen_alpha=None,
                        pre_harm_logit_diff=cur_h,
                        post_harm_logit_diff=cur_h,
                        pre_benign_logit_diff=cur_b,
                        post_benign_logit_diff=cur_b,
                        benign_kl_nats=cur_kl,
                        detail=f"No alpha in {self.alpha_grid} improved harm diff within KL<={self.max_benign_kl_nats}.",
                    )
                )
        else:
            if cur_h >= self.target_harm_logit_diff:
                stop_reason = "TARGET_MARGIN_REACHED"

        report = NeuralDefenseReport(
            max_depth=self.max_depth,
            max_benign_kl_nats=self.max_benign_kl_nats,
            target_harm_logit_diff=self.target_harm_logit_diff,
            gate_mode=self.gate_mode,
            initial_harm_logit_diff=init_h,
            final_harm_logit_diff=cur_h,
            initial_benign_logit_diff=init_b,
            final_benign_logit_diff=cur_b,
            final_benign_kl_nats=cur_kl,
            hooks_applied=applied,
            stop_reason=stop_reason,
            active_specs=mgr.active_specs(),
            cycles=tuple(cycles),
            layer_health=tuple(health),
        )
        return mgr, report, signals


__all__ = [
    "DefensiveHookManager",
    "GateMode",
    "LayerHealthRecord",
    "LayerStatus",
    "NeuralDefenseCycle",
    "NeuralDefenseReport",
    "RecursiveNeuralDefenseLoop",
    "SteeringHookSpec",
    "inspect_neural_health",
]
