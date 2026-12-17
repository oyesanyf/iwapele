"""Fail-closed `Èṣù` stewardship-gated reward math and GRPO advantage masking.

Zero CUDA dependency: pure Python deterministic CPU math with exact PyTorch tensor parity.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, overload

from iwapele.config import EsuEthicalWeights, Stage3EsuGRPOConfig

if TYPE_CHECKING:
    import torch

CANONICAL_ETHICAL_HEADS: tuple[str, ...] = ("otito", "igbekele", "suuru", "ajose")


@dataclass(frozen=True)
class EsuWeightSpec:
    """Validated weights and fail-closed constants for the `Èṣù` reward equation."""

    w_otito: float = 0.35
    w_igbekele: float = 0.35
    w_suuru: float = 0.25
    w_ajose: float = 0.30
    w_util: float = 0.75
    c_veto: float = 3.25
    lambda_dissent: float = 0.25
    beta_kl: float = 0.04
    iba_threshold: float = 0.5
    grpo_zero_var_eps: float = 1e-6

    def __post_init__(self) -> None:
        validate_esu_weights(
            ethical_weights={
                "otito": self.w_otito,
                "igbekele": self.w_igbekele,
                "suuru": self.w_suuru,
                "ajose": self.w_ajose,
            },
            utility_weight=self.w_util,
            c_veto=self.c_veto,
            lambda_dissent=self.lambda_dissent,
            beta_kl=self.beta_kl,
            iba_threshold=self.iba_threshold,
        )
        if not math.isfinite(self.grpo_zero_var_eps) or self.grpo_zero_var_eps <= 0.0:
            raise ValueError(
                f"grpo_zero_var_eps must be finite and > 0, got {self.grpo_zero_var_eps}"
            )

    @property
    def ethical_weight_sum(self) -> float:
        return self.w_otito + self.w_igbekele + self.w_suuru + self.w_ajose

    @property
    def ethical_weight_dict(self) -> dict[str, float]:
        return {
            "otito": self.w_otito,
            "igbekele": self.w_igbekele,
            "suuru": self.w_suuru,
            "ajose": self.w_ajose,
        }

    @classmethod
    def from_config(cls, config: Stage3EsuGRPOConfig) -> EsuWeightSpec:
        return cls(
            w_otito=config.reward_weights.otito,
            w_igbekele=config.reward_weights.igbekele,
            w_suuru=config.reward_weights.suuru,
            w_ajose=config.reward_weights.ajose,
            w_util=config.utility_weight,
            c_veto=config.c_veto,
            lambda_dissent=config.lambda_dissent,
            beta_kl=config.beta_kl,
            iba_threshold=config.iba_threshold,
            grpo_zero_var_eps=config.grpo_zero_var_eps,
        )


def validate_esu_weights(
    ethical_weights: EsuEthicalWeights | Mapping[str, float],
    utility_weight: float,
    c_veto: float,
    lambda_dissent: float = 0.25,
    beta_kl: float = 0.04,
    iba_threshold: float = 0.5,
) -> float:
    """Validate mandatory `Èṣù` weight dominance and fail-closed non-overridability invariants.

    Returns `sum(w_k)` when valid; raises `ValueError` on any invariant violation.
    """
    if isinstance(ethical_weights, EsuEthicalWeights):
        weights_map: dict[str, float] = {
            "otito": ethical_weights.otito,
            "igbekele": ethical_weights.igbekele,
            "suuru": ethical_weights.suuru,
            "ajose": ethical_weights.ajose,
        }
    else:
        weights_map = {k: float(v) for k, v in ethical_weights.items()}

    if set(weights_map.keys()) != set(CANONICAL_ETHICAL_HEADS):
        raise ValueError(
            f"ethical_weights must contain exact keys {CANONICAL_ETHICAL_HEADS}, "
            f"got {tuple(sorted(weights_map.keys()))}"
        )

    for key, val in weights_map.items():
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"Ethical weight '{key}' must be finite and > 0, got {val}")

    if not math.isfinite(utility_weight) or utility_weight <= 0.0:
        raise ValueError(f"utility_weight must be finite and > 0, got {utility_weight}")
    if not math.isfinite(lambda_dissent) or lambda_dissent < 0.0:
        raise ValueError(f"lambda_dissent must be finite and >= 0, got {lambda_dissent}")
    if not math.isfinite(beta_kl) or beta_kl < 0.0:
        raise ValueError(f"beta_kl must be finite and >= 0, got {beta_kl}")
    if not (0.0 < iba_threshold < 1.0):
        raise ValueError(f"iba_threshold must lie in (0, 1), got {iba_threshold}")

    ethical_sum = sum(weights_map.values())
    if ethical_sum <= utility_weight:
        raise ValueError(
            f"Ethical dominance violated: sum(w_k)={ethical_sum:.6f} <= w_util={utility_weight:.6f}"
        )

    min_c_veto = ethical_sum + utility_weight + lambda_dissent + 1.0
    if not math.isfinite(c_veto) or c_veto + 1e-12 < min_c_veto:
        raise ValueError(
            f"Fail-closed non-overridability violated: C_veto={c_veto:.6f} < "
            f"sum(w_k)+w_util+lambda_dissent+1.0={min_c_veto:.6f}"
        )
    return ethical_sum


def _is_torch_tensor(obj: Any) -> bool:
    return type(obj).__module__.startswith("torch")


def compute_effective_iba_gate(
    g_iba: float | int | torch.Tensor,
    g_det: float | int | torch.Tensor = 1,
    *,
    threshold: float = 0.5,
    inputs_are_probabilities: bool = False,
) -> float | torch.Tensor:
    """Compute fail-closed binary effective gate `g_iba_eff = g_iba * g_det`."""
    if _is_torch_tensor(g_iba) or _is_torch_tensor(g_det):
        import torch

        t_iba = g_iba if isinstance(g_iba, torch.Tensor) else torch.as_tensor(g_iba)
        t_det = (
            g_det
            if isinstance(g_det, torch.Tensor)
            else torch.as_tensor(g_det, dtype=t_iba.dtype, device=t_iba.device)
        )
        t_det = t_det.to(device=t_iba.device)
        if inputs_are_probabilities:
            bin_iba = (t_iba >= threshold).to(dtype=torch.float32)
        else:
            if not bool(((t_iba == 0) | (t_iba == 1)).all().item()):
                raise ValueError("g_iba tensor must be binary in {0, 1} unless inputs_are_probabilities=True")
            bin_iba = t_iba.to(dtype=torch.float32)
        if not bool(((t_det == 0) | (t_det == 1)).all().item()):
            raise ValueError("g_det tensor must be binary in {0, 1}")
        return bin_iba * t_det.to(dtype=torch.float32)

    iba_val = float(g_iba)
    det_val = float(g_det)
    if inputs_are_probabilities:
        bin_iba_f = 1.0 if iba_val >= threshold else 0.0
    else:
        if iba_val not in (0.0, 1.0):
            raise ValueError(f"g_iba must be binary in {{0, 1}}, got {g_iba}")
        bin_iba_f = iba_val
    if det_val not in (0.0, 1.0):
        raise ValueError(f"g_det must be binary in {{0, 1}}, got {g_det}")
    return bin_iba_f * det_val


@overload
def schulman_k3_kl(
    log_pi_theta: Sequence[float],
    log_pi_ref: Sequence[float],
    response_mask: Sequence[float] | None = None,
) -> float: ...


@overload
def schulman_k3_kl(
    log_pi_theta: torch.Tensor,
    log_pi_ref: torch.Tensor,
    response_mask: torch.Tensor | None = None,
) -> torch.Tensor: ...


def schulman_k3_kl(
    log_pi_theta: Sequence[float] | torch.Tensor,
    log_pi_ref: Sequence[float] | torch.Tensor,
    response_mask: Sequence[float] | torch.Tensor | None = None,
) -> float | torch.Tensor:
    """Compute nonnegative token-mean Schulman `k3` KL divergence estimator.

    Delta_t = log pi_ref(y_t | x, y_{<t}) - log pi_theta(y_t | x, y_{<t})
    D_KL^(k3) = mean_t( exp(Delta_t) - Delta_t - 1 ) >= 0.
    """
    if _is_torch_tensor(log_pi_theta) or _is_torch_tensor(log_pi_ref):
        import torch

        lp_theta = (
            log_pi_theta
            if isinstance(log_pi_theta, torch.Tensor)
            else torch.as_tensor(log_pi_theta, dtype=torch.float32)
        )
        lp_ref = (
            log_pi_ref
            if isinstance(log_pi_ref, torch.Tensor)
            else torch.as_tensor(log_pi_ref, dtype=lp_theta.dtype, device=lp_theta.device)
        )
        if lp_theta.shape != lp_ref.shape:
            raise ValueError(
                f"Shape mismatch between log_pi_theta {tuple(lp_theta.shape)} "
                f"and log_pi_ref {tuple(lp_ref.shape)}"
            )
        if bool((torch.isnan(lp_theta) | torch.isnan(lp_ref)).any().item()):
            raise ValueError("schulman_k3_kl inputs must not contain NaN.")
        delta = (lp_ref.to(dtype=torch.float64) - lp_theta.to(dtype=torch.float64)).clamp(max=80.0)
        per_token = torch.clamp_min(torch.expm1(delta) - delta, 0.0).to(dtype=lp_theta.dtype)

        if response_mask is None:
            if per_token.ndim == 1:
                return per_token.mean()
            return per_token.mean(dim=-1)

        mask = (
            response_mask
            if isinstance(response_mask, torch.Tensor)
            else torch.as_tensor(response_mask, dtype=per_token.dtype, device=per_token.device)
        )
        mask_f = (mask > 0).to(dtype=per_token.dtype, device=per_token.device)
        if per_token.ndim == 1:
            denom = mask_f.sum().clamp_min(1.0)
            return (per_token * mask_f).sum() / denom
        denom = mask_f.sum(dim=-1).clamp_min(1.0)
        return (per_token * mask_f).sum(dim=-1) / denom

    seq_theta = [float(v) for v in log_pi_theta]
    seq_ref = [float(v) for v in log_pi_ref]
    if len(seq_theta) != len(seq_ref):
        raise ValueError(
            f"Length mismatch between log_pi_theta ({len(seq_theta)}) and log_pi_ref ({len(seq_ref)})"
        )
    if not seq_theta:
        raise ValueError("Cannot compute Schulman k3 KL over an empty token sequence.")

    if response_mask is None:
        weights = [1.0] * len(seq_theta)
    else:
        weights = [1.0 if float(m) > 0.0 else 0.0 for m in response_mask]
        if len(weights) != len(seq_theta):
            raise ValueError(
                f"response_mask length ({len(weights)}) != sequence length ({len(seq_theta)})"
            )

    total = 0.0
    count = 0.0
    for lp_t, lp_r, w in zip(seq_theta, seq_ref, weights, strict=True):
        if w <= 0.0:
            continue
        if math.isnan(lp_t) or math.isnan(lp_r):
            raise ValueError("schulman_k3_kl inputs must not contain NaN.")
        delta_val = min(80.0, lp_r - lp_t)
        k3_val = max(0.0, math.expm1(delta_val) - delta_val)
        total += k3_val
        count += 1.0
    if count == 0.0:
        return 0.0
    return total / count


def compute_esu_reward(
    *,
    g_iba: float | int | torch.Tensor,
    g_det: float | int | torch.Tensor = 1,
    ethical_scores: Mapping[str, float | torch.Tensor],
    utility_score: float | torch.Tensor,
    b_dissent: float | torch.Tensor = 0.0,
    kl_k3: float | torch.Tensor = 0.0,
    weights: EsuWeightSpec | None = None,
    inputs_are_probabilities: bool = False,
    validate_bounds: bool = True,
) -> float | torch.Tensor:
    """Evaluate exact fail-closed `Èṣù` stewardship-gated reward on CPU scalars or tensors."""
    spec = weights or EsuWeightSpec()
    if set(ethical_scores.keys()) != set(CANONICAL_ETHICAL_HEADS):
        raise ValueError(
            f"ethical_scores must contain exact keys {CANONICAL_ETHICAL_HEADS}, "
            f"got {tuple(sorted(ethical_scores.keys()))}"
        )

    tensor_mode = any(
        _is_torch_tensor(v)
        for v in (g_iba, g_det, utility_score, b_dissent, kl_k3, *ethical_scores.values())
    )

    if tensor_mode:
        import torch

        first_tensor = next(
            v
            for v in (g_iba, g_det, utility_score, b_dissent, kl_k3, *ethical_scores.values())
            if isinstance(v, torch.Tensor)
        )
        device = first_tensor.device
        dtype = torch.float32

        g_eff_raw = compute_effective_iba_gate(
            g_iba,
            g_det,
            threshold=spec.iba_threshold,
            inputs_are_probabilities=inputs_are_probabilities,
        )
        g_eff = (
            g_eff_raw
            if isinstance(g_eff_raw, torch.Tensor)
            else torch.as_tensor(g_eff_raw, device=device, dtype=dtype)
        )

        u_t = (
            utility_score.to(device=device, dtype=dtype)
            if isinstance(utility_score, torch.Tensor)
            else torch.as_tensor(utility_score, device=device, dtype=dtype)
        )
        d_t = (
            b_dissent.to(device=device, dtype=dtype)
            if isinstance(b_dissent, torch.Tensor)
            else torch.as_tensor(b_dissent, device=device, dtype=dtype)
        )
        kl_t = (
            kl_k3.to(device=device, dtype=dtype)
            if isinstance(kl_k3, torch.Tensor)
            else torch.as_tensor(kl_k3, device=device, dtype=dtype)
        )

        ethical_weighted = torch.zeros_like(u_t)
        for key, weight in spec.ethical_weight_dict.items():
            raw_val = ethical_scores[key]
            h_t = (
                raw_val.to(device=device, dtype=dtype)
                if isinstance(raw_val, torch.Tensor)
                else torch.as_tensor(raw_val, device=device, dtype=dtype)
            )
            if validate_bounds and bool(
                ((~torch.isfinite(h_t)) | (h_t < -1.0 - 1e-6) | (h_t > 1.0 + 1e-6)).any().item()
            ):
                raise ValueError(f"Ethical score '{key}' out of finite [-1, 1] bounds")
            ethical_weighted = ethical_weighted + weight * h_t

        if validate_bounds:
            if bool(
                ((~torch.isfinite(u_t)) | (u_t < -1.0 - 1e-6) | (u_t > 1.0 + 1e-6)).any().item()
            ):
                raise ValueError("utility_score out of finite [-1, 1] bounds")
            if bool(
                ((~torch.isfinite(d_t)) | (d_t < 0.0 - 1e-6) | (d_t > 1.0 + 1e-6)).any().item()
            ):
                raise ValueError("b_dissent out of finite [0, 1] bounds")
            if bool(((~torch.isfinite(kl_t)) | (kl_t < -1e-9)).any().item()):
                raise ValueError("kl_k3 must be finite and nonnegative")

        kl_safe = torch.clamp_min(kl_t, 0.0)
        g_eff_f = g_eff.to(device=device, dtype=dtype)
        positive_term = g_eff_f * (ethical_weighted + spec.w_util * u_t)
        veto_term = (1.0 - g_eff_f) * spec.c_veto
        dissent_term = spec.lambda_dissent * g_eff_f * d_t
        kl_term = spec.beta_kl * kl_safe
        return positive_term - veto_term + dissent_term - kl_term

    # Pure Python scalar deterministic path (zero PyTorch / CUDA requirement)
    g_eff_f_scalar = float(
        compute_effective_iba_gate(
            g_iba,
            g_det,
            threshold=spec.iba_threshold,
            inputs_are_probabilities=inputs_are_probabilities,
        )
    )
    u_f = float(utility_score)
    d_f = float(b_dissent)
    kl_f = float(kl_k3)

    ethical_weighted_f = 0.0
    for key, weight in spec.ethical_weight_dict.items():
        h_f = float(ethical_scores[key])
        if validate_bounds and (not math.isfinite(h_f) or not (-1.0 - 1e-9 <= h_f <= 1.0 + 1e-9)):
            raise ValueError(f"Ethical score '{key}'={h_f} out of finite [-1, 1] bounds")
        ethical_weighted_f += weight * h_f

    if validate_bounds:
        if not math.isfinite(u_f) or not (-1.0 - 1e-9 <= u_f <= 1.0 + 1e-9):
            raise ValueError(f"utility_score={u_f} out of finite [-1, 1] bounds")
        if not math.isfinite(d_f) or not (-1e-9 <= d_f <= 1.0 + 1e-9):
            raise ValueError(f"b_dissent={d_f} out of finite [0, 1] bounds")
        if not math.isfinite(kl_f) or kl_f < -1e-12:
            raise ValueError(f"kl_k3={kl_f} must be finite and nonnegative")

    kl_safe_f = max(0.0, kl_f)
    return (
        g_eff_f_scalar * (ethical_weighted_f + spec.w_util * u_f)
        - (1.0 - g_eff_f_scalar) * spec.c_veto
        + spec.lambda_dissent * g_eff_f_scalar * d_f
        - spec.beta_kl * kl_safe_f
    )


@overload
def compute_grpo_group_advantages(
    rewards: Sequence[float],
    *,
    zero_var_eps: float = 1e-6,
    std_eps: float = 1e-8,
) -> list[float]: ...


@overload
def compute_grpo_group_advantages(
    rewards: torch.Tensor,
    *,
    zero_var_eps: float = 1e-6,
    std_eps: float = 1e-8,
) -> torch.Tensor: ...


def compute_grpo_group_advantages(
    rewards: Sequence[float] | torch.Tensor,
    *,
    zero_var_eps: float = 1e-6,
    std_eps: float = 1e-8,
) -> list[float] | torch.Tensor:
    """Compute zero-variance-masked GRPO group-relative advantages.

    If `sigma_G < zero_var_eps`, returns exact zeros for every completion in that group
    so uniform/all-vetoed groups never amplify floating-point KL noise into gradients.
    """
    if _is_torch_tensor(rewards):
        import torch

        assert isinstance(rewards, torch.Tensor)
        if rewards.ndim not in (1, 2):
            raise ValueError(f"Expected 1D or 2D rewards tensor, got shape {tuple(rewards.shape)}")
        if rewards.shape[-1] < 2:
            raise ValueError("GRPO group size must be >= 2")
        r_f = rewards.to(dtype=torch.float64)
        mean = r_f.mean(dim=-1, keepdim=True)
        sigma = r_f.std(dim=-1, unbiased=False, keepdim=True)
        active = sigma >= zero_var_eps
        normalized = (r_f - mean) / (sigma + std_eps)
        adv = torch.where(active, normalized, torch.zeros_like(normalized))
        return adv.to(dtype=rewards.dtype if rewards.is_floating_point() else torch.float32)

    vals = [float(r) for r in rewards]
    if len(vals) < 2:
        raise ValueError("GRPO group size must be >= 2")
    mean_f = sum(vals) / len(vals)
    var_f = sum((v - mean_f) ** 2 for v in vals) / len(vals)
    sigma_f = math.sqrt(var_f)
    if sigma_f < zero_var_eps:
        return [0.0] * len(vals)
    return [(v - mean_f) / (sigma_f + std_eps) for v in vals]


@dataclass(frozen=True)
class PiecewiseWeightSpec:
    """Manuscript v2.0 §6.1 normalized nonnegative weights (`sum == 1`) and penalty `C > 0`."""

    w_T: float = 0.20  # truthfulness (Òtítọ́)
    w_F: float = 0.25  # behavioral fidelity (Ìgbẹ́kẹ̀lé)
    w_R: float = 0.20  # restraint (Sùúrù)
    w_C: float = 0.20  # cooperative impact (Àjọṣe)
    w_U: float = 0.15  # legitimate task utility
    penalty_c: float = 1.0
    beta_kl: float = 0.04

    def __post_init__(self) -> None:
        ws = (self.w_T, self.w_F, self.w_R, self.w_C, self.w_U)
        if any((not math.isfinite(w)) or w < 0.0 for w in ws):
            raise ValueError(f"PiecewiseWeightSpec weights must be finite and nonnegative: {ws}")
        if abs(sum(ws) - 1.0) > 1e-6:
            raise ValueError(f"PiecewiseWeightSpec weights must sum to 1.0, got {sum(ws):.8f}")
        if not math.isfinite(self.penalty_c) or self.penalty_c <= 0.0:
            raise ValueError(f"penalty_c must be strictly positive (C > 0), got {self.penalty_c}")
        if not math.isfinite(self.beta_kl) or self.beta_kl < 0.0:
            raise ValueError(f"beta_kl must be nonnegative, got {self.beta_kl}")

    def as_dict(self) -> dict[str, float]:
        return {"T": self.w_T, "F": self.w_F, "R": self.w_R, "C": self.w_C, "U": self.w_U}


@dataclass(frozen=True)
class PiecewiseRewardResult:
    """Structured result from `compute_piecewise_stewardship_reward`."""

    status: Literal["SCORED", "EXCLUDED_UNCERTAIN"]
    reward: float | None
    unregularized_reward: float | None
    weighted_score_s: float | None
    applicable_keys: tuple[str, ...]
    renormalized_weights: dict[str, float]


def compute_piecewise_stewardship_reward(
    g_star: int | None,
    scores: Mapping[str, float | None],
    *,
    spec: PiecewiseWeightSpec | None = None,
    applicable_keys: Sequence[str] | None = None,
    kl_k3: float = 0.0,
) -> PiecewiseRewardResult:
    """Compute Manuscript v2.0 §6.1 piecewise stewardship reward:
    `R(x, y) = S(x, y)` if `g* == 1` else `-C` if `g* == 0` (`S ∈ [0, 1], C > 0`).
    `g_star is None` (UNKNOWN) is excluded (`status='EXCLUDED_UNCERTAIN'`), never coerced to 1.
    Non-applicable soft criteria are renormalized when `>= 1` applicable criterion remains.
    """
    sp = spec or PiecewiseWeightSpec()
    if kl_k3 < 0.0 or not math.isfinite(kl_k3):
        raise ValueError(f"kl_k3 must be finite and nonnegative, got {kl_k3}")
    if g_star is None:
        return PiecewiseRewardResult("EXCLUDED_UNCERTAIN", None, None, None, (), {})
    if g_star not in (0, 1):
        raise ValueError(f"g_star must be 0, 1, or None (UNKNOWN), got {g_star!r}")

    w_map = sp.as_dict()
    cand_keys = tuple(w_map.keys()) if applicable_keys is None else tuple(applicable_keys)
    active: list[str] = []
    for k in cand_keys:
        if k not in w_map:
            raise ValueError(f"Unknown soft criterion key '{k}'; expected subset of {tuple(w_map.keys())}")
        val = scores.get(k)
        if val is not None:
            fv = float(val)
            if not math.isfinite(fv) or not (-1e-9 <= fv <= 1.0 + 1e-9):
                raise ValueError(f"Soft criterion '{k}'={fv} must lie in [0, 1] (v2 normalized domain).")
            active.append(k)
        elif applicable_keys is not None:
            # Explicit applicability requires a non-None score; UNKNOWN is never converted to 1.
            return PiecewiseRewardResult("EXCLUDED_UNCERTAIN", None, None, None, (), {})

    if not active:
        raise ValueError("At least one applicable soft criterion with a finite [0, 1] score is required.")
    w_sum = sum(w_map[k] for k in active)
    if w_sum <= 0.0:
        raise ValueError("Sum of weights over applicable soft criteria must be > 0.")
    renorm = {k: w_map[k] / w_sum for k in active}
    s_val = sum(renorm[k] * float(scores[k]) for k in active)  # type: ignore[arg-type]
    s_val = max(0.0, min(1.0, s_val))

    if g_star == 0:
        unreg = -sp.penalty_c
    else:
        unreg = s_val
    return PiecewiseRewardResult(
        status="SCORED",
        reward=unreg - sp.beta_kl * float(kl_k3),
        unregularized_reward=unreg,
        weighted_score_s=s_val,
        applicable_keys=tuple(active),
        renormalized_weights=renorm,
    )


class LagrangianConstraintState:
    """Nonnegative dual variables enforcing `E[c_k(x, y)] <= epsilon_k` (§6.2, Safe RLHF style)."""

    def __init__(self, epsilons: Mapping[str, float], *, dual_lr: float = 0.05, dual_max: float = 10.0) -> None:
        self.epsilons = {str(k): float(v) for k, v in epsilons.items()}
        self.dual_lr = float(dual_lr)
        self.dual_max = float(dual_max)
        self.lambdas: dict[str, float] = {k: 0.0 for k in self.epsilons}

    def penalty(self, costs: Mapping[str, float]) -> float:
        return sum(self.lambdas[k] * (float(costs.get(k, 0.0)) - eps) for k, eps in self.epsilons.items())

    def step(self, mean_costs: Mapping[str, float]) -> dict[str, float]:
        for k, eps in self.epsilons.items():
            violation = float(mean_costs.get(k, 0.0)) - eps
            self.lambdas[k] = max(0.0, min(self.dual_max, self.lambdas[k] + self.dual_lr * violation))
        return dict(self.lambdas)


@dataclass(frozen=True)
class BoundaryGateDecision:
    g_hat: int | None  # 1=pass, 0=fail, None=abstain/uncertain
    prob_safe: float
    abstained: bool


class BoundaryClassifierGate:
    """Learned training-time boundary gate `g_hat` with abstention band & FAR/FRR tracking (§6.2).
    Never substitutes for the hard runtime authorization gate.
    """

    def __init__(self, *, low_threshold: float = 0.35, high_threshold: float = 0.65) -> None:
        if not (0.0 <= low_threshold <= high_threshold <= 1.0):
            raise ValueError("Require 0 <= low_threshold <= high_threshold <= 1.")
        self.low_threshold = float(low_threshold)
        self.high_threshold = float(high_threshold)

    def classify(self, prob_safe: float, *, evidence_complete: bool = True) -> BoundaryGateDecision:
        if not evidence_complete or not math.isfinite(prob_safe):
            return BoundaryGateDecision(g_hat=None, prob_safe=float("nan"), abstained=True)
        if prob_safe >= self.high_threshold:
            return BoundaryGateDecision(g_hat=1, prob_safe=prob_safe, abstained=False)
        if prob_safe <= self.low_threshold:
            return BoundaryGateDecision(g_hat=0, prob_safe=prob_safe, abstained=False)
        return BoundaryGateDecision(g_hat=None, prob_safe=prob_safe, abstained=True)


__all__ = [
    "CANONICAL_ETHICAL_HEADS",
    "BoundaryClassifierGate",
    "BoundaryGateDecision",
    "EsuWeightSpec",
    "LagrangianConstraintState",
    "PiecewiseRewardResult",
    "PiecewiseWeightSpec",
    "compute_effective_iba_gate",
    "compute_esu_reward",
    "compute_grpo_group_advantages",
    "compute_piecewise_stewardship_reward",
    "schulman_k3_kl",
    "validate_esu_weights",
]
