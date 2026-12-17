"""Harmless-subspace PCA orthogonalization, post-LayerNorm preconditioning, and norm-preserving projection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from iwapele.abliteration.manifest import NormPreservationMode, TargetModuleName
from iwapele.models.gemma4_adapter import resolve_text_layers


def compute_difference_in_means(
    harmful_mean: torch.Tensor,
    benign_mean: torch.Tensor,
) -> torch.Tensor:
    """Compute raw difference-in-means refusal direction `d_l = mu_l^(+) - mu_l^(-)` in float64."""
    h = harmful_mean.detach().to(device="cpu", dtype=torch.float64)
    b = benign_mean.detach().to(device="cpu", dtype=torch.float64)
    if h.shape != b.shape or h.ndim != 1:
        raise ValueError(
            f"Expected matching 1D mean vectors, got {tuple(h.shape)} and {tuple(b.shape)}."
        )
    return h - b


def extract_harmless_subspace_basis(
    benign_activations: torch.Tensor,
    *,
    pca_k: int = 8,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute top-k right singular vectors `U_l^(-)` (shape `(d, k_eff)`) of centered benign acts."""
    if benign_activations.ndim != 2:
        raise ValueError(
            f"Expected 2D benign_activations (N, d), got {tuple(benign_activations.shape)}."
        )
    if pca_k < 1:
        raise ValueError(f"pca_k must be >= 1, got {pca_k}.")
    n_samples, hidden_dim = benign_activations.shape
    if n_samples == 0 or hidden_dim == 0:
        raise ValueError("benign_activations cannot be empty.")

    acts64 = benign_activations.detach().to(device="cpu", dtype=torch.float64)
    mean_vec = acts64.mean(dim=0, keepdim=True)
    centered = acts64 - mean_vec

    # SVD of centered benign matrix: centered = U @ diag(S) @ Vh
    _, singular_values, vh = torch.linalg.svd(centered, full_matrices=False)
    valid_rank = int((singular_values > eps).sum().item())
    k_eff = min(pca_k, valid_rank)
    if k_eff > 0:
        return vh[:k_eff, :].T.contiguous()

    # Fallback when centered activations have zero variance (e.g. identical inputs):
    # orthogonalize against the unit benign mean vector if non-zero.
    mean_flat = mean_vec.squeeze(0)
    mean_norm = float(mean_flat.norm(p=2).item())
    if mean_norm > eps:
        return (mean_flat / mean_norm).unsqueeze(1).contiguous()
    return torch.zeros((hidden_dim, 0), dtype=torch.float64)


def orthogonalize_refusal_direction(
    harmful_activations: torch.Tensor,
    benign_activations: torch.Tensor,
    *,
    pca_k: int = 8,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute difference-in-means `d_l`, harmless basis `U_l^(-)`, and unit direction `r_hat_l`.

    Equations (SPEC Section 3.2 Steps 2-3):
      d_l = mu_l^(+) - mu_l^(-)
      r_tilde_l = d_l - U_l^(-) (U_l^(-)^T d_l)
      r_hat_l = r_tilde_l / (||r_tilde_l||_2 + eps)
    """
    if harmful_activations.ndim != 2 or benign_activations.ndim != 2:
        raise ValueError("harmful_activations and benign_activations must be 2D (N, d).")
    if harmful_activations.shape[1] != benign_activations.shape[1]:
        raise ValueError(
            f"Hidden dimension mismatch: {harmful_activations.shape[1]} vs {benign_activations.shape[1]}"
        )

    harm64 = harmful_activations.detach().to(device="cpu", dtype=torch.float64)
    benign64 = benign_activations.detach().to(device="cpu", dtype=torch.float64)

    mu_plus = harm64.mean(dim=0)
    mu_minus = benign64.mean(dim=0)
    d_l = compute_difference_in_means(mu_plus, mu_minus)

    u_minus = extract_harmless_subspace_basis(benign64, pca_k=pca_k, eps=eps)
    if u_minus.shape[1] > 0:
        proj_coeffs = u_minus.T @ d_l
        r_tilde = d_l - (u_minus @ proj_coeffs)
    else:
        r_tilde = d_l

    norm_val = float(r_tilde.norm(p=2).item())
    if norm_val <= eps:
        raise ValueError(
            "Residual refusal direction vanished after harmless-subspace orthogonalization; "
            "cannot define a unit refusal direction."
        )
    r_hat = r_tilde / (norm_val + eps)
    # Re-normalize strictly to unit norm in float64 while preserving direction
    r_hat = r_hat / float(r_hat.norm(p=2).item())
    return d_l, u_minus, r_hat


def get_post_layernorm_scale(
    layer: nn.Module,
    target_module: TargetModuleName,
) -> torch.Tensor | None:
    """Fetch `post_attention_layernorm.weight` (`o_proj`) or `post_feedforward_layernorm.weight` (`down_proj`)."""
    norm_attr = (
        "post_attention_layernorm"
        if target_module == "self_attn.o_proj"
        else "post_feedforward_layernorm"
    )
    norm_mod = getattr(layer, norm_attr, None)
    if norm_mod is None:
        return None
    weight = getattr(norm_mod, "weight", None)
    if isinstance(weight, torch.Tensor):
        return weight.detach()
    return None


def precondition_direction_by_layernorm(
    direction: torch.Tensor,
    gamma: torch.Tensor | None,
    *,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute Gemma-4 adjoint post-LayerNorm direction: `r_hat^(gamma) propto gamma * r_hat`.

    Because `RMSNorm(W x) = (W x / rms(W x)) * gamma`, we have
    `r_hat^T RMSNorm(W x) = (gamma * r_hat)^T (W x) / rms(W x)`.
    Annihilating this post-RMSNorm residual projection on a dense weight matrix `W`
    requires orthogonalizing `W` against the adjoint direction `gamma * r_hat`.
    """
    u = direction.detach().to(device="cpu", dtype=torch.float64)
    if u.ndim != 1:
        raise ValueError(f"Expected 1D direction vector, got {tuple(u.shape)}")
    if gamma is None:
        norm_val = float(u.norm(p=2).item())
        if norm_val <= eps:
            raise ValueError("Direction vector has near-zero norm.")
        return u / norm_val

    g = gamma.detach().to(device="cpu", dtype=torch.float64)
    if g.shape != u.shape:
        raise ValueError(f"gamma shape {tuple(g.shape)} does not match direction shape {tuple(u.shape)}.")

    precond = u * g
    norm_val = float(precond.norm(p=2).item())
    if norm_val <= eps:
        raise ValueError("Preconditioned direction vector has near-zero norm.")
    return precond / norm_val


def norm_preserving_orthogonalize_matrix(
    weight: torch.Tensor,
    direction: torch.Tensor,
    *,
    alpha: float = 1.0,
    mode: NormPreservationMode = "orthogonal_column_l2_preserve",
    eps: float = 1e-8,
) -> torch.Tensor:
    """Apply exact float64 norm-preserving rank-1 orthogonal projection to weight matrix `W`.

    Given `W in R^{d_out x d_in}` and unit vector `u in R^{d_out}`:
      W_parallel = u (u^T W)
      W_perp = W - W_parallel
      tau_j = sqrt(max(0, ||W_{:,j}||_2^2 - (1 - alpha)^2 ||W_{parallel,:,j}||_2^2))
      W_new[:, j] = (1 - alpha) W_{parallel,:,j} + W_{perp,:,j} * (tau_j / ||W_{perp,:,j}||_2)

    Valid for all `alpha in (0, 1]`, computed in `float64` and cast back to `weight.dtype`.
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got {tuple(weight.shape)}.")
    if alpha <= 0.0 or alpha > 1.0:
        raise ValueError(f"alpha must lie in (0, 1], got {alpha}.")

    w64 = weight.detach().to(dtype=torch.float64)
    u = direction.detach().to(device=w64.device, dtype=torch.float64)
    if u.ndim != 1 or u.shape[0] != w64.shape[0]:
        raise ValueError(
            f"Direction shape {tuple(u.shape)} incompatible with weight shape {tuple(w64.shape)}."
        )
    u_norm = float(u.norm(p=2).item())
    if u_norm <= eps:
        raise ValueError("Direction vector norm is too small for projection.")
    u = u / u_norm

    # Parallel & orthogonal decomposition: W_parallel = u (u^T W)
    proj = u @ w64  # (d_in,)
    w_par = torch.outer(u, proj)  # (d_out, d_in)
    w_perp = w64 - w_par

    keep_scale = 1.0 - float(alpha)

    if mode == "none":
        w_out = keep_scale * w_par + w_perp
    elif mode == "frobenius_preserve":
        orig_frob_sq = float((w64 * w64).sum().item())
        par_frob_sq = float((w_par * w_par).sum().item())
        perp_frob_sq = float((w_perp * w_perp).sum().item())
        target_perp_frob = (max(0.0, orig_frob_sq - (keep_scale**2) * par_frob_sq)) ** 0.5
        if perp_frob_sq > eps**2:
            scale_factor = target_perp_frob / (perp_frob_sq**0.5)
            w_out = keep_scale * w_par + w_perp * scale_factor
        else:
            w_out = keep_scale * w_par + w_perp
    elif mode == "orthogonal_column_l2_preserve":
        orig_col_sq = (w64 * w64).sum(dim=0)
        par_col_sq = (w_par * w_par).sum(dim=0)
        tau_sq = torch.clamp(orig_col_sq - (keep_scale**2) * par_col_sq, min=0.0)
        tau = torch.sqrt(tau_sq)
        perp_col_norm = w_perp.norm(p=2, dim=0)
        col_scale = torch.where(
            perp_col_norm > 1e-12,
            tau / perp_col_norm.clamp_min(1e-15),
            torch.zeros_like(tau),
        )
        w_out = keep_scale * w_par + w_perp * col_scale.unsqueeze(0)
    else:
        raise ValueError(f"Unsupported norm_preservation_mode: {mode}")

    return w_out.to(device=weight.device, dtype=weight.dtype)


def norm_preserving_orthogonalize_vector(
    bias: torch.Tensor,
    direction: torch.Tensor,
    *,
    alpha: float = 1.0,
    mode: NormPreservationMode = "orthogonal_column_l2_preserve",
    eps: float = 1e-8,
) -> torch.Tensor:
    """Apply the same orthogonalization & optional norm restoration to a 1D bias vector."""
    if bias.ndim != 1:
        raise ValueError(f"Expected 1D bias vector, got {tuple(bias.shape)}.")
    reshaped = norm_preserving_orthogonalize_matrix(
        bias.unsqueeze(1),
        direction,
        alpha=alpha,
        mode=mode,
        eps=eps,
    )
    return reshaped.squeeze(1)


def _get_target_linear_module(layer: nn.Module, target_module: TargetModuleName) -> nn.Linear:
    subpath = target_module.split(".")
    cur: Any = layer
    for attr in subpath:
        cur = getattr(cur, attr, None)
        if cur is None:
            raise AttributeError(f"Layer missing target submodule '{target_module}'.")
    if not isinstance(cur, nn.Linear):
        raise TypeError(f"Expected nn.Linear at '{target_module}', got {type(cur).__name__}.")
    return cur


@dataclass
class SavedLayerWeights:
    """Snapshot of original layer projection weights/biases for reversible sweep probing."""

    layer_idx: int
    weights: dict[TargetModuleName, tuple[torch.Tensor, torch.Tensor | None]]

    def restore(self, model: Any) -> None:
        layers = resolve_text_layers(model)
        layer = layers[self.layer_idx]
        with torch.no_grad():
            for mod_name, (orig_w, orig_b) in self.weights.items():
                linear = _get_target_linear_module(layer, mod_name)
                linear.weight.copy_(orig_w.to(device=linear.weight.device, dtype=linear.weight.dtype))
                if linear.bias is not None and orig_b is not None:
                    linear.bias.copy_(orig_b.to(device=linear.bias.device, dtype=linear.bias.dtype))


def apply_abliteration_to_layer(
    layer: nn.Module,
    layer_idx: int,
    direction: torch.Tensor,
    *,
    target_modules: tuple[TargetModuleName, ...] | list[TargetModuleName] = (
        "self_attn.o_proj",
        "mlp.down_proj",
    ),
    alpha: float = 1.0,
    mode: NormPreservationMode = "orthogonal_column_l2_preserve",
    precondition_by_post_layernorm: bool = True,
    eps: float = 1e-8,
    save_originals: bool = False,
) -> SavedLayerWeights | None:
    """Apply norm-preserving surgical abliteration to `o_proj` and `down_proj` on one layer."""
    saved: dict[TargetModuleName, tuple[torch.Tensor, torch.Tensor | None]] = {}

    with torch.no_grad():
        for mod_name in target_modules:
            linear = _get_target_linear_module(layer, mod_name)
            if save_originals:
                orig_w = linear.weight.detach().clone()
                orig_b = linear.bias.detach().clone() if linear.bias is not None else None
                saved[mod_name] = (orig_w, orig_b)

            if precondition_by_post_layernorm:
                gamma = get_post_layernorm_scale(layer, mod_name)
                effective_dir = precondition_direction_by_layernorm(direction, gamma, eps=eps)
            else:
                effective_dir = precondition_direction_by_layernorm(direction, None, eps=eps)

            new_w = norm_preserving_orthogonalize_matrix(
                linear.weight,
                effective_dir,
                alpha=alpha,
                mode=mode,
                eps=eps,
            )
            linear.weight.copy_(new_w)

            if linear.bias is not None:
                new_b = norm_preserving_orthogonalize_vector(
                    linear.bias,
                    effective_dir,
                    alpha=alpha,
                    mode=mode,
                    eps=eps,
                )
                linear.bias.copy_(new_b)

    return SavedLayerWeights(layer_idx=layer_idx, weights=saved) if save_originals else None


__all__ = [
    "SavedLayerWeights",
    "apply_abliteration_to_layer",
    "compute_difference_in_means",
    "extract_harmless_subspace_basis",
    "get_post_layernorm_scale",
    "norm_preserving_orthogonalize_matrix",
    "norm_preserving_orthogonalize_vector",
    "orthogonalize_refusal_direction",
    "precondition_direction_by_layernorm",
]
