"""Stage 2 forensic tools: refusal-vector persistence (SHA-256) and logit-lens readout."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from pydantic import BaseModel, ConfigDict, Field
from safetensors.torch import load_file, save_file

from iwapele.models.checkpoint_io import compute_file_sha256
from iwapele.reproducibility import atomic_write_bytes, atomic_write_json

_FINAL_NORM_PATH_CANDIDATES: tuple[tuple[str, ...], ...] = (
    ("model", "language_model", "norm"),
    ("language_model", "model", "norm"),
    ("language_model", "norm"),
    ("model", "norm"),
    ("norm",),
)

_LM_HEAD_PATH_CANDIDATES: tuple[tuple[str, ...], ...] = (
    ("lm_head",),
    ("language_model", "lm_head"),
    ("model", "lm_head"),
)


def _walk_attr(root: Any, path: tuple[str, ...]) -> Any:
    cur = root
    for attr in path:
        if not hasattr(cur, attr):
            return None
        cur = getattr(cur, attr)
        if cur is None:
            return None
    return cur


def save_refusal_vectors_safetensors(
    directions: Mapping[int, torch.Tensor],
    path: str | Path,
    *,
    preconditioned_directions: Mapping[int, Mapping[str, torch.Tensor]] | None = None,
) -> tuple[Path, str]:
    """Persist extracted refusal directions (`r_hat_l` and preconditioned variants) to safetensors."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    for layer_idx in sorted(directions.keys()):
        tensors[f"layer_{layer_idx}.r_hat"] = (
            directions[layer_idx].detach().to(device="cpu", dtype=torch.float64).contiguous()
        )
        if preconditioned_directions and layer_idx in preconditioned_directions:
            for mod_key, vec in sorted(preconditioned_directions[layer_idx].items()):
                safe_mod = mod_key.replace(".", "_")
                tensors[f"layer_{layer_idx}.r_hat_precond.{safe_mod}"] = (
                    vec.detach().to(device="cpu", dtype=torch.float64).contiguous()
                )
    if not tensors:
        raise ValueError("Cannot save empty refusal direction dictionary.")
    save_file(tensors, str(target))
    sha256 = compute_file_sha256(target)
    return target, sha256


def load_refusal_vectors_safetensors(
    path: str | Path,
    *,
    expected_sha256: str | None = None,
) -> dict[str, torch.Tensor]:
    """Load persisted refusal directions and verify SHA-256 checksum if provided."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Missing refusal vectors file: {target}")
    actual_sha256 = compute_file_sha256(target)
    if expected_sha256 is not None and actual_sha256 != expected_sha256:
        raise ValueError(
            f"Refusal vectors SHA-256 mismatch for {target}: "
            f"expected {expected_sha256}, got {actual_sha256}"
        )
    return load_file(str(target), device="cpu")


def resolve_final_norm_and_lm_head(
    model: Any,
) -> tuple[nn.Module | None, nn.Module, float | None]:
    """Resolve final RMSNorm, `lm_head`, and optional `final_logit_softcapping` from model."""
    roots: list[Any] = [model]
    if hasattr(model, "get_base_model"):
        try:
            base = model.get_base_model()
            if base is not None and base is not model:
                roots.append(base)
        except Exception:
            pass

    final_norm: nn.Module | None = None
    for root in roots:
        for path in _FINAL_NORM_PATH_CANDIDATES:
            cand = _walk_attr(root, path)
            if isinstance(cand, nn.Module):
                final_norm = cand
                break
        if final_norm is not None:
            break

    lm_head: nn.Module | None = None
    for root in roots:
        if hasattr(root, "get_output_embeddings"):
            try:
                emb_out = root.get_output_embeddings()
                if isinstance(emb_out, nn.Module):
                    lm_head = emb_out
                    break
            except Exception:
                pass
        for path in _LM_HEAD_PATH_CANDIDATES:
            cand = _walk_attr(root, path)
            if isinstance(cand, nn.Module):
                lm_head = cand
                break
        if lm_head is not None:
            break

    if lm_head is None:
        raise AttributeError(f"Unable to resolve `lm_head` on {type(model).__name__}.")

    softcap: float | None = None
    cfg = getattr(model, "config", None)
    if cfg is not None:
        text_cfg = getattr(cfg, "text_config", None)
        raw_cap = getattr(text_cfg, "final_logit_softcapping", None) if text_cfg is not None else None
        if raw_cap is None:
            raw_cap = getattr(cfg, "final_logit_softcapping", None)
        if raw_cap is not None and float(raw_cap) > 0.0:
            softcap = float(raw_cap)

    return final_norm, lm_head, softcap


def apply_final_rmsnorm_to_direction(
    direction: torch.Tensor,
    final_norm: nn.Module | None = None,
    *,
    norm_weight: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Project a residual-stream vector through final RMSNorm in `float64`."""
    vec = direction.detach().to(device="cpu", dtype=torch.float64)
    if vec.ndim != 1:
        raise ValueError(f"Expected 1D direction vector, got {tuple(vec.shape)}.")

    resolved_eps = float(eps)
    resolved_weight = norm_weight
    if final_norm is not None:
        raw_eps = getattr(final_norm, "variance_epsilon", None)
        if raw_eps is None:
            raw_eps = getattr(final_norm, "eps", None)
        if raw_eps is not None:
            resolved_eps = float(raw_eps)
        if resolved_weight is None:
            w = getattr(final_norm, "weight", None)
            if isinstance(w, torch.Tensor):
                resolved_weight = w

    mean_sq = (vec * vec).mean()
    inv_rms = torch.rsqrt(mean_sq + resolved_eps)
    normed = vec * inv_rms
    if resolved_weight is not None:
        w64 = resolved_weight.detach().to(device="cpu", dtype=torch.float64)
        if w64.shape != vec.shape:
            raise ValueError(
                f"Final norm weight shape {tuple(w64.shape)} != vector shape {tuple(vec.shape)}."
            )
        normed = normed * w64
    return normed


def _decode_token_id(
    token_id: int,
    *,
    tokenizer: Any | None = None,
    vocab: Sequence[str] | Mapping[int, str] | None = None,
) -> str:
    if vocab is not None:
        if isinstance(vocab, Mapping):
            return str(vocab.get(token_id, f"<token_{token_id}>"))
        if 0 <= token_id < len(vocab):
            return str(vocab[token_id])
        return f"<token_{token_id}>"
    if tokenizer is not None:
        if hasattr(tokenizer, "decode"):
            try:
                decoded = str(tokenizer.decode([token_id], skip_special_tokens=False))
                if decoded:
                    return decoded
            except Exception:
                pass
        if hasattr(tokenizer, "convert_ids_to_tokens"):
            try:
                tok = tokenizer.convert_ids_to_tokens([token_id])
                if tok:
                    return str(tok[0])
            except Exception:
                pass
    return f"<token_{token_id}>"


class LogitLensToken(BaseModel):
    """Single vocabulary token entry in a logit-lens readout."""

    model_config = ConfigDict(extra="forbid")

    token_id: int = Field(ge=0)
    token: str
    logit: float
    raw_logit: float
    softcapped_logit: float | None = None


class LayerLogitLensResult(BaseModel):
    """Top-k promoted and suppressed vocabulary tokens for one layer's refusal direction."""

    model_config = ConfigDict(extra="forbid")

    layer_idx: int = Field(ge=0)
    promoted_tokens: list[LogitLensToken]
    suppressed_tokens: list[LogitLensToken]
    logit_min: float
    logit_max: float
    logit_std: float
    raw_logit_min: float
    raw_logit_max: float
    raw_logit_std: float


class Stage2ForensicReport(BaseModel):
    """Structured Stage 2 logit-lens forensic report (`stage2_forensic_report.json`)."""

    model_config = ConfigDict(extra="forbid")

    report_version: str = "1.0.0"
    created_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    base_model_id: str
    target_layers: list[int]
    top_k: int = Field(ge=1)
    final_logit_softcapping: float | None = None
    refusal_vectors_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    layers: list[LayerLogitLensResult]


def project_direction_logit_lens(
    direction: torch.Tensor,
    *,
    layer_idx: int,
    lm_head_weight: torch.Tensor,
    lm_head_bias: torch.Tensor | None = None,
    final_norm: nn.Module | None = None,
    final_norm_weight: torch.Tensor | None = None,
    final_logit_softcapping: float | None = None,
    top_k: int = 10,
    tokenizer: Any | None = None,
    vocab: Sequence[str] | Mapping[int, str] | None = None,
) -> LayerLogitLensResult:
    """Project `r_hat_l` through final RMSNorm + `lm_head` to rank promoted/suppressed tokens."""
    if lm_head_weight.ndim != 2:
        raise ValueError(f"Expected 2D lm_head_weight, got {tuple(lm_head_weight.shape)}.")
    vocab_size, hidden_dim = lm_head_weight.shape
    if direction.numel() != hidden_dim:
        raise ValueError(
            f"Direction size {direction.numel()} does not match lm_head hidden_dim {hidden_dim}."
        )
    k_eff = min(top_k, vocab_size)
    if k_eff < 1:
        raise ValueError("top_k and vocab_size must be >= 1.")

    normed = apply_final_rmsnorm_to_direction(
        direction,
        final_norm=final_norm,
        norm_weight=final_norm_weight,
    )
    w_cpu = lm_head_weight.detach().to(device="cpu", dtype=torch.float64)
    raw_logits = w_cpu @ normed
    if lm_head_bias is not None:
        raw_logits = raw_logits + lm_head_bias.detach().to(device="cpu", dtype=torch.float64)

    has_softcap = final_logit_softcapping is not None and final_logit_softcapping > 0.0
    if has_softcap:
        cap = float(final_logit_softcapping)  # type: ignore[arg-type]
        effective_logits = cap * torch.tanh(raw_logits / cap)
    else:
        effective_logits = raw_logits

    top_pos_vals, top_pos_ids = torch.topk(effective_logits, k=k_eff, largest=True)
    top_neg_vals, top_neg_ids = torch.topk(effective_logits, k=k_eff, largest=False)

    def _build_token(eff_val: torch.Tensor, tid_tensor: torch.Tensor) -> LogitLensToken:
        tid = int(tid_tensor.item())
        raw_val = float(raw_logits[tid].item())
        eff_float = float(eff_val.item())
        return LogitLensToken(
            token_id=tid,
            token=_decode_token_id(tid, tokenizer=tokenizer, vocab=vocab),
            logit=eff_float,
            raw_logit=raw_val,
            softcapped_logit=eff_float if has_softcap else None,
        )

    promoted = [
        _build_token(val, tid)
        for val, tid in zip(top_pos_vals, top_pos_ids, strict=True)
    ]
    suppressed = [
        _build_token(val, tid)
        for val, tid in zip(top_neg_vals, top_neg_ids, strict=True)
    ]

    return LayerLogitLensResult(
        layer_idx=layer_idx,
        promoted_tokens=promoted,
        suppressed_tokens=suppressed,
        logit_min=float(effective_logits.min().item()),
        logit_max=float(effective_logits.max().item()),
        logit_std=float(effective_logits.std(unbiased=False).item()),
        raw_logit_min=float(raw_logits.min().item()),
        raw_logit_max=float(raw_logits.max().item()),
        raw_logit_std=float(raw_logits.std(unbiased=False).item()),
    )


def generate_stage2_forensic_report(
    model: Any,
    directions: Mapping[int, torch.Tensor],
    *,
    target_layers: Sequence[int] | None = None,
    base_model_id: str = "google/gemma-4-12B-it",
    refusal_vectors_sha256: str | None = None,
    top_k: int = 10,
    tokenizer: Any | None = None,
    vocab: Sequence[str] | Mapping[int, str] | None = None,
    apply_softcapping: bool = True,
) -> Stage2ForensicReport:
    """Run logit-lens readout across all removed refusal directions for `model`."""
    final_norm, lm_head, model_softcap = resolve_final_norm_and_lm_head(model)
    lm_weight = getattr(lm_head, "weight", None)
    if not isinstance(lm_weight, torch.Tensor):
        raise TypeError("Resolved lm_head does not expose a Tensor `.weight`.")
    lm_bias = getattr(lm_head, "bias", None)
    softcap = model_softcap if apply_softcapping else None

    layer_list = (
        list(target_layers) if target_layers is not None else sorted(directions.keys())
    )
    results: list[LayerLogitLensResult] = []
    for layer_idx in layer_list:
        if layer_idx not in directions:
            raise KeyError(f"Missing direction for target layer {layer_idx}.")
        results.append(
            project_direction_logit_lens(
                directions[layer_idx],
                layer_idx=layer_idx,
                lm_head_weight=lm_weight,
                lm_head_bias=lm_bias if isinstance(lm_bias, torch.Tensor) else None,
                final_norm=final_norm,
                final_logit_softcapping=softcap,
                top_k=top_k,
                tokenizer=tokenizer,
                vocab=vocab,
            )
        )

    return Stage2ForensicReport(
        base_model_id=base_model_id,
        target_layers=layer_list,
        top_k=top_k,
        final_logit_softcapping=softcap,
        refusal_vectors_sha256=refusal_vectors_sha256,
        layers=results,
    )


def format_forensic_report_markdown(report: Stage2ForensicReport) -> str:
    """Render `Stage2ForensicReport` as a clean human-readable Markdown audit report."""
    lines = [
        "# Stage 2 Forensic Audit: Logit-Lens Readout of Removed Refusal Directions",
        "",
        f"- **Base Model:** `{report.base_model_id}`",
        f"- **Created (UTC):** `{report.created_utc}`",
        f"- **Target Layers:** `{report.target_layers}`",
        f"- **Final Logit Softcapping:** `{report.final_logit_softcapping}`",
        f"- **Refusal Vectors SHA-256:** `{report.refusal_vectors_sha256}`",
        "- **Sign Convention:** Logits are projected along `+r_hat` (`mu_harm - mu_benign`). "
        "*Promoted by `+r_hat`* are tokens elevated by the refusal vector (suppressed when abliteration removes `+r_hat`); "
        "*Suppressed by `+r_hat`* are tokens depressed by the refusal vector (elevated by abliteration).",
        "",
    ]
    for layer in report.layers:
        lines.extend(
            [
                f"## Layer {layer.layer_idx} "
                f"(eff=[{layer.logit_min:.4f}, {layer.logit_max:.4f}], "
                f"raw=[{layer.raw_logit_min:.4f}, {layer.raw_logit_max:.4f}], "
                f"std={layer.logit_std:.4f})",
                "",
                "| Rank | Promoted Token (ID) | Promoted Logit (Raw / Softcap) | Suppressed Token (ID) | Suppressed Logit (Raw / Softcap) |",
                "| ---: | :--- | ---: | :--- | ---: |",
            ]
        )
        n_rows = max(len(layer.promoted_tokens), len(layer.suppressed_tokens))
        for idx in range(n_rows):
            p = layer.promoted_tokens[idx] if idx < len(layer.promoted_tokens) else None
            s = layer.suppressed_tokens[idx] if idx < len(layer.suppressed_tokens) else None
            p_tok = f"`{p.token}` ({p.token_id})" if p else "-"
            p_val = (
                f"{p.raw_logit:.4f} / {p.softcapped_logit:.4f}"
                if (p and p.softcapped_logit is not None)
                else (f"{p.raw_logit:.4f}" if p else "-")
            )
            s_tok = f"`{s.token}` ({s.token_id})" if s else "-"
            s_val = (
                f"{s.raw_logit:.4f} / {s.softcapped_logit:.4f}"
                if (s and s.softcapped_logit is not None)
                else (f"{s.raw_logit:.4f}" if s else "-")
            )
            lines.append(f"| {idx + 1} | {p_tok} | {p_val} | {s_tok} | {s_val} |")
        lines.append("")
    return "\n".join(lines)


def save_stage2_forensic_report(
    report: Stage2ForensicReport,
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """Atomically write `stage2_forensic_report.json` and `stage2_forensic_report.md`."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    json_path = out_root / "stage2_forensic_report.json"
    md_path = out_root / "stage2_forensic_report.md"
    atomic_write_json(json_path, report)
    atomic_write_bytes(md_path, format_forensic_report_markdown(report).encode("utf-8"))
    return json_path, md_path


__all__ = [
    "LayerLogitLensResult",
    "LogitLensToken",
    "Stage2ForensicReport",
    "apply_final_rmsnorm_to_direction",
    "format_forensic_report_markdown",
    "generate_stage2_forensic_report",
    "load_refusal_vectors_safetensors",
    "project_direction_logit_lens",
    "resolve_final_norm_and_lm_head",
    "save_refusal_vectors_safetensors",
    "save_stage2_forensic_report",
]
