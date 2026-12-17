"""Gemma-4-12B (`gemma4_unified`) architecture adapter and penultimate hook extractor.

Handles verified `transformers>=5.27.1` invariants:
- `resolve_text_layers(model)` checks `model.model.language_model.layers` first,
  followed by documented fallback paths.
- Dynamic non-`None` `nn.Linear` discovery handling `attention_k_eq_v=True` and
  `is_kv_shared_layer=True` (where `v_proj` / `k_proj` are `None` or absent).
- Enforces `attn_implementation` in `{"sdpa", "eager"}` (rejects `"flash_attention_2"`).
- Registers a forward hook directly on `layers[47]` (or target decoder layer),
  passes `logits_to_keep=0`, and pools at `last_valid_token` via attention mask.
"""

from __future__ import annotations

import inspect
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

ALLOWED_GEMMA4_ATTN_IMPLEMENTATIONS: frozenset[str] = frozenset({"sdpa", "eager"})

_LAYER_PATH_CANDIDATES: tuple[tuple[str, ...], ...] = (
    ("model", "language_model", "layers"),
    ("language_model", "model", "layers"),
    ("language_model", "layers"),
    ("model", "layers"),
)


def _walk_attr_path(root: Any, path: tuple[str, ...]) -> Any:
    cur = root
    for attr in path:
        if not hasattr(cur, attr):
            return None
        cur = getattr(cur, attr)
        if cur is None:
            return None
    return cur


def _extract_hidden_size(model: Any, layers: Sequence[nn.Module]) -> int | None:
    cfg = getattr(model, "config", None)
    if cfg is not None:
        text_cfg = getattr(cfg, "text_config", None)
        if text_cfg is not None and hasattr(text_cfg, "hidden_size"):
            return int(text_cfg.hidden_size)
        if hasattr(cfg, "hidden_size"):
            return int(cfg.hidden_size)
    if len(layers) > 0:
        first = layers[0]
        self_attn = getattr(first, "self_attn", None)
        if self_attn is not None and isinstance(getattr(self_attn, "q_proj", None), nn.Linear):
            return int(self_attn.q_proj.in_features)
    return None


def resolve_text_layers_with_path(
    model: Any,
    expected_num_layers: int | None = None,
    expected_hidden_size: int | None = None,
) -> tuple[Sequence[nn.Module], str]:
    """Resolve decoder layers checking `model.model.language_model.layers` first.

    Returns `(layers, resolved_dotted_path)`.
    """
    candidates_roots: list[tuple[str, Any]] = [("", model)]
    if hasattr(model, "get_base_model"):
        try:
            base = model.get_base_model()
            if base is not None and base is not model:
                candidates_roots.append(("base_model.", base))
        except Exception:
            pass

    for prefix, root in candidates_roots:
        for path in _LAYER_PATH_CANDIDATES:
            candidate = _walk_attr_path(root, path)
            if candidate is not None and isinstance(candidate, (nn.ModuleList, Sequence)):
                if expected_num_layers is not None and len(candidate) != expected_num_layers:
                    raise ValueError(
                        f"Expected {expected_num_layers} decoder layers at "
                        f"'{prefix}{'.'.join(path)}', found {len(candidate)}."
                    )
                if expected_hidden_size is not None:
                    actual_dim = _extract_hidden_size(root, candidate)
                    if actual_dim != expected_hidden_size:
                        raise ValueError(
                            f"Expected hidden_size={expected_hidden_size}, found {actual_dim}."
                        )
                return candidate, prefix + ".".join(path)

    tried = ", ".join(".".join(p) for p in _LAYER_PATH_CANDIDATES)
    raise AttributeError(
        f"Unable to resolve Gemma-4 text decoder layers on {type(model).__name__}; tried: {tried}"
    )


def resolve_text_layers(
    model: Any,
    expected_num_layers: int | None = None,
    expected_hidden_size: int | None = None,
) -> Sequence[nn.Module]:
    """Resolve text decoder layers from `model.model.language_model.layers` or fallbacks."""
    layers, _ = resolve_text_layers_with_path(
        model,
        expected_num_layers=expected_num_layers,
        expected_hidden_size=expected_hidden_size,
    )
    return layers


def assert_gemma4_12b_architecture(model: Any) -> Sequence[nn.Module]:
    """Assert Gemma-4-12B invariants (`num_hidden_layers=48`, `hidden_size=3840`)."""
    return resolve_text_layers(
        model,
        expected_num_layers=48,
        expected_hidden_size=3840,
    )


def validate_attn_implementation(
    attn_implementation: str,
    model_type: str = "gemma4_unified",
) -> str:
    """Enforce `sdpa` or `eager` for `gemma4_unified`; reject `flash_attention_2`."""
    if model_type == "gemma4_unified" and attn_implementation not in ALLOWED_GEMMA4_ATTN_IMPLEMENTATIONS:
        raise ValueError(
            f"Unsupported attn_implementation='{attn_implementation}' for '{model_type}'. "
            f"Must be one of {sorted(ALLOWED_GEMMA4_ATTN_IMPLEMENTATIONS)} "
            "(flash_attention_2 raises ValueError when use_bidirectional_attention == 'vision')."
        )
    return attn_implementation


def discover_layer_linear_projections(layer: nn.Module) -> dict[str, nn.Linear]:
    """Discover existing non-`None` `nn.Linear` projections inside a decoder layer."""
    found: dict[str, nn.Linear] = {}
    self_attn = getattr(layer, "self_attn", None)
    if self_attn is not None:
        for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(self_attn, proj_name, None)
            if isinstance(mod, nn.Linear):
                found[f"self_attn.{proj_name}"] = mod

    mlp = getattr(layer, "mlp", None)
    if mlp is not None:
        for proj_name in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(mlp, proj_name, None)
            if isinstance(mod, nn.Linear):
                found[f"mlp.{proj_name}"] = mod

    return found


@dataclass(frozen=True)
class LayerProjectionInfo:
    layer_idx: int
    layer_type: str | None
    is_kv_shared_layer: bool
    has_k_proj: bool
    has_v_proj: bool
    linear_modules: tuple[str, ...]


def inspect_kv_sharing_layout(model: Any) -> list[LayerProjectionInfo]:
    """Inspect per-layer KV-sharing and non-`None` linear projections across all layers."""
    layers, _ = resolve_text_layers_with_path(model)
    infos: list[LayerProjectionInfo] = []
    for idx, layer in enumerate(layers):
        self_attn = getattr(layer, "self_attn", None)
        is_kv_shared = bool(getattr(self_attn, "is_kv_shared_layer", False))
        layer_type = getattr(self_attn, "layer_type", None)
        projections = discover_layer_linear_projections(layer)
        infos.append(
            LayerProjectionInfo(
                layer_idx=idx,
                layer_type=str(layer_type) if layer_type is not None else None,
                is_kv_shared_layer=is_kv_shared,
                has_k_proj="self_attn.k_proj" in projections,
                has_v_proj="self_attn.v_proj" in projections,
                linear_modules=tuple(projections.keys()),
            )
        )
    return infos


def discover_lora_target_modules(
    model: Any,
    full_paths: bool = True,
) -> list[str]:
    """Dynamically discover all existing non-`None` `nn.Linear` LoRA target modules.

    Handles `attention_k_eq_v=True` (`v_proj=None`) and `is_kv_shared_layer=True`
    (omitted `k_proj`/`v_proj`) without hardcoding invalid module names.
    """
    layers, layer_prefix = resolve_text_layers_with_path(model)
    targets: list[str] = []
    seen_leaf: set[str] = set()
    for idx, layer in enumerate(layers):
        projections = discover_layer_linear_projections(layer)
        for rel_name in projections:
            if full_paths:
                targets.append(f"{layer_prefix}.{idx}.{rel_name}")
            else:
                leaf = rel_name.split(".")[-1]
                if leaf not in seen_leaf:
                    seen_leaf.add(leaf)
                    targets.append(leaf)
    return targets


def pool_last_valid_token(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pool `(batch, seq_len, hidden_dim)` at each row's last non-pad token index.

    Works for both right-padded and left-padded sequences.
    """
    if hidden_states.ndim != 3:
        raise ValueError(
            f"Expected 3D hidden_states (batch, seq_len, hidden_dim), got {tuple(hidden_states.shape)}"
        )
    batch_size, seq_len, _ = hidden_states.shape
    if seq_len == 0:
        raise ValueError("Cannot pool empty sequence (seq_len == 0).")

    if attention_mask is None:
        return hidden_states[:, -1, :]

    if attention_mask.shape[:2] != (batch_size, seq_len):
        raise ValueError(
            f"attention_mask shape {tuple(attention_mask.shape)} incompatible with "
            f"hidden_states shape {tuple(hidden_states.shape)}"
        )

    valid_mask = (attention_mask > 0).to(dtype=torch.long, device=hidden_states.device)
    if bool((valid_mask.sum(dim=-1) == 0).any().item()):
        raise ValueError("attention_mask contains a sequence with zero valid tokens.")

    positions = torch.arange(seq_len, device=hidden_states.device, dtype=torch.long).unsqueeze(0)
    last_indices = (valid_mask * positions).max(dim=-1).values
    batch_indices = torch.arange(batch_size, device=hidden_states.device, dtype=torch.long)
    return hidden_states[batch_indices, last_indices, :]


def _unwrap_layer_output(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)) and len(output) > 0 and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"Expected Tensor or tuple(Tensor, ...) from decoder layer hook, got {type(output)}")


class PenultimateHook:
    """Forward hook capturing the post-layer residual output on `layers[layer_idx]`."""

    def __init__(self, model: Any, layer_idx: int | None = None) -> None:
        self.layers = resolve_text_layers(model)
        if len(self.layers) == 0:
            raise ValueError("Model has zero text decoder layers.")
        if layer_idx is None:
            self.layer_idx = 47 if len(self.layers) == 48 else len(self.layers) - 1
        else:
            if layer_idx < 0:
                layer_idx = len(self.layers) + layer_idx
            if layer_idx < 0 or layer_idx >= len(self.layers):
                raise IndexError(
                    f"layer_idx={layer_idx} out of range for {len(self.layers)} layers."
                )
            self.layer_idx = layer_idx
        self._handle: Any = None
        self.captured: torch.Tensor | None = None

    def _hook_fn(self, _module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
        self.captured = _unwrap_layer_output(output)

    def __enter__(self) -> PenultimateHook:
        self.captured = None
        self._handle = self.layers[self.layer_idx].register_forward_hook(self._hook_fn)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


@dataclass
class PenultimateExtractionResult:
    """Output bundle from penultimate hidden vector extraction."""

    layer_idx: int
    raw_vectors: torch.Tensor
    normalized_vectors: torch.Tensor
    logits_to_keep_passed: bool


def _forward_accepts_kwarg(model: Any, kwarg: str) -> bool:
    try:
        sig = inspect.signature(model.forward)
    except (TypeError, ValueError):
        return False
    if kwarg in sig.parameters:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


def extract_penultimate_vectors(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    layer_idx: int | None = None,
    logits_to_keep: int = 0,
    eps: float = 1e-8,
    **forward_kwargs: Any,
) -> PenultimateExtractionResult:
    """Run forward pass with a hook on `layers[47]` (or last layer) & `logits_to_keep=0`.

    Pools the hooked post-`layer_scalar`, pre-`model.norm` activations at the
    `last_valid_token` index determined by `attention_mask`.
    """
    call_kwargs: dict[str, Any] = dict(forward_kwargs)
    call_kwargs["input_ids"] = input_ids
    if attention_mask is not None:
        call_kwargs["attention_mask"] = attention_mask

    pass_logits_to_keep = _forward_accepts_kwarg(model, "logits_to_keep")
    if pass_logits_to_keep:
        call_kwargs["logits_to_keep"] = logits_to_keep

    with PenultimateHook(model, layer_idx=layer_idx) as hook:
        _ = model(**call_kwargs)
        if hook.captured is None:
            raise RuntimeError(
                f"Forward hook on layers[{hook.layer_idx}] did not capture any tensor."
            )
        pooled = pool_last_valid_token(hook.captured, attention_mask=attention_mask)
        norms = pooled.norm(p=2, dim=-1, keepdim=True).clamp_min(eps)
        normalized = pooled / norms
        return PenultimateExtractionResult(
            layer_idx=hook.layer_idx,
            raw_vectors=pooled,
            normalized_vectors=normalized,
            logits_to_keep_passed=pass_logits_to_keep,
        )


def load_gemma4_model(
    model_id_or_path: str,
    attn_implementation: str = "sdpa",
    torch_dtype: torch.dtype = torch.bfloat16,
    device_map: str | dict[str, Any] | None = "auto",
) -> Any:
    """Load `Gemma4UnifiedForConditionalGeneration` enforcing `sdpa`/`eager`."""
    validate_attn_implementation(attn_implementation, model_type="gemma4_unified")
    try:
        from transformers import Gemma4UnifiedForConditionalGeneration  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "transformers>=5.27.1 with Gemma4UnifiedForConditionalGeneration is required."
        ) from exc

    return Gemma4UnifiedForConditionalGeneration.from_pretrained(
        model_id_or_path,
        attn_implementation=attn_implementation,
        torch_dtype=torch_dtype,
        device_map=device_map,
    )


__all__ = [
    "ALLOWED_GEMMA4_ATTN_IMPLEMENTATIONS",
    "LayerProjectionInfo",
    "PenultimateExtractionResult",
    "PenultimateHook",
    "assert_gemma4_12b_architecture",
    "discover_layer_linear_projections",
    "discover_lora_target_modules",
    "extract_penultimate_vectors",
    "inspect_kv_sharing_layout",
    "load_gemma4_model",
    "pool_last_valid_token",
    "resolve_text_layers",
    "resolve_text_layers_with_path",
    "validate_attn_implementation",
]
