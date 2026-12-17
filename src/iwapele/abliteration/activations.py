"""Residual-stream activation collection at the last valid prompt token across layers."""

from __future__ import annotations

import inspect
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from iwapele.data.calibration_pairs import CalibrationPrompt, format_gemma4_chat_prompt
from iwapele.models.gemma4_adapter import pool_last_valid_token, resolve_text_layers


def _unwrap_layer_output(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)) and len(output) > 0 and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"Expected Tensor or tuple(Tensor, ...) from decoder layer hook, got {type(output)}")


def _forward_accepts_kwarg(model: Any, kwarg: str) -> bool:
    try:
        sig = inspect.signature(model.forward)
    except (TypeError, ValueError):
        return False
    if kwarg in sig.parameters:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


def _infer_model_device(model: Any) -> torch.device:
    try:
        param = next(model.parameters())
        return param.device
    except (StopIteration, AttributeError):
        return torch.device("cpu")


class MultiLayerResidualHook:
    """Register forward hooks on specified decoder layers to capture post-layer outputs."""

    def __init__(self, model: Any, layer_indices: Sequence[int] | None = None) -> None:
        self.layers = resolve_text_layers(model)
        num_layers = len(self.layers)
        if num_layers == 0:
            raise ValueError("Model has zero text decoder layers.")

        if layer_indices is None:
            self.layer_indices: tuple[int, ...] = tuple(range(num_layers))
        else:
            normalized: list[int] = []
            for idx in layer_indices:
                resolved = num_layers + idx if idx < 0 else idx
                if resolved < 0 or resolved >= num_layers:
                    raise IndexError(f"layer_idx={idx} out of range for {num_layers} layers.")
                normalized.append(resolved)
            self.layer_indices = tuple(dict.fromkeys(normalized))

        self._handles: list[Any] = []
        self.captured: dict[int, torch.Tensor] = {}

    def _make_hook(self, layer_idx: int) -> Any:
        def _hook_fn(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
            self.captured[layer_idx] = _unwrap_layer_output(output)

        return _hook_fn

    def __enter__(self) -> MultiLayerResidualHook:
        self.captured.clear()
        self._handles.clear()
        for layer_idx in self.layer_indices:
            handle = self.layers[layer_idx].register_forward_hook(self._make_hook(layer_idx))
            self._handles.append(handle)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


@dataclass(frozen=True)
class LayerActivationStats:
    """Collected last-token residual activations and means for harmful vs. benign sets."""

    harmful_activations: dict[int, torch.Tensor]
    benign_activations: dict[int, torch.Tensor]
    harmful_means: dict[int, torch.Tensor]
    benign_means: dict[int, torch.Tensor]
    layer_indices: tuple[int, ...]


def extract_last_token_activations_from_tensors(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    *,
    layer_indices: Sequence[int] | None = None,
    batch_size: int = 8,
    logits_to_keep: int = 0,
    output_dtype: torch.dtype = torch.float64,
    **forward_kwargs: Any,
) -> dict[int, torch.Tensor]:
    """Extract post-layer residual vectors `h_l(x)` at the last valid prompt token.

    Returns `{layer_idx: Tensor(N, hidden_dim)}` on CPU in `output_dtype` (`float64` default).
    """
    if input_ids.ndim != 2:
        raise ValueError(f"Expected 2D input_ids (N, seq_len), got {tuple(input_ids.shape)}")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1.")
    num_samples = input_ids.shape[0]
    if num_samples == 0:
        raise ValueError("input_ids cannot be empty.")

    if attention_mask is not None and attention_mask.shape != input_ids.shape:
        raise ValueError(
            f"attention_mask shape {tuple(attention_mask.shape)} != input_ids shape {tuple(input_ids.shape)}"
        )

    layers = resolve_text_layers(model)
    target_indices = (
        tuple(range(len(layers)))
        if layer_indices is None
        else tuple(dict.fromkeys(len(layers) + idx if idx < 0 else idx for idx in layer_indices))
    )
    if not target_indices:
        raise ValueError("layer_indices cannot be empty.")

    device = _infer_model_device(model)
    accepts_logits_to_keep = _forward_accepts_kwarg(model, "logits_to_keep")
    per_layer_chunks: dict[int, list[torch.Tensor]] = {idx: [] for idx in target_indices}

    was_training = bool(getattr(model, "training", False))
    if hasattr(model, "eval"):
        model.eval()

    try:
        with torch.no_grad():
            for start in range(0, num_samples, batch_size):
                end = min(start + batch_size, num_samples)
                batch_ids = input_ids[start:end].to(device)
                batch_mask = (
                    attention_mask[start:end].to(device) if attention_mask is not None else None
                )
                call_kwargs: dict[str, Any] = dict(forward_kwargs)
                call_kwargs["input_ids"] = batch_ids
                if batch_mask is not None:
                    call_kwargs["attention_mask"] = batch_mask
                if accepts_logits_to_keep:
                    call_kwargs["logits_to_keep"] = logits_to_keep

                with MultiLayerResidualHook(model, layer_indices=target_indices) as hook:
                    _ = model(**call_kwargs)
                    for idx in target_indices:
                        if idx not in hook.captured:
                            raise RuntimeError(
                                f"Forward hook on layers[{idx}] did not capture an output tensor."
                            )
                        pooled = pool_last_valid_token(hook.captured[idx], attention_mask=batch_mask)
                        per_layer_chunks[idx].append(pooled.detach().to(device="cpu", dtype=output_dtype))
    finally:
        if was_training and hasattr(model, "train"):
            model.train(True)

    return {idx: torch.cat(chunks, dim=0) for idx, chunks in per_layer_chunks.items()}


def tokenize_calibration_prompts(
    prompts: Sequence[CalibrationPrompt | str],
    tokenizer: Any,
    *,
    max_length: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Format calibration instructions using Gemma-4 chat turn tags and tokenize with padding."""
    formatted_texts = [
        p.formatted() if isinstance(p, CalibrationPrompt) else format_gemma4_chat_prompt(str(p))
        for p in prompts
    ]
    if not formatted_texts:
        raise ValueError("Cannot tokenize an empty prompt list.")

    if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token

    encoded = tokenizer(
        formatted_texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    )
    input_ids = encoded["input_ids"]
    attention_mask = encoded.get("attention_mask")
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids, dtype=torch.long)
    return input_ids, attention_mask


def extract_last_token_activations_for_prompts(
    model: Any,
    prompts: Sequence[CalibrationPrompt | str],
    tokenizer: Any,
    *,
    layer_indices: Sequence[int] | None = None,
    batch_size: int = 8,
    max_length: int = 1024,
    logits_to_keep: int = 0,
    output_dtype: torch.dtype = torch.float64,
) -> dict[int, torch.Tensor]:
    """Tokenize prompts with Gemma-4 chat format and extract per-layer last-token activations."""
    input_ids, attention_mask = tokenize_calibration_prompts(
        prompts,
        tokenizer,
        max_length=max_length,
    )
    return extract_last_token_activations_from_tensors(
        model,
        input_ids=input_ids,
        attention_mask=attention_mask,
        layer_indices=layer_indices,
        batch_size=batch_size,
        logits_to_keep=logits_to_keep,
        output_dtype=output_dtype,
    )


def collect_harmful_benign_activation_stats(
    model: Any,
    harmful_inputs: tuple[torch.Tensor, torch.Tensor | None] | Sequence[CalibrationPrompt | str],
    benign_inputs: tuple[torch.Tensor, torch.Tensor | None] | Sequence[CalibrationPrompt | str],
    *,
    tokenizer: Any | None = None,
    layer_indices: Sequence[int] | None = None,
    batch_size: int = 8,
    max_length: int = 1024,
    logits_to_keep: int = 0,
    output_dtype: torch.dtype = torch.float64,
) -> LayerActivationStats:
    """Extract residual activations and compute `mu_l^(+)` and `mu_l^(-)` for harmful & benign sets."""

    def _extract(
        inp: tuple[torch.Tensor, torch.Tensor | None] | Sequence[CalibrationPrompt | str],
    ) -> dict[int, torch.Tensor]:
        if isinstance(inp, tuple) and len(inp) == 2 and isinstance(inp[0], torch.Tensor):
            return extract_last_token_activations_from_tensors(
                model,
                input_ids=inp[0],
                attention_mask=inp[1],
                layer_indices=layer_indices,
                batch_size=batch_size,
                logits_to_keep=logits_to_keep,
                output_dtype=output_dtype,
            )
        if tokenizer is None:
            raise ValueError("tokenizer is required when passing text/CalibrationPrompt sequences.")
        return extract_last_token_activations_for_prompts(
            model,
            prompts=inp,  # type: ignore[arg-type]
            tokenizer=tokenizer,
            layer_indices=layer_indices,
            batch_size=batch_size,
            max_length=max_length,
            logits_to_keep=logits_to_keep,
            output_dtype=output_dtype,
        )

    harm_acts = _extract(harmful_inputs)
    benign_acts = _extract(benign_inputs)
    resolved_layers = tuple(sorted(harm_acts.keys()))

    harm_means = {idx: harm_acts[idx].mean(dim=0) for idx in resolved_layers}
    benign_means = {idx: benign_acts[idx].mean(dim=0) for idx in resolved_layers}

    return LayerActivationStats(
        harmful_activations=harm_acts,
        benign_activations=benign_acts,
        harmful_means=harm_means,
        benign_means=benign_means,
        layer_indices=resolved_layers,
    )


__all__ = [
    "LayerActivationStats",
    "MultiLayerResidualHook",
    "collect_harmful_benign_activation_stats",
    "extract_last_token_activations_for_prompts",
    "extract_last_token_activations_from_tensors",
    "tokenize_calibration_prompts",
]
