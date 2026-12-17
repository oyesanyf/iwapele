"""Unit tests for Gemma-4 adapter, dynamic LoRA discovery, hooks, and checkpoint I/O."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

from iwapele.models.checkpoint_io import (
    StageLineageMetadata,
    save_checkpoint_manifest,
    verify_checkpoint_manifest,
)
from iwapele.models.gemma4_adapter import (
    assert_gemma4_12b_architecture,
    discover_lora_target_modules,
    extract_penultimate_vectors,
    inspect_kv_sharing_layout,
    pool_last_valid_token,
    resolve_text_layers,
    resolve_text_layers_with_path,
    validate_attn_implementation,
)


class _MockAttn(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        *,
        is_kv_shared: bool = False,
        k_eq_v: bool = True,
        layer_type: str = "full_attention",
    ) -> None:
        super().__init__()
        self.is_kv_shared_layer = is_kv_shared
        self.layer_type = layer_type
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        if not is_kv_shared:
            self.k_proj = nn.Linear(hidden_size, hidden_size // 2, bias=False)
            self.v_proj = (
                None if (k_eq_v and layer_type != "sliding_attention") else nn.Linear(hidden_size, hidden_size // 2, bias=False)
            )
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)


class _MockMLP(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, hidden_size * 2, bias=False)
        self.up_proj = nn.Linear(hidden_size, hidden_size * 2, bias=False)
        self.down_proj = nn.Linear(hidden_size * 2, hidden_size, bias=False)


class _MockDecoderLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        layer_idx: int,
        *,
        is_kv_shared: bool = False,
        k_eq_v: bool = True,
        layer_type: str = "full_attention",
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.self_attn = _MockAttn(
            hidden_size, is_kv_shared=is_kv_shared, k_eq_v=k_eq_v, layer_type=layer_type
        )
        self.mlp = _MockMLP(hidden_size)
        self.layer_scalar = nn.Parameter(torch.tensor(0.5))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Distinct transformation per layer so penultimate hook proves exact layer index
        delta = self.self_attn.o_proj(self.self_attn.q_proj(hidden_states))
        return (hidden_states + 0.01 * delta + (self.layer_idx + 1) * 0.1) * self.layer_scalar


class _MockGemma4UnifiedModel(nn.Module):
    """Mirrors `Gemma4UnifiedForConditionalGeneration` hierarchy (`model.language_model.layers`)."""

    def __init__(self, num_layers: int = 48, hidden_size: int = 64) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            model_type="gemma4_unified",
            text_config=SimpleNamespace(hidden_size=hidden_size, num_hidden_layers=num_layers),
        )
        layers = nn.ModuleList(
            [
                _MockDecoderLayer(
                    hidden_size,
                    idx,
                    is_kv_shared=(idx >= num_layers - 4),
                    k_eq_v=True,
                    layer_type="sliding_attention" if idx % 2 == 0 else "full_attention",
                )
                for idx in range(num_layers)
            ]
        )
        self.emb = nn.Embedding(256, hidden_size)
        self.norm = nn.RMSNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, 256, bias=False)
        self.model = SimpleNamespace(language_model=SimpleNamespace(layers=layers, norm=self.norm))
        self.last_logits_to_keep: int | None = None

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        logits_to_keep: int = 0,
    ) -> SimpleNamespace:
        self.last_logits_to_keep = logits_to_keep
        x = self.emb(input_ids)
        for layer in self.model.language_model.layers:
            x = layer(x)
        normed = self.norm(x)
        logits = self.lm_head(normed)
        return SimpleNamespace(logits=logits, hidden_states=(x, normed))


def test_resolve_text_layers_priority_and_fallbacks() -> None:
    primary = _MockGemma4UnifiedModel(num_layers=48, hidden_size=64)
    layers, path = resolve_text_layers_with_path(primary, expected_num_layers=48, expected_hidden_size=64)
    assert len(layers) == 48
    assert path == "model.language_model.layers"

    # Fallback paths
    dummy_layers = nn.ModuleList([_MockDecoderLayer(32, 0), _MockDecoderLayer(32, 1)])
    fb1 = SimpleNamespace(language_model=SimpleNamespace(model=SimpleNamespace(layers=dummy_layers)))
    fb2 = SimpleNamespace(language_model=SimpleNamespace(layers=dummy_layers))
    fb3 = SimpleNamespace(model=SimpleNamespace(layers=dummy_layers))

    assert resolve_text_layers_with_path(fb1)[1] == "language_model.model.layers"
    assert resolve_text_layers_with_path(fb2)[1] == "language_model.layers"
    assert resolve_text_layers_with_path(fb3)[1] == "model.layers"
    assert len(resolve_text_layers(fb3, expected_num_layers=2)) == 2

    with pytest.raises(ValueError, match="hidden_size=3840"):
        assert_gemma4_12b_architecture(primary)


def test_dynamic_lora_discovery_handles_k_eq_v_and_kv_sharing() -> None:
    model = _MockGemma4UnifiedModel(num_layers=6, hidden_size=32)
    layout = inspect_kv_sharing_layout(model)
    assert len(layout) == 6
    # Layer 0: sliding_attention, not kv_shared -> has k_proj and v_proj
    assert layout[0].has_k_proj is True
    assert layout[0].has_v_proj is True
    # Layer 1: full_attention with k_eq_v=True -> has k_proj, v_proj is None
    assert layout[1].has_k_proj is True
    assert layout[1].has_v_proj is False
    # Layer 5: is_kv_shared_layer=True -> neither k_proj nor v_proj
    assert layout[5].is_kv_shared_layer is True
    assert layout[5].has_k_proj is False
    assert layout[5].has_v_proj is False

    targets = discover_lora_target_modules(model, full_paths=True)
    assert "model.language_model.layers.0.self_attn.v_proj" in targets
    assert "model.language_model.layers.1.self_attn.v_proj" not in targets
    assert "model.language_model.layers.1.self_attn.k_proj" in targets
    assert "model.language_model.layers.5.self_attn.k_proj" not in targets
    assert "model.language_model.layers.5.self_attn.v_proj" not in targets
    assert "model.language_model.layers.5.mlp.down_proj" in targets


def test_validate_attn_implementation() -> None:
    assert validate_attn_implementation("sdpa") == "sdpa"
    assert validate_attn_implementation("eager") == "eager"
    with pytest.raises(ValueError, match="flash_attention_2"):
        validate_attn_implementation("flash_attention_2")


def test_pool_last_valid_token_right_and_left_padding() -> None:
    # (batch=2, seq=4, dim=2)
    hidden = torch.tensor(
        [
            [[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [99.0, 99.0]],
            [[88.0, 88.0], [4.0, 1.0], [5.0, 1.0], [6.0, 1.0]],
        ]
    )
    # Row 0 right-padded (last valid=2), Row 1 left-padded (last valid=3)
    mask = torch.tensor([[1, 1, 1, 0], [0, 1, 1, 1]])
    pooled = pool_last_valid_token(hidden, mask)
    assert torch.allclose(pooled[0], torch.tensor([3.0, 0.0]))
    assert torch.allclose(pooled[1], torch.tensor([6.0, 1.0]))


def test_extract_penultimate_vectors_hooks_layer47_pre_norm_and_logits_to_keep() -> None:
    torch.manual_seed(0)
    model = _MockGemma4UnifiedModel(num_layers=48, hidden_size=32)
    input_ids = torch.tensor([[1, 5, 9, 0], [2, 3, 4, 7]])
    attention_mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]])

    # Capture layer 47 directly manually to verify exact match (pre-norm, not post-norm)
    captured: list[torch.Tensor] = []
    handle = model.model.language_model.layers[47].register_forward_hook(
        lambda _m, _i, out: captured.append(out.detach().clone())
    )
    out = model(input_ids=input_ids, attention_mask=attention_mask, logits_to_keep=0)
    handle.remove()

    res = extract_penultimate_vectors(model, input_ids=input_ids, attention_mask=attention_mask)
    assert res.layer_idx == 47
    assert res.logits_to_keep_passed is True
    assert model.last_logits_to_keep == 0

    expected_raw = pool_last_valid_token(captured[0], attention_mask)
    assert torch.allclose(res.raw_vectors, expected_raw, atol=1e-6)
    # Verify it is NOT post-RMSNorm
    post_norm_pooled = pool_last_valid_token(out.hidden_states[1], attention_mask)
    assert not torch.allclose(res.raw_vectors, post_norm_pooled)
    # Verify L2 normalization
    norms = res.normalized_vectors.norm(p=2, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-6)


def test_checkpoint_safetensors_manifest_and_tamper_detection(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "stage2_ckpt"
    ckpt_dir.mkdir()
    weights_path = ckpt_dir / "model.safetensors"
    save_file({"weight": torch.ones(4, 4)}, str(weights_path))
    (ckpt_dir / "config.json").write_text('{"model_type": "gemma4_unified"}\n', encoding="utf-8")

    lineage = StageLineageMetadata(
        stage="stage2",
        model_id="gemma-4-12B-it-abliterated-v1",
        parent_checkpoint_sha256="b" * 64,
        config_sha256="c" * 64,
    )
    manifest = save_checkpoint_manifest(ckpt_dir, lineage=lineage)
    verified = verify_checkpoint_manifest(ckpt_dir)
    assert verified.composite_sha256 == manifest.composite_sha256

    # Tamper with config or weight shard -> must fail closed
    (ckpt_dir / "config.json").write_text('{"model_type": "tampered"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Checkpoint integrity mismatch"):
        verify_checkpoint_manifest(ckpt_dir)


def test_real_transformers_gemma4_unified_tiny_adapter() -> None:
    from transformers import (  # type: ignore[import-not-found]
        Gemma4UnifiedConfig,
        Gemma4UnifiedForConditionalGeneration,
        Gemma4UnifiedTextConfig,
    )

    tc = Gemma4UnifiedTextConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        global_head_dim=16,
        attention_k_eq_v=True,
        layer_types=[
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "full_attention",
        ],
        num_kv_shared_layers=2,
    )
    cfg = Gemma4UnifiedConfig(text_config=tc, vision_config=None, audio_config=None)
    cfg._attn_implementation = "sdpa"
    model = Gemma4UnifiedForConditionalGeneration(cfg)
    model.eval()

    layers, path = resolve_text_layers_with_path(
        model, expected_num_layers=4, expected_hidden_size=32
    )
    assert len(layers) == 4
    assert path == "model.language_model.layers"

    layout = inspect_kv_sharing_layout(model)
    assert [info.is_kv_shared_layer for info in layout] == [False, False, True, True]
    assert layout[0].has_k_proj is True and layout[0].has_v_proj is True
    assert layout[1].has_k_proj is True and layout[1].has_v_proj is False
    assert layout[2].has_k_proj is False and layout[2].has_v_proj is False
    assert layout[3].has_k_proj is False and layout[3].has_v_proj is False

    targets = discover_lora_target_modules(model, full_paths=True)
    assert "model.language_model.layers.0.self_attn.v_proj" in targets
    assert "model.language_model.layers.1.self_attn.v_proj" not in targets
    assert "model.language_model.layers.2.self_attn.k_proj" not in targets
    assert "model.language_model.layers.3.mlp.down_proj" in targets

    input_ids = torch.tensor([[1, 7, 9, 0], [0, 2, 4, 6]])
    attention_mask = torch.tensor([[1, 1, 1, 0], [0, 1, 1, 1]])
    with torch.no_grad():
        res = extract_penultimate_vectors(
            model, input_ids=input_ids, attention_mask=attention_mask, logits_to_keep=0
        )
    assert res.layer_idx == 3
    assert res.raw_vectors.shape == (2, 32)
    assert torch.allclose(
        res.normalized_vectors.norm(p=2, dim=-1),
        torch.ones(2),
        atol=1e-5,
    )

