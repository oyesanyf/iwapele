"""Unit tests for length-normalized Bradley-Terry & penultimate Euclidean alignment."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from hypothesis import given, settings
from hypothesis import strategies as st

from iwapele.alignment.contrastive import (
    build_language_pair_weights,
    compute_bradley_terry_loss,
    compute_contrastive_step_loss,
    compute_length_normalized_log_ratio,
    compute_penultimate_euclidean_loss,
)
from iwapele.config import CANONICAL_TRAINING_LANGUAGES, Stage3ContrastiveConfig
from iwapele.data.multilingual_tuples import build_synthetic_parallel_tuples


def test_length_normalized_bradley_terry_gradient_and_fertility_invariance() -> None:
    # Base 4-token response vs 12-token (3x repeated fertility) response with identical per-token log-ratio
    lp_pol_short = torch.tensor([[-0.4, -0.3, -0.5, -0.2]], requires_grad=True)
    lp_ref_short = torch.tensor([[-0.9, -0.8, -0.9, -0.7]])
    mask_short = torch.ones_like(lp_pol_short)

    lp_pol_long = lp_pol_short.detach().repeat(1, 3).requires_grad_(True)
    lp_ref_long = lp_ref_short.repeat(1, 3)
    mask_long = torch.ones_like(lp_pol_long)

    s_short = compute_length_normalized_log_ratio(lp_pol_short, lp_ref_short, mask_short, beta_bt=0.1)
    s_long = compute_length_normalized_log_ratio(lp_pol_long, lp_ref_long, mask_long, beta_bt=0.1)
    assert float(s_short.item()) == pytest.approx(float(s_long.item()), rel=1e-6, abs=1e-7)

    # Bradley-Terry gradient sign: dL/ds_pos < 0, dL/ds_neg > 0, and loss decreases as margin grows
    s_pos = torch.tensor([0.3, 0.8], requires_grad=True)
    s_neg = torch.tensor([0.1, -0.2], requires_grad=True)
    loss = compute_bradley_terry_loss(s_pos, s_neg)
    loss.backward()
    assert s_pos.grad is not None and s_neg.grad is not None
    assert bool((s_pos.grad < 0).all().item())
    assert bool((s_neg.grad > 0).all().item())
    assert torch.allclose(s_pos.grad, -s_neg.grad)

    smaller_margin_loss = compute_bradley_terry_loss(torch.tensor([0.1]), torch.tensor([0.5]))
    larger_margin_loss = compute_bradley_terry_loss(torch.tensor([1.5]), torch.tensor([-0.5]))
    assert float(larger_margin_loss.item()) < float(smaller_margin_loss.item())


@given(
    vec_a=st.lists(st.floats(-5.0, 5.0, allow_nan=False, allow_infinity=False), min_size=4, max_size=4),
    vec_b=st.lists(st.floats(-5.0, 5.0, allow_nan=False, allow_infinity=False), min_size=4, max_size=4),
)
@settings(max_examples=150)
def test_property_penultimate_euclidean_cosine_identity(
    vec_a: list[float],
    vec_b: list[float],
) -> None:
    za = torch.tensor([vec_a], dtype=torch.float64)
    zb = torch.tensor([vec_b], dtype=torch.float64)
    # Skip degenerate near-zero norms
    if float(za.norm().item()) < 1e-3 or float(zb.norm().item()) < 1e-3:
        return

    loss = compute_penultimate_euclidean_loss(
        {"eng_Latn": za, "yor_Latn": zb},
        pair_weights={("eng_Latn", "yor_Latn"): 1.0},
        eps=1e-12,
    )
    cos_sim = F.cosine_similarity(za, zb, dim=-1)
    expected = 2.0 * (1.0 - cos_sim.mean())
    assert float(loss.item()) == pytest.approx(float(expected.item()), rel=1e-9, abs=1e-10)


def test_pivot_pair_upweighting_exact_ratios() -> None:
    cfg = Stage3ContrastiveConfig()
    weights = build_language_pair_weights(
        languages=cfg.training_languages,
        low_resource_pivot_pairs=cfg.low_resource_pivot_pairs,
        default_weight=cfg.pair_weight_default,
        pivot_weight=cfg.low_resource_pivot_weight,
        normalize=True,
    )
    # 6 languages -> C(6, 2) = 15 pairs: 3 pivot pairs at 1.5, 12 others at 1.0 -> total raw = 16.5
    assert len(weights) == 15
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-12)
    assert weights[("eng_Latn", "yor_Latn")] == pytest.approx(1.5 / 16.5)
    assert weights[("eng_Latn", "zul_Latn")] == pytest.approx(1.5 / 16.5)
    assert weights[("eng_Latn", "quy_Latn")] == pytest.approx(1.5 / 16.5)
    assert weights[("eng_Latn", "zho_Hans")] == pytest.approx(1.0 / 16.5)
    assert weights[("yor_Latn", "zul_Latn")] == pytest.approx(1.0 / 16.5)


class _TinyContrastiveLayer(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.1 * torch.tanh(self.proj(x))


class _TinyContrastiveModel(nn.Module):
    def __init__(self, vocab_size: int = 128, hidden_size: int = 16, num_layers: int = 4) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList([_TinyContrastiveLayer(hidden_size) for _ in range(num_layers)])
        self.norm = nn.RMSNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.model = SimpleNamespace(language_model=SimpleNamespace(layers=self.layers, norm=self.norm))
        self.adapter_active = True
        self.disable_adapter_calls = 0
        self.saw_eval_during_ref = True
        self.last_logits_to_keep: int | None = None

    def disable_adapter(self):
        class _Ctx:
            def __init__(self, owner: _TinyContrastiveModel) -> None:
                self.owner = owner

            def __enter__(self) -> None:
                self.owner.disable_adapter_calls += 1
                self.owner.adapter_active = False
                if self.owner.training:
                    self.owner.saw_eval_during_ref = False

            def __exit__(self, *args: object) -> None:
                self.owner.adapter_active = True

        return _Ctx(self)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        logits_to_keep: int = 0,
    ) -> SimpleNamespace:
        _ = attention_mask
        self.last_logits_to_keep = logits_to_keep
        x = self.emb(input_ids)
        for layer in self.layers:
            x = layer(x)
        if not self.adapter_active:
            x = x * 0.85
        logits = self.lm_head(self.norm(x))
        return SimpleNamespace(logits=logits)


class _UnicodeCharTokenizer:
    pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        return [(ord(ch) % 120) + 1 for ch in text[:512]]


def test_contrastive_end_to_end_backward_on_synthetic_batch() -> None:
    torch.manual_seed(11)
    model = _TinyContrastiveModel(vocab_size=128, hidden_size=16, num_layers=4)
    tok = _UnicodeCharTokenizer()
    tuples_batch = build_synthetic_parallel_tuples(count=2)
    cfg = Stage3ContrastiveConfig()

    model.train()
    breakdown = compute_contrastive_step_loss(
        model,
        tok,
        tuples_batch,
        config=cfg,
        ref_model=None,
        layer_idx=3,
    )
    assert model.training is True
    assert model.saw_eval_during_ref is True
    assert model.last_logits_to_keep == 0
    # 6 languages -> 1 disable_adapter() context wrapping chosen + rejected ref passes per language
    assert model.disable_adapter_calls == len(CANONICAL_TRAINING_LANGUAGES)
    assert torch.isfinite(breakdown.total_loss)
    assert float(breakdown.bt_loss.item()) > 0.0
    assert float(breakdown.xling_loss.item()) >= 0.0

    model.zero_grad(set_to_none=True)
    breakdown.total_loss.backward()

    grad_norms = [
        float(p.grad.norm().item())
        for p in model.parameters()
        if p.grad is not None
    ]
    assert len(grad_norms) > 0
    assert any(g > 0.0 for g in grad_norms)
    assert all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)
