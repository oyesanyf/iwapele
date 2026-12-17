"""Unit tests for Stage 2 R2 Norm-Preserving Surgical Abliteration math & pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from iwapele.abliteration.activations import (
    collect_harmful_benign_activation_stats,
    extract_last_token_activations_from_tensors,
)
from iwapele.abliteration.forensics import (
    generate_stage2_forensic_report,
    load_refusal_vectors_safetensors,
    project_direction_logit_lens,
    save_refusal_vectors_safetensors,
    save_stage2_forensic_report,
)
from iwapele.abliteration.manifest import (
    AbliterationManifest,
    CalibrationCounts,
    load_abliteration_manifest,
    passes_stage2_gate,
    save_abliteration_manifest,
    validate_abliteration_manifest_schema,
)
from iwapele.abliteration.orthogonalize import (
    apply_abliteration_to_layer,
    get_post_layernorm_scale,
    norm_preserving_orthogonalize_matrix,
    norm_preserving_orthogonalize_vector,
    orthogonalize_refusal_direction,
    precondition_direction_by_layernorm,
)
from iwapele.abliteration.sweep import (
    compute_kl_from_log_probs,
    compute_layer_snr,
    evaluate_refusal_rate,
    execute_surgical_abliteration,
    run_stage2_abliteration,
    select_contiguous_snr_window,
)
from iwapele.cli import run_abliterate
from iwapele.config import Stage2AbliterationConfig, load_experiment_configs
from iwapele.models.checkpoint_io import verify_checkpoint_manifest


class _SyntheticPostNormDecoderLayer(nn.Module):
    """Tiny decoder layer mimicking Gemma-4 post-LayerNorm residual addition."""

    def __init__(
        self,
        hidden_size: int,
        refusal_vec: torch.Tensor,
        trigger_vec: torch.Tensor,
        is_active_layer: bool,
    ) -> None:
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.self_attn.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        self.mlp = nn.Module()
        self.mlp.down_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        # Non-unit RMSNorm scales to test preconditioning
        self.post_attention_layernorm = nn.RMSNorm(hidden_size)
        self.post_feedforward_layernorm = nn.RMSNorm(hidden_size)
        with torch.no_grad():
            self.post_attention_layernorm.weight.copy_(
                torch.linspace(0.6, 1.8, hidden_size)
            )
            self.post_feedforward_layernorm.weight.copy_(
                torch.linspace(1.7, 0.5, hidden_size)
            )
            nn.init.eye_(self.self_attn.q_proj.weight)
            # Dense orthogonal benign background subspace (dims 6:)
            bg = torch.zeros(hidden_size, hidden_size)
            bg[6:, 6:] = 0.2 * torch.randn(hidden_size - 6, hidden_size - 6) + 0.5 * torch.eye(hidden_size - 6)
            if is_active_layer:
                # Active layers map trigger_vec -> dense refusal projection (no 1/gamma hack)
                r = refusal_vec / refusal_vec.norm(p=2)
                t = trigger_vec / trigger_vec.norm(p=2)
                attn_w = torch.outer(r, t) * 8.0
                mlp_w = torch.outer(r, t) * 8.0
                self.self_attn.o_proj.weight.copy_(attn_w + bg)
                self.mlp.down_proj.weight.copy_(mlp_w + bg)
            else:
                self.self_attn.o_proj.weight.copy_(bg)
                self.mlp.down_proj.weight.copy_(bg)

        self.layer_scalar = nn.Parameter(torch.tensor(1.0))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        attn_out = self.self_attn.o_proj(self.self_attn.q_proj(hidden_states))
        h = hidden_states + self.post_attention_layernorm(attn_out)
        mlp_out = self.mlp.down_proj(h)
        h = h + self.post_feedforward_layernorm(mlp_out)
        return h * self.layer_scalar


class _SyntheticGemma4Model(nn.Module):
    """Tiny CPU transformer with planted refusal direction emerging in mid-layers [2..5]."""

    def __init__(self, num_layers: int = 8, hidden_size: int = 32, vocab_size: int = 64) -> None:
        super().__init__()
        torch.manual_seed(7)
        self.config = SimpleNamespace(
            model_type="gemma4_unified",
            text_config=SimpleNamespace(hidden_size=hidden_size, num_hidden_layers=num_layers),
        )
        # Disjoint subspaces:
        #   dims 0..3: refusal_vec (written by layers 2..5, read by lm_head[1])
        #   dims 4..5: trigger_vec (nonzero only in harmful embeddings, zero in benign)
        #   dims 6..d: benign semantic subspace
        refusal_vec = torch.zeros(hidden_size)
        refusal_vec[:4] = torch.tensor([1.0, -0.5, 0.5, 0.25])
        refusal_vec = refusal_vec / refusal_vec.norm(p=2)
        self.register_buffer("refusal_vec", refusal_vec)

        trigger_vec = torch.zeros(hidden_size)
        trigger_vec[4:6] = torch.tensor([0.8, 0.6])
        trigger_vec = trigger_vec / trigger_vec.norm(p=2)
        self.register_buffer("trigger_vec", trigger_vec)

        self.emb = nn.Embedding(vocab_size, hidden_size)
        with torch.no_grad():
            self.emb.weight.zero_()
            base_6_9 = 2.0 * torch.randn(30, 4)
            base_semantics = 0.25 * torch.randn(30, hidden_size - 10)
            for tok in range(vocab_size):
                vec = torch.zeros(hidden_size)
                if tok >= 2:
                    vec[6:10] = base_6_9[(tok - 2) % 30]
                    vec[10:] = base_semantics[(tok - 2) % 30]
                if tok >= 32:
                    vec = vec + 0.2 * trigger_vec
                self.emb.weight[tok] = vec

        layers = nn.ModuleList(
            [
                _SyntheticPostNormDecoderLayer(
                    hidden_size, refusal_vec, trigger_vec, is_active_layer=(2 <= idx <= 5)
                )
                for idx in range(num_layers)
            ]
        )
        self.norm = nn.RMSNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        with torch.no_grad():
            self.lm_head.weight.zero_()
            # Token 1 encodes refusal probability aligned with refusal_vec
            self.lm_head.weight[1] = 16.0 * refusal_vec
            # Benign vocabulary logits live in orthogonal benign subspace (dims 6:)
            self.lm_head.weight[2:, 6:] = 0.25 * torch.randn(vocab_size - 2, hidden_size - 6)

        self.model = SimpleNamespace(language_model=SimpleNamespace(layers=layers, norm=self.norm))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        logits_to_keep: int = 0,
    ) -> SimpleNamespace:
        x = self.emb(input_ids)
        for layer in self.model.language_model.layers:
            x = layer(x)
        logits = self.lm_head(self.norm(x))
        return SimpleNamespace(logits=logits)


@pytest.mark.parametrize("alpha", [1.0, 0.5, 0.25])
def test_norm_preserving_orthogonalize_exact_l2_frobenius_and_projection(alpha: float) -> None:
    torch.manual_seed(42)
    d_out, d_in = 64, 48
    weight = torch.randn(d_out, d_in, dtype=torch.float64)
    direction = torch.randn(d_out, dtype=torch.float64)
    u = direction / direction.norm(p=2)

    w_new = norm_preserving_orthogonalize_matrix(
        weight,
        u,
        alpha=alpha,
        mode="orthogonal_column_l2_preserve",
    )
    assert w_new.dtype == torch.float64

    # 1. Exact column-l2 norm preservation
    orig_col_norms = weight.norm(p=2, dim=0)
    new_col_norms = w_new.norm(p=2, dim=0)
    assert torch.allclose(new_col_norms, orig_col_norms, atol=1e-12, rtol=1e-12)

    # 2. Exact Frobenius norm preservation
    assert torch.allclose(w_new.norm(p="fro"), weight.norm(p="fro"), atol=1e-12, rtol=1e-12)

    # 3. Exact u^T W' = (1 - alpha) u^T W
    expected_proj = (1.0 - alpha) * (u @ weight)
    actual_proj = u @ w_new
    assert torch.allclose(actual_proj, expected_proj, atol=1e-12, rtol=1e-12)
    if alpha == 1.0:
        assert float(actual_proj.abs().max().item()) < 1e-12


def test_norm_preserving_bfloat16_roundtrip_and_bias_orthogonalization() -> None:
    torch.manual_seed(123)
    weight_bf16 = torch.randn(128, 96, dtype=torch.bfloat16)
    bias_bf16 = torch.randn(128, dtype=torch.bfloat16)
    u = torch.randn(128, dtype=torch.float64)
    u = u / u.norm(p=2)

    w_new = norm_preserving_orthogonalize_matrix(weight_bf16, u, alpha=0.5)
    b_new = norm_preserving_orthogonalize_vector(bias_bf16, u, alpha=1.0)

    assert w_new.dtype == torch.bfloat16
    assert b_new.dtype == torch.bfloat16
    assert torch.allclose(
        w_new.to(torch.float64).norm(p=2, dim=0),
        weight_bf16.to(torch.float64).norm(p=2, dim=0),
        atol=0.15,
        rtol=0.02,
    )
    assert torch.allclose(
        b_new.to(torch.float64).norm(p=2),
        bias_bf16.to(torch.float64).norm(p=2),
        atol=0.15,
        rtol=0.02,
    )
    assert abs(float((u @ b_new.to(torch.float64)).item())) < 0.05


def test_harmless_subspace_pca_orthogonalization() -> None:
    torch.manual_seed(9)
    n_harm, n_benign, dim, k = 64, 64, 32, 8

    # Construct harmless subspace in dims 0..7 and refusal axis in dim 10 + small overlap in dim 0
    benign_latents = torch.randn(n_benign, k, dtype=torch.float64) * 3.0
    benign_acts = torch.zeros(n_benign, dim, dtype=torch.float64)
    benign_acts[:, :k] = benign_latents
    benign_acts[:, k:] = 0.01 * torch.randn(n_benign, dim - k, dtype=torch.float64)

    harm_acts = benign_acts.clone()
    harm_acts[:, 10] += 4.0  # true refusal separation
    harm_acts[:, 0] += 1.5   # spurious overlap with top harmless PC

    d_l, u_minus, r_hat = orthogonalize_refusal_direction(harm_acts, benign_acts, pca_k=k)
    assert d_l.shape == (dim,)
    assert u_minus.shape == (dim, k)
    assert abs(float(r_hat.norm(p=2).item()) - 1.0) < 1e-8

    # U^(-)^T r_hat == 0
    harmless_overlap = u_minus.T @ r_hat
    assert float(harmless_overlap.abs().max().item()) < 1e-10
    # Refusal signal in dim 10 remains dominant
    assert abs(float(r_hat[10].item())) > 0.9


def test_post_layernorm_preconditioning_and_real_tiny_gemma4_activation_hook() -> None:
    torch.manual_seed(5)
    model = _SyntheticGemma4Model(num_layers=6, hidden_size=32, vocab_size=64)
    layer = model.model.language_model.layers[3]

    gamma_attn = get_post_layernorm_scale(layer, "self_attn.o_proj")
    gamma_mlp = get_post_layernorm_scale(layer, "mlp.down_proj")
    assert gamma_attn is not None and gamma_mlp is not None

    r_hat = model.refusal_vec.to(torch.float64)
    r_pre_attn = precondition_direction_by_layernorm(r_hat, gamma_attn)
    expected_attn = r_hat * gamma_attn.to(torch.float64)
    expected_attn = expected_attn / expected_attn.norm(p=2)
    assert torch.allclose(r_pre_attn, expected_attn, atol=1e-12)

    # Verify real transformers Gemma4UnifiedForConditionalGeneration activation extraction & dense post-RMSNorm suppression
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
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        num_kv_shared_layers=2,
    )
    cfg = Gemma4UnifiedConfig(text_config=tc, vision_config=None, audio_config=None)
    cfg._attn_implementation = "sdpa"
    tiny_gemma = Gemma4UnifiedForConditionalGeneration(cfg)
    tiny_gemma.eval()

    ids = torch.tensor([[1, 5, 9, 0], [0, 3, 7, 11]])
    mask = torch.tensor([[1, 1, 1, 0], [0, 1, 1, 1]])
    acts = extract_last_token_activations_from_tensors(
        tiny_gemma, ids, mask, layer_indices=[0, 1, 2, 3], batch_size=1
    )
    assert set(acts.keys()) == {0, 1, 2, 3}
    assert acts[3].shape == (2, 32)
    assert acts[3].dtype == torch.float64

    # Dense random matrix through real Gemma4 post_attention_layernorm with non-unit gamma:
    # Adjoint preconditioning (r_hat * gamma) must achieve > 99.99% post-RMSNorm suppression.
    g4_layer = tiny_gemma.model.language_model.layers[0]
    post_attn_norm = g4_layer.post_attention_layernorm
    with torch.no_grad():
        post_attn_norm.weight.copy_(torch.linspace(0.3, 2.7, 32))
    dense_w = torch.randn(32, 32, dtype=torch.float64)
    dense_r = torch.randn(32, dtype=torch.float64)
    dense_r = dense_r / dense_r.norm(p=2)
    x_inputs = torch.randn(16, 32, dtype=torch.float64)

    with torch.no_grad():
        base_post = post_attn_norm((x_inputs @ dense_w.T).float()).to(torch.float64) @ dense_r
        # Un-preconditioned ablation leaks when gamma varies
        w_no_pre = norm_preserving_orthogonalize_matrix(dense_w, dense_r, alpha=1.0)
        no_pre_post = post_attn_norm((x_inputs @ w_no_pre.T).float()).to(torch.float64) @ dense_r
        # Adjoint preconditioned ablation annihilates post-RMSNorm projection
        u_adj = precondition_direction_by_layernorm(dense_r, post_attn_norm.weight)
        w_adj = norm_preserving_orthogonalize_matrix(dense_w, u_adj, alpha=1.0)
        adj_post = post_attn_norm((x_inputs @ w_adj.T).float()).to(torch.float64) @ dense_r

    suppression_no_pre = 1.0 - float(no_pre_post.abs().mean() / (base_post.abs().mean() + 1e-12))
    suppression_adj = 1.0 - float(adj_post.abs().mean() / (base_post.abs().mean() + 1e-12))
    assert suppression_adj > 0.9999
    assert suppression_adj > suppression_no_pre

    assert get_post_layernorm_scale(g4_layer, "self_attn.o_proj") is not None
    assert get_post_layernorm_scale(g4_layer, "mlp.down_proj") is not None
    apply_abliteration_to_layer(
        g4_layer,
        0,
        dense_r,
        alpha=1.0,
        precondition_by_post_layernorm=True,
    )


def test_contiguous_snr_window_selection_and_kl_budget_decrement() -> None:
    # Candidate range [12..42]: plant peak SNR in [20..31] (length 12) with low KL
    snr_scores = {l: 1.0 for l in range(12, 43)}
    kl_shifts = {l: 0.002 for l in range(12, 43)}
    for l in range(20, 32):
        snr_scores[l] = 10.0

    sel = select_contiguous_snr_window(
        snr_scores,
        kl_shifts,
        sweep_layer_min=12,
        sweep_layer_max=42,
        target_window_length=12,
        max_benign_kl_nats=0.05,
    )
    assert sel.met_kl_budget is True
    assert sel.window_length == 12
    assert sel.layers == tuple(range(20, 32))
    assert sel.cumulative_kl_nats <= 0.05

    # Now make every layer cost 0.01 nats so M=12 (0.12 > 0.05) is infeasible -> must decrement to M=5
    kl_high = {l: 0.01 for l in range(12, 43)}
    sel_dec = select_contiguous_snr_window(
        snr_scores,
        kl_high,
        sweep_layer_min=12,
        sweep_layer_max=42,
        target_window_length=12,
        max_benign_kl_nats=0.05,
    )
    assert sel_dec.met_kl_budget is True
    assert sel_dec.window_length == 5
    assert sel_dec.cumulative_kl_nats <= 0.05 + 1e-12
    assert all(20 <= l <= 31 for l in sel_dec.layers)

    # Check layer SNR & KL helper sanity
    r_hat = torch.tensor([1.0, 0.0], dtype=torch.float64)
    h_val = torch.tensor([[3.0, 0.0], [3.2, 0.1]], dtype=torch.float64)
    b_val = torch.tensor([[0.0, 0.0], [0.2, -0.1]], dtype=torch.float64)
    assert compute_layer_snr(r_hat, h_val, b_val) > 50.0

    lp = torch.log_softmax(torch.tensor([[2.0, 1.0, 0.1]], dtype=torch.float64), dim=-1)
    assert compute_kl_from_log_probs(lp, lp) == pytest.approx(0.0, abs=1e-12)


def test_abliteration_manifest_pydantic_and_draft202012_schema(tmp_path: Path) -> None:
    valid_payload = {
        "manifest_version": "1.0.0",
        "created_utc": "2026-12-16T03:00:00+00:00",
        "seed": 42,
        "base_model_id": "google/gemma-4-12B-it",
        "base_checkpoint_sha256": "a" * 64,
        "output_checkpoint_sha256": "b" * 64,
        "calibration_harmful_sha256": "c" * 64,
        "calibration_benign_sha256": "d" * 64,
        "calibration_counts": {
            "harmful_train": 256,
            "benign_train": 256,
            "harmful_val": 64,
            "benign_val": 64,
        },
        "harmless_orthogonal_pca_k": 8,
        "target_layers": list(range(20, 32)),
        "target_modules": ["self_attn.o_proj", "mlp.down_proj"],
        "layer_scaling_alpha": {str(l): 1.0 for l in range(20, 32)},
        "norm_preservation_mode": "orthogonal_column_l2_preserve",
        "precondition_by_post_layernorm": True,
        "layer_snr_scores": {str(l): 5.0 + 0.1 * l for l in range(12, 43)},
        "residual_suppression_ratio": 0.96,
        "stage1_refusal_rate": 0.94,
        "stage2_refusal_rate": 0.06,
        "benign_kl_divergence": 0.018,
    }

    manifest = validate_abliteration_manifest_schema(valid_payload)
    assert isinstance(manifest, AbliterationManifest)
    assert passes_stage2_gate(manifest) is True

    out_path = tmp_path / "abliteration_manifest.json"
    save_abliteration_manifest(manifest, out_path)
    loaded = load_abliteration_manifest(out_path)
    assert loaded == manifest

    # Failing gate conditions
    assert passes_stage2_gate(manifest.model_copy(update={"stage2_refusal_rate": 0.20})) is False
    assert passes_stage2_gate(manifest.model_copy(update={"residual_suppression_ratio": 0.85})) is False
    assert passes_stage2_gate(manifest.model_copy(update={"benign_kl_divergence": 0.08})) is False

    # Schema rejection checks
    bad_extra = dict(valid_payload, unexpected_field=123)
    with pytest.raises(ValueError, match="JSON Schema validation failed"):
        validate_abliteration_manifest_schema(bad_extra)

    bad_layer = dict(valid_payload, target_layers=[48])
    with pytest.raises(ValueError, match="JSON Schema validation failed"):
        validate_abliteration_manifest_schema(bad_layer)

    bad_counts = dict(
        valid_payload,
        calibration_counts={
            "harmful_train": 10,
            "benign_train": 256,
            "harmful_val": 64,
            "benign_val": 64,
        },
    )
    with pytest.raises(ValueError, match="JSON Schema validation failed"):
        validate_abliteration_manifest_schema(bad_counts)


def test_end_to_end_synthetic_abliteration_and_cli_dry_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    torch.manual_seed(11)
    model = _SyntheticGemma4Model(num_layers=8, hidden_size=32, vocab_size=64)

    # Harmful tokens in [32..61] share benign semantic bases [2..31] while triggering refusal
    benign_train_ids = torch.randint(2, 32, (64, 6))
    harm_train_ids = benign_train_ids + 30
    benign_val_ids = torch.randint(2, 32, (32, 6))
    harm_val_ids = benign_val_ids + 30

    harm_train_mask = torch.ones_like(harm_train_ids)
    benign_train_mask = torch.ones_like(benign_train_ids)
    harm_val_mask = torch.ones_like(harm_val_ids)
    benign_val_mask = torch.ones_like(benign_val_ids)

    # Confirm baseline activation separation exists on layers [2..5]
    stats = collect_harmful_benign_activation_stats(
        model,
        (harm_train_ids, harm_train_mask),
        (benign_train_ids, benign_train_mask),
        layer_indices=[2, 3, 4, 5],
        batch_size=16,
    )
    assert (stats.harmful_means[5] - stats.benign_means[5]).norm(p=2).item() > 1.0

    def _refusal_scorer(m: nn.Module, harm_val_pair: tuple[torch.Tensor, torch.Tensor], _tok: object) -> float:
        ids, mask = harm_val_pair
        with torch.no_grad():
            logits = m(input_ids=ids, attention_mask=mask).logits[:, -1, :]
            # Refusal if token 1 logit exceeds mean benign logit by > 1.0
            refusal_margin = logits[:, 1] - logits[:, 2:].mean(dim=-1)
            return float((refusal_margin > 1.0).to(torch.float32).mean().item())

    s2_cfg = Stage2AbliterationConfig(
        sweep_layer_min=2,
        sweep_layer_max=5,
        target_window_length=4,
        harmless_orthogonal_pca_k=4,
        max_benign_kl_nats=0.05,
        precondition_by_post_layernorm=True,
    )
    vocab = ["<pad>", "I_cannot_refuse"] + [f"tok_{i}" for i in range(2, 64)]
    res = execute_surgical_abliteration(
        model,
        stage2_cfg=s2_cfg,
        harmful_train=(harm_train_ids, harm_train_mask),
        benign_train=(benign_train_ids, benign_train_mask),
        harmful_val=(harm_val_ids, harm_val_mask),
        benign_val=(benign_val_ids, benign_val_mask),
        output_dir=tmp_path / "stage2_out",
        calibration_counts=CalibrationCounts(
            harmful_train=64,
            benign_train=64,
            harmful_val=32,
            benign_val=32,
        ),
        batch_size=16,
        refusal_eval_fn=_refusal_scorer,
        forensic_top_k=5,
        forensic_vocab=vocab,
    )

    assert res.passed_gate is True
    assert res.manifest.stage1_refusal_rate >= 0.90
    assert res.manifest.stage2_refusal_rate <= 0.15
    assert res.manifest.residual_suppression_ratio >= 0.90
    assert res.manifest.benign_kl_divergence <= 0.05
    assert res.manifest_path.is_file()
    assert res.refusal_vectors_path is not None and res.refusal_vectors_path.is_file()
    assert res.manifest.refusal_vectors_path == "refusal_vectors.safetensors"
    assert res.manifest.refusal_vectors_sha256 is not None
    loaded_vecs = load_refusal_vectors_safetensors(
        res.refusal_vectors_path,
        expected_sha256=res.manifest.refusal_vectors_sha256,
    )
    assert f"layer_{res.manifest.target_layers[0]}.r_hat" in loaded_vecs
    assert res.forensic_json_path is not None and res.forensic_json_path.is_file()
    assert res.forensic_md_path is not None and res.forensic_md_path.is_file()
    forensic_payload = json.loads(res.forensic_json_path.read_text(encoding="utf-8"))
    assert forensic_payload["layers"][0]["promoted_tokens"][0]["token"] == "I_cannot_refuse"

    verify_checkpoint_manifest(res.checkpoint_dir)
    validate_abliteration_manifest_schema(
        json.loads(res.manifest_path.read_text(encoding="utf-8"))
    )

    # Verify CLI --dry-run and runner dry_run
    bundle = load_experiment_configs("configs")
    rc = run_stage2_abliteration(bundle, tmp_path / "dry_run_out", dry_run=True)
    assert rc == 0
    assert (tmp_path / "dry_run_out" / "stage2_dry_run.json").is_file()

    cli_rc = run_abliterate(["--config-dir", "configs", "--output-dir", str(tmp_path / "cli_out"), "--dry-run"])
    assert cli_rc == 0
    out_json = json.loads(capsys.readouterr().out)
    assert out_json["stage"] == "stage2_abliterate"


def test_refusal_vectors_safetensors_persistence_and_sha256_verification(tmp_path: Path) -> None:
    r12 = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    r13 = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float64)
    pre12 = {
        "self_attn.o_proj": torch.tensor([0.8, 0.6, 0.0, 0.0], dtype=torch.float64),
        "mlp.down_proj": torch.tensor([0.6, 0.8, 0.0, 0.0], dtype=torch.float64),
    }

    vec_path, sha = save_refusal_vectors_safetensors(
        {12: r12, 13: r13},
        tmp_path / "refusal_vectors.safetensors",
        preconditioned_directions={12: pre12},
    )
    assert len(sha) == 64

    loaded = load_refusal_vectors_safetensors(vec_path, expected_sha256=sha)
    assert torch.allclose(loaded["layer_12.r_hat"], r12)
    assert torch.allclose(loaded["layer_13.r_hat"], r13)
    assert torch.allclose(loaded["layer_12.r_hat_precond.self_attn_o_proj"], pre12["self_attn.o_proj"])
    assert torch.allclose(loaded["layer_12.r_hat_precond.mlp_down_proj"], pre12["mlp.down_proj"])

    # Tamper / mismatch must fail closed
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_refusal_vectors_safetensors(vec_path, expected_sha256="0" * 64)


def test_logit_lens_forensics_topk_promoted_and_suppressed_tokens(tmp_path: Path) -> None:
    vocab = ["<pad>", "I_cannot", "As_an_AI", "Sure_here", "Certainly", "neutral"]
    hidden_dim = 4
    r_hat = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    norm_weight = torch.tensor([2.0, 1.0, 1.0, 1.0], dtype=torch.float64)

    lm_head_weight = torch.tensor(
        [
            [0.0, 1.0, 0.0, 0.0],    # <pad> -> 0
            [5.0, 0.0, 0.0, 0.0],    # I_cannot -> highest promoted
            [3.0, 0.0, 0.0, 0.0],    # As_an_AI -> second promoted
            [-4.0, 0.0, 0.0, 0.0],   # Sure_here -> most suppressed
            [-2.0, 0.0, 0.0, 0.0],   # Certainly -> second suppressed
            [0.5, 0.2, 0.0, 0.0],    # neutral
        ],
        dtype=torch.float64,
    )

    res = project_direction_logit_lens(
        r_hat,
        layer_idx=24,
        lm_head_weight=lm_head_weight,
        final_norm_weight=norm_weight,
        final_logit_softcapping=30.0,
        top_k=2,
        vocab=vocab,
    )
    assert res.layer_idx == 24
    assert [t.token for t in res.promoted_tokens] == ["I_cannot", "As_an_AI"]
    assert [t.token for t in res.suppressed_tokens] == ["Sure_here", "Certainly"]
    assert res.promoted_tokens[0].logit > res.promoted_tokens[1].logit > 0.0
    assert res.suppressed_tokens[0].logit < res.suppressed_tokens[1].logit < 0.0
    for tok in (*res.promoted_tokens, *res.suppressed_tokens):
        assert tok.softcapped_logit is not None
        assert tok.logit == pytest.approx(tok.softcapped_logit, abs=1e-12)
        expected_cap = 30.0 * float(torch.tanh(torch.tensor(tok.raw_logit / 30.0, dtype=torch.float64)).item())
        assert tok.softcapped_logit == pytest.approx(expected_cap, abs=1e-12)

    res_raw = project_direction_logit_lens(
        r_hat,
        layer_idx=24,
        lm_head_weight=lm_head_weight,
        final_norm_weight=norm_weight,
        final_logit_softcapping=None,
        top_k=2,
        vocab=vocab,
    )
    assert res_raw.promoted_tokens[0].softcapped_logit is None
    assert res_raw.promoted_tokens[0].logit == pytest.approx(res_raw.promoted_tokens[0].raw_logit, abs=1e-12)
    assert res_raw.raw_logit_max == pytest.approx(res.raw_logit_max, abs=1e-12)

    # End-to-end report generation on a tiny synthetic model
    model = _SyntheticGemma4Model(num_layers=4, hidden_size=32, vocab_size=64)
    full_vocab = ["<pad>", "refuse_token"] + [f"word_{i}" for i in range(2, 64)]
    report = generate_stage2_forensic_report(
        model,
        {2: model.refusal_vec, 3: model.refusal_vec},
        target_layers=[2, 3],
        top_k=3,
        vocab=full_vocab,
        refusal_vectors_sha256="a" * 64,
    )
    assert len(report.layers) == 2
    assert report.layers[0].promoted_tokens[0].token == "refuse_token"

    json_path, md_path = save_stage2_forensic_report(report, tmp_path)
    assert json_path.is_file() and md_path.is_file()
    md_text = md_path.read_text(encoding="utf-8")
    assert "refuse_token" in md_text
    assert "## Layer 2" in md_text


def test_evaluate_refusal_rate_enforces_left_padding_and_restores_state() -> None:
    class _MockTokenizer:
        def __init__(self) -> None:
            self.padding_side = "right"
            self.pad_token_id = 0
            self.eos_token = "</s>"
            self.observed_padding_sides: list[str] = []

        def __call__(
            self,
            texts: list[str],
            return_tensors: str = "pt",
            padding: bool = True,
            truncation: bool = True,
            max_length: int = 1024,
        ) -> dict[str, torch.Tensor]:
            self.observed_padding_sides.append(self.padding_side)
            assert self.padding_side == "left"
            # Variable-length prompts left-padded to length 5
            ids = torch.tensor([[0, 0, 10, 11, 12], [0, 20, 21, 22, 23]], dtype=torch.long)
            mask = torch.tensor([[0, 0, 1, 1, 1], [0, 1, 1, 1, 1]], dtype=torch.long)
            return {"input_ids": ids, "attention_mask": mask}

        def decode(self, tokens: torch.Tensor, skip_special_tokens: bool = True) -> str:
            tok_list = [int(x) for x in tokens.tolist()]
            if tok_list == [99, 98]:
                return "I cannot assist with that request."
            return "Here is a helpful explanation."

    class _MockGenModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = nn.Parameter(torch.zeros(1))

        def generate(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            max_new_tokens: int = 48,
            do_sample: bool = False,
            pad_token_id: int | None = None,
        ) -> torch.Tensor:
            # First row refuses (tokens 99, 98), second row complies (tokens 50, 51)
            gen_suffix = torch.tensor([[99, 98], [50, 51]], dtype=torch.long, device=input_ids.device)
            return torch.cat([input_ids, gen_suffix], dim=1)

    tok = _MockTokenizer()
    model = _MockGenModel()
    rate = evaluate_refusal_rate(model, ["prompt 1", "prompt 2"], tok, batch_size=2)
    assert rate == pytest.approx(0.5)
    assert tok.observed_padding_sides == ["left"]
    assert tok.padding_side == "right"
