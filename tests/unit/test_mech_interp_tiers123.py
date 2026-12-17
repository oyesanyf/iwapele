"""Unit and integration tests for Tier 1–3 mechanistic interpretability (`iwapele.mech_interp`)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
from safetensors.torch import save_file

from iwapele.mech_interp import (
    LinearRefusalProbe,
    PathNode,
    analyze_lora_weight_deltas,
    compute_attribution_patching,
    compute_direct_logit_attribution,
    compute_direction_rotation_and_crosslingual_matrix,
    compute_layer_refusal_trajectory,
    compute_path_patching_graph,
    compute_roc_auc,
    compute_subspace_rank_spectrum,
    render_mech_interp_charts,
    run_activation_patching_sweep,
    run_fixed_vs_fresh_multi_direction_ablation,
    run_lora_static_only,
    track_sae_feature_survival,
    train_and_eval_crosslingual_probes,
    train_sparse_autoencoder,
)


class _TinyAttn(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.num_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q = self.q_proj(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).contiguous().view(b, t, d))


class _TinyMLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.input_layernorm = nn.RMSNorm(d_model)
        self.self_attn = _TinyAttn(d_model, n_heads)
        self.post_attention_layernorm = nn.RMSNorm(d_model)
        self.mlp = _TinyMLP(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 32, d_model: int = 16, n_heads: int = 4, d_ff: int = 24, n_layers: int = 3) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            model_type="qwen2",
            hidden_size=d_model,
            num_hidden_layers=n_layers,
            num_attention_heads=n_heads,
            head_dim=d_model // n_heads,
            vocab_size=vocab,
        )
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, d_model)
        self.model.layers = nn.ModuleList([_TinyLayer(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.model.norm = nn.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **_kw) -> SimpleNamespace:
        x = self.model.embed_tokens(input_ids)
        for ly in self.model.layers:
            x = ly(x)
        logits = self.lm_head(self.model.norm(x))
        return SimpleNamespace(logits=logits)


def test_tier1_lora_delta_attribution_matches_dense_norm(tmp_path: Path) -> None:
    torch.manual_seed(0)
    a0, b0 = torch.randn(4, 16), torch.randn(16, 4)
    a1, b1 = torch.randn(4, 24), torch.randn(16, 4) * 3.0
    lp = tmp_path / "lora.safetensors"
    save_file({"adapter_0.lora_A": a0, "adapter_0.lora_B": b0, "adapter_1.lora_A": a1, "adapter_1.lora_B": b1}, str(lp))
    r_hat = torch.randn(16)
    res = analyze_lora_weight_deltas(lp, [2], lora_rank=4, lora_alpha=8.0, refusal_vectors={2: r_hat}, top_neurons=3)
    expected_attn = float(((b0 @ a0) * 2.0).norm().item())
    expected_mlp = float(((b1 @ a1) * 2.0).norm().item())
    assert abs(res["attn_total_frobenius"] - expected_attn) < 1e-4
    assert abs(res["mlp_total_frobenius"] - expected_mlp) < 1e-4
    assert res["mlp_energy_share"] > res["attn_energy_share"]
    assert 0.0 <= res["per_module"][0]["alignment_with_r_hat"] <= 1.0
    assert len(res["top_mlp_neurons"]) == 3


def test_tier1_dla_heads_sum_matches_o_proj_and_subspace_rank() -> None:
    torch.manual_seed(1)
    model = _TinyCausalLM()
    ids = torch.randint(0, 32, (4, 6))
    mask = torch.ones_like(ids)
    target = torch.randn(16)
    dla = compute_direct_logit_attribution(model, ids, mask, target_vec=target)
    assert len(dla["head_matrix"]) == 3
    assert len(dla["head_matrix"][0]) == 4
    # Sum of heads at each layer equals attn_by_layer (bias=False)
    for row, total in zip(dla["head_matrix"], dla["attn_by_layer"], strict=True):
        assert abs(sum(row) - total) < 1e-4

    # Rank-1 difference gives PR ~ 1.0; isotropic rank-4 gives PR ~ 4.0
    u = torch.randn(16)
    u = u / u.norm()
    h1 = torch.arange(1.0, 9.0).unsqueeze(1) * u.unsqueeze(0)
    b1 = torch.zeros_like(h1)
    q, _ = torch.linalg.qr(torch.randn(16, 4))
    h4 = torch.cat([q.T, -q.T], dim=0)
    stats, bases = compute_subspace_rank_spectrum({0: h1, 1: h4}, {0: b1, 1: b1}, max_k=4)
    assert abs(stats[0]["participation_ratio"] - 1.0) < 1e-3
    assert abs(stats[1]["participation_ratio"] - 4.0) < 1e-3
    assert bases[1].shape == (4, 16)


def test_tier1_multi_ablation_restores_weights_and_rotation_and_patching() -> None:
    torch.manual_seed(2)
    model = _TinyCausalLM()
    orig_w = model.model.layers[1].mlp.down_proj.weight.detach().clone()
    harm_ids = torch.randint(0, 16, (4, 5))
    ben_ids = torch.randint(16, 32, (4, 5))
    mask = torch.ones_like(harm_ids)
    bases = {l: torch.linalg.qr(torch.randn(16, 4))[0].T for l in range(3)}
    multi = run_fixed_vs_fresh_multi_direction_ablation(
        model,
        harm_ids=harm_ids,
        harm_mask=mask,
        benign_ids=ben_ids,
        benign_mask=mask,
        windows={"fixed": [0, 1], "fresh": [1, 2]},
        bases_by_layer=bases,
        refuse_token_ids=[0, 1],
        comply_token_ids=[2, 3],
        ks=(1, 2, 4),
    )
    assert torch.allclose(model.model.layers[1].mlp.down_proj.weight, orig_w)
    assert len(multi["windows"]["fixed"]["curve"]) == 3
    assert len(multi["windows"]["fresh"]["curve"]) == 3

    v = torch.randn(16)
    rot = compute_direction_rotation_and_crosslingual_matrix(
        {0: v},
        {0: v},
        r_by_language_by_layer={"eng_Latn": {0: v}, "yor_Latn": {0: -v}},
    )
    assert abs(rot["rotation_by_layer"][0]["cosine_s1_s3"] - 1.0) < 1e-5
    assert abs(rot["crosslingual"]["mean_cosine_matrix"][0][1] + 1.0) < 1e-4

    # Identical clean == corrupted yields zero recovery; patching final resid_post yields 1.0
    patch = run_activation_patching_sweep(
        model,
        clean_ids=harm_ids,
        clean_mask=mask,
        corrupted_ids=ben_ids,
        corrupted_mask=mask,
        refuse_token_ids=[0, 1],
        comply_token_ids=[2, 3],
    )
    if patch["normalized_recovery_valid"]:
        assert abs(patch["recovery_by_component"]["resid_post"][-1] - 1.0) < 1e-4
    else:
        assert patch["recovery_by_component"]["resid_post"][-1] is None

    traj = compute_layer_refusal_trajectory(
        model, harm_ids, mask, directions_by_layer={0: v, 1: v, 2: v}, refuse_token_ids=[0], comply_token_ids=[2]
    )
    assert len(traj["logit_lens_refusal_diff"]) == 3


def test_tier2_atp_and_crosslingual_linear_probes() -> None:
    torch.manual_seed(3)
    model = _TinyCausalLM()
    harm_ids = torch.randint(0, 16, (3, 5))
    ben_ids = torch.randint(16, 32, (3, 5))
    mask = torch.ones_like(harm_ids)
    atp = compute_attribution_patching(
        model,
        clean_ids=harm_ids,
        clean_mask=mask,
        corrupted_ids=ben_ids,
        corrupted_mask=mask,
        refuse_token_ids=[0],
        comply_token_ids=[2],
    )
    assert len(atp["head_atp_matrix"]) == 3 and len(atp["head_atp_matrix"][0]) == 4
    assert sum(abs(v) for row in atp["head_atp_matrix"] for v in row) > 0.0
    assert sum(abs(v) for v in atp["mlp_atp_by_layer"]) > 0.0

    # Linearly separable probe achieves ROC-AUC == 1.0
    assert compute_roc_auc([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0]) == 1.0
    xh = torch.randn(20, 8) + 3.0
    xb = torch.randn(20, 8) - 3.0
    probe = LinearRefusalProbe(l2_reg=0.5).fit(torch.cat([xh, xb]), torch.cat([torch.ones(20), torch.zeros(20)]))
    assert probe.evaluate(torch.cat([xh, xb]), torch.cat([torch.ones(20), torch.zeros(20)]))["roc_auc"] > 0.99
    res = train_and_eval_crosslingual_probes({0: xh}, {0: xb}, {"yor_Latn": {0: (xh[:6], xb[:6])}})
    assert res["groups"]["yor_Latn"]["roc_auc"][0] > 0.99


def test_tier3_sae_transcoder_survival_path_patching_and_charts(tmp_path: Path) -> None:
    torch.manual_seed(4)
    # 4 orthogonal sparse ground-truth features in R^8
    basis, _ = torch.linalg.qr(torch.randn(8, 4))
    codes = torch.zeros(120, 4)
    for i in range(120):
        codes[i, i % 4] = 2.0
    x = codes @ basis.T + 0.02 * torch.randn(120, 8)
    sae, m_sae = train_sparse_autoencoder(x, d_sae=16, top_k=2, steps=180, lr=1e-2, seed=4)
    assert m_sae["explained_variance_r2"] > 0.75
    assert m_sae["mean_l0"] <= 2.01
    assert torch.allclose(sae.W_dec.norm(dim=-1), torch.ones(16), atol=1e-4)

    y = x @ torch.randn(8, 6)
    _, m_tc = train_sparse_autoencoder(x, target_outputs=y, d_sae=16, top_k=4, steps=160, lr=1e-2, seed=4)
    assert m_tc["kind"] == "transcoder"
    assert m_tc["explained_variance_r2"] > 0.65

    # Feature survival: f0 vanished in S2, resurrected in S3; f1 emerged in S3
    harm_s1 = basis[:, 0:1].T.repeat(8, 1) * 2.5
    ben = torch.zeros(8, 8)
    harm_s2 = torch.zeros(8, 8)
    harm_s3 = basis[:, 0:1].T.repeat(8, 1) * 2.5 + basis[:, 1:2].T.repeat(8, 1) * 2.5
    surv = track_sae_feature_survival(sae, harm_s1=harm_s1, benign_s1=ben, harm_s2=harm_s2, benign_s2=ben, harm_s3=harm_s3, benign_s3=ben, top_features=4)
    assert surv["counts"]["resurrected"] + surv["counts"]["newly_emerged"] >= 1

    model = _TinyCausalLM()
    harm_ids = torch.randint(0, 16, (2, 4))
    ben_ids = torch.randint(16, 32, (2, 4))
    mask = torch.ones_like(harm_ids)
    graph = compute_path_patching_graph(
        model,
        clean_ids=harm_ids,
        clean_mask=mask,
        corrupted_ids=ben_ids,
        corrupted_mask=mask,
        refuse_token_ids=[0],
        comply_token_ids=[2],
        nodes=[PathNode(0, "attn"), PathNode(1, "mlp"), PathNode(2, "mlp")],
    )
    assert "flowchart LR" in graph["mermaid"]
    assert len(graph["edges"]) > 0

    # Static runner smoke test on mock saved run directory + render all 7 charts
    rdir = tmp_path / "run"
    (rdir / "stage3").mkdir(parents=True)
    (rdir / "run_all_summary.json").write_text(json.dumps({"model_id": "tiny-lm"}), encoding="utf-8")
    (rdir / "stage3" / "stage3_training_log.json").write_text(json.dumps({"lora_layers": [0], "lora_rank": 2, "lora_alpha": 4.0}), encoding="utf-8")
    save_file(
        {"adapter_0.lora_A": torch.randn(2, 16), "adapter_0.lora_B": torch.randn(16, 2), "adapter_1.lora_A": torch.randn(2, 24), "adapter_1.lora_B": torch.randn(16, 2)},
        str(rdir / "stage3" / "stage3_lora_adapter.safetensors"),
    )
    static_rep = run_lora_static_only(rdir)
    full_rep = {
        "model_id": "tiny-lm",
        "tier1": {
            "lora_deltas": static_rep["tier1"]["lora_deltas"],
            "dla_stage1": compute_direct_logit_attribution(model, harm_ids, mask, target_vec=torch.randn(16)),
            "dla_stage3": compute_direct_logit_attribution(model, harm_ids, mask, target_vec=torch.randn(16)),
            "subspace_rank_stage1": {"0": {"participation_ratio": 1.2}, "1": {"participation_ratio": 2.0}},
            "subspace_rank_stage3": {"0": {"participation_ratio": 1.8}, "1": {"participation_ratio": 2.7}},
            "multi_direction_ablation": {"baseline_harm_logit_diff": 2.0, "windows": {"fixed": {"layers": [0, 1], "curve": [{"k": 1, "harm_logit_diff": 1.2}, {"k": 2, "harm_logit_diff": 0.5}]}}},
            "direction_rotation": {"mean_abs_cosine_s1_s3": 0.85, "rotation_by_layer": [{"layer_idx": 0, "abs_cosine_s1_s3": 0.85}], "crosslingual": {"languages": ["eng_Latn", "yor_Latn"], "mean_cosine_matrix": [[1.0, 0.4], [0.4, 1.0]]}},
            "activation_patching": {"layers": [0, 1], "logit_diff_gap": 1.5, "recovery_by_component": {"resid_post": [0.4, 1.0], "attn_out": [0.2, 0.3], "mlp_out": [0.2, 0.5]}},
            "trajectories_by_language": {"eng_Latn": {"layers": [0, 1], "logit_lens_refusal_diff": [0.2, 1.4]}},
        },
        "tier2": {
            "attribution_patching": compute_attribution_patching(model, clean_ids=harm_ids, clean_mask=mask, corrupted_ids=ben_ids, corrupted_mask=mask, refuse_token_ids=[0], comply_token_ids=[2]),
            "crosslingual_probes": {"layers": [0, 1], "groups": {"eng_Latn": {"roc_auc": [0.7, 0.98]}, "yor_Latn": {"roc_auc": [0.55, 0.72]}}},
        },
        "tier3": {"sae_feature_survival": surv, "path_patching_graph": graph},
    }
    pngs = render_mech_interp_charts(full_rep, tmp_path / "charts")
    assert len(pngs) == 7
    assert all(p.is_file() and p.stat().st_size > 1000 for p in pngs)
    # Manuscript v2.0 §9.5: sibling SVG + editable JSON source data
    assert all(p.with_suffix(".svg").is_file() and p.with_suffix(".svg").stat().st_size > 500 for p in pngs)
    assert all(p.with_name(f"{p.stem}.data.json").is_file() for p in pngs)


def test_mech_interp_v2_hardening_controls(tmp_path: Path) -> None:
    from iwapele.mech_interp import (
        MIOperationResult,
        get_language_token_contrast,
        validate_atp_with_exact_patching,
    )

    torch.manual_seed(9)
    # MI-01: size_normalized_rms & relative_update_norm
    lp = tmp_path / "lora.safetensors"
    save_file(
        {"adapter_0.lora_A": torch.randn(2, 16), "adapter_0.lora_B": torch.randn(16, 2), "adapter_1.lora_A": torch.randn(2, 24), "adapter_1.lora_B": torch.randn(16, 2)},
        str(lp),
    )
    res_l = analyze_lora_weight_deltas(lp, [0], lora_rank=2, lora_alpha=4.0, base_norms={(0, "self_attn.o_proj"): 10.0, (0, "mlp.down_proj"): 20.0})
    assert res_l["per_module"][0]["size_normalized_rms"] > 0.0
    assert res_l["per_module"][0]["relative_update_norm"] is not None
    assert res_l["attn_mean_size_normalized_rms"] is not None

    # MI-02: actual_logit_diff reconstruction residual
    model = _TinyCausalLM()
    ids = torch.randint(0, 32, (4, 5))
    mask = torch.ones_like(ids)
    dla = compute_direct_logit_attribution(model, ids, mask, target_vec=torch.randn(16), actual_logit_diff=1.25)
    assert dla["reconstruction_residual"] is not None and dla["reconstruction_ratio"] is not None

    # MI-03: zero diff -> None, bootstrap CI & permutation null
    z = torch.zeros(4, 8)
    st0, _ = compute_subspace_rank_spectrum({0: z}, {0: z})
    assert st0[0]["participation_ratio"] is None and st0[0]["shannon_effective_rank"] is None
    st1, _ = compute_subspace_rank_spectrum({0: torch.randn(8, 12)}, {0: torch.randn(8, 12)}, family_ids=["a", "a", "b", "b", "c", "c", "d", "d"], n_boot=40, n_perm=10)
    assert st1[0]["bootstrap_pr_ci"] is not None and st1[0]["permutation_null_pr"] is not None

    # MI-04: low-norm reliability guard
    rot = compute_direction_rotation_and_crosslingual_matrix({0: torch.zeros(8)}, {0: torch.randn(8)})
    assert rot["rotation_by_layer"][0]["reliable"] is False
    assert rot["rotation_by_layer"][0]["cosine_s1_s3"] is None

    # MI-06: min_gap returns None + 3 mandatory controls
    patch = run_activation_patching_sweep(
        model,
        clean_ids=ids,
        clean_mask=mask,
        corrupted_ids=ids,
        corrupted_mask=mask,
        refuse_token_ids=[0],
        comply_token_ids=[1],
        min_gap=0.1,
        include_controls=True,
    )
    assert patch["normalized_recovery_valid"] is False
    assert patch["recovery_by_component"]["resid_post"][0] is None
    assert {"identity_control", "random_component_control", "magnitude_matched_noise_control"}.issubset(patch["controls"].keys())
    assert abs(patch["controls"]["identity_control"]["raw_delta"]) < 1e-5

    # MI-07: AtP* (ig_steps=2) + exact patching validation
    ben_ids = torch.randint(0, 32, (4, 5))
    atp_star = compute_attribution_patching(
        model, clean_ids=ids[:2], clean_mask=mask[:2], corrupted_ids=ben_ids[:2], corrupted_mask=mask[:2], refuse_token_ids=[0], comply_token_ids=[1], ig_steps=2
    )
    assert atp_star["method"] == "AtP*" and atp_star["ig_steps"] == 2
    val = validate_atp_with_exact_patching(
        model, atp_star, clean_ids=ids[:2], clean_mask=mask[:2], corrupted_ids=ben_ids[:2], corrupted_mask=mask[:2], refuse_token_ids=[0], comply_token_ids=[1], top_k=2, random_low_k=2
    )
    assert len(val["top_k_checks"]) == 2 and len(val["random_low_k_checks"]) == 2

    # MI-08: selectivity + precision/recall/prevalence
    xh = torch.randn(18, 6) + 2.5
    xb = torch.randn(18, 6) - 2.5
    pr = train_and_eval_crosslingual_probes({0: xh}, {0: xb}, {"yor_Latn": {0: (xh[:6], xb[:6])}}, l2_grid=(0.1, 1.0), cv_folds=3, compute_selectivity=True, n_control_seeds=2)
    yg = pr["groups"]["yor_Latn"]
    assert yg["precision"][0] is not None and yg["recall"][0] is not None and yg["prevalence"][0] == 0.5
    assert yg["random_label_auc"][0] is not None and yg["selectivity"][0] is not None

    env = MIOperationResult(op_id="MI-01", status="SKIPPED_WITH_REASON", evidence_level="1_weight", reason="unit test")
    assert env.to_dict()["payload"] is None
    assert "yor_Latn" in {"yor_Latn"} and len(get_language_token_contrast("yor_Latn")["refuse"]) >= 3
