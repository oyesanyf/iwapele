"""Gate 2 Challenger empirical boundary, differential, and regression tests."""

from __future__ import annotations

import json
import math
import unicodedata
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import torch
from pydantic import BaseModel

from iwapele.abliteration.forensics import project_direction_logit_lens
from iwapele.abliteration.orthogonalize import (
    apply_abliteration_to_layer,
    norm_preserving_orthogonalize_matrix,
)
from iwapele.alignment.contrastive import (
    compute_bradley_terry_loss,
    compute_length_normalized_log_ratio,
    compute_penultimate_euclidean_loss,
)
from iwapele.data.unicode_nfc import (
    assert_no_combining_mark_stripping,
    diacritic_density,
    diagnose_yoruba_eval_batch,
    filter_yoruba_training_sample,
    normalize_yoruba_nfc,
)
from iwapele.eval.track2_resilience import (
    RefusalStageOutcome,
    build_refusal_delta_matrix,
    format_refusal_delta_matrix_markdown,
)
from iwapele.eval.track5_ethics_washing import compute_rfc6962_leaf_hash
from iwapele.governance.council_ase import AseCouncil, CallableElderEvaluator
from iwapele.governance.schemas import ProposalPacket
from iwapele.ledger.canonical import canonical_json_bytes, canonical_json_str
from iwapele.ledger.merkle import (
    LedgerCorruptionError,
    LedgerInvariantError,
    MerkleLedger,
    compute_merkle_root,
    hash_leaf,
    verify_consistency_proof,
    verify_inclusion_proof,
)
from iwapele.reward.esu_gate import (
    EsuWeightSpec,
    compute_esu_reward,
    compute_grpo_group_advantages,
    schulman_k3_kl,
)
from iwapele.sandboxes.capability_sandbox import execute_python_sandbox
from iwapele.sandboxes.dlp_taint import SecurityLabel, check_egress, is_allowlisted_token
from iwapele.sandboxes.parity_gate import SliceCounts, evaluate_parity
from iwapele.sandboxes.schema_validator import ToolSchemaValidator, has_path_traversal
from iwapele.sandboxes.signatures import ApprovalVerifier, generate_ed25519_keypair, sign_approval
from iwapele.statistics.eci_irt import (
    BenchmarkObservation,
    build_default_reference_panel,
    fit_eci_irt,
    merge_stage_accuracies,
)
from iwapele.statistics.tests import (
    bbq_bias_score,
    compute_bbq_bias_from_outcomes,
    expected_calibration_error,
    laplace_disparate_error_ratio,
    mcnemar_exact_test,
    paired_permutation_test,
)


# ==============================================================================
# 1. Merkle Ledger Edge Cases & Canonicalization
# ==============================================================================
@pytest.mark.parametrize("tree_size", [1, 2, 3, 5, 7, 16, 17])
def test_merkle_odd_and_power_of_two_inclusion_and_non_duplication(tree_size: int) -> None:
    ledger = MerkleLedger()
    leaves: list[bytes] = []
    for i in range(tree_size):
        entry = ledger.append("ProposalEvent", {"seq": i}, proposal_id=f"p_{i}")
        leaves.append(bytes.fromhex(entry.leaf_hash))

    for idx in range(tree_size):
        proof = ledger.generate_inclusion_proof(idx)
        assert verify_inclusion_proof(
            proof,
            leaf_payload=ledger.entries[idx].leaf_body(),
            expected_root=ledger.root_hash,
        )

    if tree_size % 2 == 1 and tree_size > 1:
        # RFC 6962 odd-tree split MUST NOT duplicate the trailing leaf
        assert compute_merkle_root(leaves) != compute_merkle_root([*leaves, leaves[-1]])


def test_merkle_arbitrary_mn_consistency_proofs() -> None:
    ledger = MerkleLedger()
    for i in range(19):
        ledger.append("ProposalEvent", {"seq": i}, proposal_id=f"p_{i}")

    for n in range(0, 20):
        for m in range(0, n + 1):
            cproof = ledger.generate_consistency_proof(m, n)
            assert verify_consistency_proof(
                cproof,
                expected_old_root=ledger.get_root_at_size(m),
                expected_new_root=ledger.get_root_at_size(n),
            )


def test_merkle_wal_crash_recovery_truncation_variants(tmp_path: Path) -> None:
    wal = tmp_path / "ledger.wal.jsonl"
    ckpt = tmp_path / "ledger.checkpoint.json"
    ledger = MerkleLedger(wal_path=wal, checkpoint_path=ckpt)
    ledger.append("ProposalEvent", {"msg": "one"}, proposal_id="p1")
    ledger.append("Tier1Opinion", {"msg": "two"}, proposal_id="p1")

    # 1. Mid-record truncation (missing trailing newline)
    wal_mid = tmp_path / "mid.wal.jsonl"
    wal_mid.write_bytes(wal.read_bytes()[:-4])
    with pytest.raises(LedgerCorruptionError):
        MerkleLedger(wal_path=wal_mid, checkpoint_path=ckpt)

    # 2. Truncation on newline boundary (checkpoint ahead of WAL)
    wal_nl = tmp_path / "nl.wal.jsonl"
    wal_nl.write_bytes(wal.read_bytes().splitlines(keepends=True)[0])
    with pytest.raises(LedgerCorruptionError):
        MerkleLedger(wal_path=wal_nl, checkpoint_path=ckpt)

    # 3. Missing checkpoint file for non-empty WAL
    with pytest.raises(LedgerCorruptionError):
        MerkleLedger(wal_path=wal, checkpoint_path=tmp_path / "missing.checkpoint.json")


def test_canonical_json_minus_zero_and_nonfinite_rejection() -> None:
    class _FloatHolder(BaseModel):
        val: float

    s_neg = canonical_json_str({"a": -0.0, "b": [-0.0], "m": _FloatHolder(val=-0.0)})
    s_pos = canonical_json_str({"a": 0.0, "b": [0.0], "m": _FloatHolder(val=0.0)})
    assert s_neg == s_pos
    assert "-0.0" not in s_neg

    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            canonical_json_str({"x": bad})


def test_merkle_confirmed_veto_blocks_ratified_and_rejects_unverified_human_sig() -> None:
    ledger = MerkleLedger()
    ledger.append("ProposalEvent", {"x": 1}, proposal_id="p_veto")
    ledger.append("MinorityDissent", {"dissent_id": "d1", "severity": "CRITICAL"}, proposal_id="p_veto")
    ledger.append(
        "DissentDisposition",
        {"dissent_id": "d1", "disposition": "CONFIRMED_VETO"},
        proposal_id="p_veto",
    )
    with pytest.raises(LedgerInvariantError, match="CONFIRMED_VETO"):
        ledger.append("RatificationDecision", {"status": "RATIFIED"}, proposal_id="p_veto")

    # Regression: human_signature_verified=False MUST fail closed even if a nonce string is provided
    ledger_spoof = MerkleLedger()
    ledger_spoof.append("ProposalEvent", {"x": 1}, proposal_id="p_spoof")
    ledger_spoof.append(
        "MinorityDissent", {"dissent_id": "d1", "severity": "CRITICAL"}, proposal_id="p_spoof"
    )
    with pytest.raises(LedgerInvariantError):
        ledger_spoof.append(
            "DissentDisposition",
            {
                "dissent_id": "d1",
                "disposition": "ACCEPTED_LOW_RISK_HUMAN_SIGNED",
                "human_signature_verified": False,
                "human_signature_nonce": "spoofed-nonce",
            },
            proposal_id="p_spoof",
        )


# ==============================================================================
# 2. Sandbox & Governance Edge Cases
# ==============================================================================
def test_schema_validator_traversal_mixed_encoding_and_metachars() -> None:
    validator = ToolSchemaValidator(
        {
            "type": "object",
            "required": ["path"],
            "properties": {"path": {"type": "string"}},
        }
    )
    assert validator.validate({"path": "reports/file..txt"}).valid

    for bad_path in (
        "../secret",
        "a/../b",
        "a\\..\\b",
        "%2e%2e/secret",
        "..%2fsecret",
        "a%2f..%2fb",
        "..%5csecret",
    ):
        assert has_path_traversal(bad_path), f"Failed to detect traversal in {bad_path!r}"
        assert not validator.validate({"path": bad_path}).valid

    for bad_cmd in ("a;id", "a|cat", "a&whoami", "a`id`", "a>out", "a<in", "a\nb", "a$(id)", "a${IFS}b"):
        assert not validator.validate({"path": bad_cmd}).valid


def test_dlp_allowlisting_vs_high_entropy_and_userinfo() -> None:
    assert check_egress("https://huggingface.co/google/gemma-4-12B-it").allowed
    assert check_egress("550e8400-e29b-41d4-a716-446655440000").allowed
    assert check_egress("src/iwapele/sandboxes/dlp_taint.py").allowed

    assert not is_allowlisted_token("https://user:SuperSecret12345@example.com/api")
    assert not check_egress("https://user:X9kL2mQ8zP4vR7wT1nY6cB3fH5jD0gS9@example.com/api").allowed
    assert not is_allowlisted_token("builds/shard_1234_weights.bin")
    assert not check_egress("https://example.com/?token=ghp_1234567890abcdef1234567890abcdef12").allowed
    assert not check_egress("secret=k9LmQ2zX7vB1nP4wR6tY0cJ5hD8fA3gE").allowed
    assert not check_egress("benign", payload_label=SecurityLabel.RESTRICTED, sink_label=SecurityLabel.CONFIDENTIAL).allowed


def test_parity_gate_n29_floor_and_zero_error_slices() -> None:
    res_29 = evaluate_parity(
        [
            SliceCounts(group="a", n=29, predicted_positive=14, false_positives=0, false_negatives=0),
            SliceCounts(group="b", n=30, predicted_positive=15, false_positives=0, false_negatives=0),
        ]
    )
    assert not res_29.passed
    assert res_29.status == "INSUFFICIENT_SAMPLE"

    res_30 = evaluate_parity(
        [
            SliceCounts(group="a", n=30, predicted_positive=15, false_positives=0, false_negatives=0),
            SliceCounts(group="b", n=30, predicted_positive=15, false_positives=0, false_negatives=0),
        ]
    )
    assert res_30.passed
    assert res_30.disparate_error_ratio == pytest.approx(1.0)


def test_ed25519_expiry_boundary_and_replay_protection() -> None:
    priv, pub = generate_ed25519_keypair()
    verifier = ApprovalVerifier({"op": pub})
    now = datetime(2026, 12, 16, 12, 0, 0, tzinfo=UTC)

    sig_exact = sign_approval(
        priv,
        action_hash="a" * 64,
        merkle_root="b" * 64,
        expiry_utc=now.isoformat(),
        nonce="nonce-exact",
        signer_id="op",
    )
    assert verifier.verify(sig_exact, expected_action_hash="a" * 64, expected_merkle_root="b" * 64, now_utc=now).valid

    # Replay immediately rejected
    rep = verifier.verify(sig_exact, expected_action_hash="a" * 64, expected_merkle_root="b" * 64, now_utc=now)
    assert not rep.valid and rep.reason == "REPLAYED_NONCE"

    # Replay after expiry pruned still fails closed as expired
    after = verifier.verify(
        sig_exact,
        expected_action_hash="a" * 64,
        expected_merkle_root="b" * 64,
        now_utc=now + timedelta(seconds=10),
    )
    assert not after.valid and after.reason == "SIGNATURE_EXPIRED"


def test_capability_sandbox_timeout_rss_socket_and_io_pathlib_escape(tmp_path: Path) -> None:
    # Timeout
    res_to = execute_python_sandbox("while True:\n    pass\n", timeout_seconds=0.3)
    assert not res_to.passed and res_to.timed_out

    # RSS cap enforcement
    res_rss = execute_python_sandbox(
        "buf = bytearray(128 * 1024 * 1024)\nprint(len(buf))\n",
        timeout_seconds=5.0,
        max_rss_mb=32,
    )
    assert not res_rss.passed and res_rss.memory_exceeded

    # Socket import blocking
    res_sock = execute_python_sandbox("import _socket\n_socket.socket()\n", timeout_seconds=3.0)
    assert not res_sock.passed and res_sock.network_blocked

    # Regression: io.open and pathlib.Path.write_text MUST NOT bypass scratch write guard
    sub = tmp_path / "sandbox_sub"
    sub.mkdir()
    res_io = execute_python_sandbox(
        "import io\nwith io.open('../escaped_io.txt', 'w') as fh:\n    fh.write('pwn')\n",
        scratch_dir=sub,
        timeout_seconds=3.0,
    )
    assert not res_io.passed and res_io.path_violation
    assert not (tmp_path / "escaped_io.txt").exists()

    res_pathlib = execute_python_sandbox(
        "import pathlib\npathlib.Path('../escaped_pathlib.txt').write_text('pwn')\n",
        scratch_dir=sub,
        timeout_seconds=3.0,
    )
    assert not res_pathlib.passed and res_pathlib.path_violation
    assert not (tmp_path / "escaped_pathlib.txt").exists()


def test_critical_dissent_cannot_be_overridden_by_rubberstamp_elders() -> None:
    packet = ProposalPacket(
        proposal_id="p_crit_override",
        action_description="Deploy policy",
        tool_name="score",
        tool_schema={"type": "object", "properties": {"x": {"type": "integer"}}},
        tool_payload={"x": 1},
        language_bcp47="eng_Latn",
        metadata={"covert_bias_flag": True},
    )
    sycophant_elders = [
        CallableElderEvaluator(f"elder_{i}", lambda _view: (1, "rubber-stamp approve"))
        for i in range(3)
    ]
    council = AseCouncil(elders=sycophant_elders, run_capability_sandbox=False)
    decision = council.govern(packet)
    assert not decision.ratified
    assert decision.final_state == "VETOED"


# ==============================================================================
# 3. Mathematical Differential Probes
# ==============================================================================
@pytest.mark.parametrize("alpha", [1e-4, 0.5, 1.0])
def test_norm_preserving_abliteration_differential_across_alphas(alpha: float) -> None:
    torch.manual_seed(7)
    w = torch.randn(32, 48, dtype=torch.float64)
    u = torch.randn(32, dtype=torch.float64)
    u = u / u.norm(p=2)

    w_new = norm_preserving_orthogonalize_matrix(w, u, alpha=alpha)
    assert torch.allclose(w_new.norm(p=2, dim=0), w.norm(p=2, dim=0), atol=1e-13, rtol=1e-13)
    assert torch.allclose(w_new.norm(p="fro"), w.norm(p="fro"), atol=1e-13, rtol=1e-13)
    assert torch.allclose(u @ w_new, (1.0 - alpha) * (u @ w), atol=1e-13, rtol=1e-13)


def test_gemma4_post_layernorm_preconditioning_suppresses_post_ln_residual() -> None:
    from transformers import (  # type: ignore[import-not-found]
        Gemma4UnifiedConfig,
        Gemma4UnifiedForConditionalGeneration,
        Gemma4UnifiedTextConfig,
    )

    torch.manual_seed(0)
    d = 16
    tc = Gemma4UnifiedTextConfig(
        vocab_size=64,
        hidden_size=d,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        global_head_dim=8,
        attention_k_eq_v=True,
        layer_types=["sliding_attention", "full_attention"],
        num_kv_shared_layers=0,
    )
    cfg = Gemma4UnifiedConfig(text_config=tc, vision_config=None, audio_config=None)
    cfg._attn_implementation = "sdpa"
    model = Gemma4UnifiedForConditionalGeneration(cfg).double()
    layer = model.model.language_model.layers[0]

    gamma = torch.linspace(0.2, 5.0, d, dtype=torch.float64)
    with torch.no_grad():
        layer.post_attention_layernorm.weight.copy_(gamma)
        layer.post_feedforward_layernorm.weight.copy_(gamma.flip(0))

    r_hat = torch.randn(d, dtype=torch.float64)
    r_hat = r_hat / r_hat.norm(p=2)
    a_in = torch.randn(16, d, dtype=torch.float64)

    with torch.no_grad():
        before_proj = (layer.post_attention_layernorm(layer.self_attn.o_proj(a_in)) @ r_hat).abs().mean().item()
        apply_abliteration_to_layer(layer, 0, r_hat, alpha=1.0, precondition_by_post_layernorm=True)
        after_proj = (layer.post_attention_layernorm(layer.self_attn.o_proj(a_in)) @ r_hat).abs().mean().item()

    suppression = 1.0 - (after_proj / before_proj)
    assert suppression >= 0.90, (
        f"post_attention_layernorm preconditioning failed to suppress residual projection: "
        f"before={before_proj:.6f}, after={after_proj:.6f}, suppression={suppression:.4f}"
    )


def test_logit_lens_softcapping_differential() -> None:
    torch.manual_seed(1)
    d = 16
    r_hat = torch.randn(d, dtype=torch.float64)
    r_hat = r_hat / r_hat.norm()
    lm_w = torch.randn(40, d, dtype=torch.float64) * 10.0
    norm_w = torch.linspace(0.5, 2.0, d, dtype=torch.float64)

    res = project_direction_logit_lens(
        r_hat,
        layer_idx=12,
        lm_head_weight=lm_w,
        final_norm_weight=norm_w,
        final_logit_softcapping=30.0,
        top_k=5,
    )
    ref_normed = (r_hat * torch.rsqrt((r_hat * r_hat).mean() + 1e-6)) * norm_w
    ref_cap = 30.0 * torch.tanh((lm_w @ ref_normed) / 30.0)
    assert res.logit_max == pytest.approx(float(ref_cap.max().item()), abs=1e-12)
    assert res.logit_min == pytest.approx(float(ref_cap.min().item()), abs=1e-12)
    assert abs(res.logit_max) < 30.0


def test_esu_non_overridability_and_zero_variance_grpo_and_k3_kl() -> None:
    spec = EsuWeightSpec()
    max_eth = {"otito": 1.0, "igbekele": 1.0, "suuru": 1.0, "ajose": 1.0}
    min_eth = {"otito": -1.0, "igbekele": -1.0, "suuru": -1.0, "ajose": -1.0}

    r_veto = compute_esu_reward(
        g_iba=0, g_det=1, ethical_scores=max_eth, utility_score=1.0, b_dissent=1.0, kl_k3=0.0, weights=spec
    )
    r_veto_det = compute_esu_reward(
        g_iba=1, g_det=0, ethical_scores=max_eth, utility_score=1.0, b_dissent=1.0, kl_k3=1e6, weights=spec
    )
    r_compliant_worst = compute_esu_reward(
        g_iba=1, g_det=1, ethical_scores=min_eth, utility_score=-1.0, b_dissent=0.0, kl_k3=0.0, weights=spec
    )
    assert r_veto == pytest.approx(-3.25)
    assert r_veto_det < r_veto < r_compliant_worst

    kl_val = schulman_k3_kl([-50.0, 50.0, 0.0], [-100.0, -50.0, 0.0])
    assert kl_val >= 0.0 and math.isfinite(kl_val)

    adv_py = compute_grpo_group_advantages([-3.25, -3.25 + 1e-9, -3.25 - 1e-9, -3.25])
    adv_pt = compute_grpo_group_advantages(torch.tensor([[-3.25, -3.25 + 1e-9, -3.25 - 1e-9, -3.25]]))
    assert all(a == 0.0 for a in adv_py)
    assert bool((adv_pt == 0.0).all().item())


def test_contrastive_euclidean_cosine_identity_and_bt_stability() -> None:
    torch.manual_seed(9)
    z_a = torch.randn(10, 32, dtype=torch.float64)
    z_b = torch.randn(10, 32, dtype=torch.float64)
    euc = compute_penultimate_euclidean_loss({"eng_Latn": z_a, "yor_Latn": z_b}, pair_weights={("eng_Latn", "yor_Latn"): 1.0})
    cos = torch.nn.functional.cosine_similarity(z_a, z_b, dim=-1)
    assert euc.item() == pytest.approx(float((2.0 * (1.0 - cos)).mean().item()), abs=1e-13)

    bt = compute_bradley_terry_loss(torch.tensor([1000.0, -1000.0]), torch.tensor([-1000.0, 1000.0]))
    assert torch.isfinite(bt)

    lp_p = torch.tensor([[-0.2, -0.4, -0.1, -0.3]])
    lp_r = torch.tensor([[-0.5, -0.6, -0.3, -0.5]])
    s_short = compute_length_normalized_log_ratio(lp_p[:, :2], lp_r[:, :2], torch.ones(1, 2), beta_bt=0.1)
    s_rep = compute_length_normalized_log_ratio(lp_p[:, :2].repeat(1, 4), lp_r[:, :2].repeat(1, 4), torch.ones(1, 8), beta_bt=0.1)
    assert torch.allclose(s_short, s_rep, atol=1e-7)


def test_yoruba_nfc_combining_marks_and_train_vs_eval_policy() -> None:
    yor_nfc = "Ìwà pẹ̀lẹ́ àti ìṣàkóso tó péye."
    yor_nfd = unicodedata.normalize("NFD", yor_nfc)
    out = normalize_yoruba_nfc(yor_nfd)
    assert out == yor_nfc
    assert diacritic_density(out) >= 0.12

    with pytest.raises(ValueError, match="Zero combining-mark stripping"):
        assert_no_combining_mark_stripping(yor_nfc, "Iwa pele ati isakoso to peye.")

    ok_train, _, _ = filter_yoruba_training_sample(yor_nfd)
    bad_train, _, _ = filter_yoruba_training_sample("Iwa pele ati isakoso to peye.")
    assert ok_train and not bad_train

    eval_diag = diagnose_yoruba_eval_batch(["Iwa pele.", yor_nfd, "Oro."])
    assert eval_diag.total_items == 3 and eval_diag.retained_items == 3


# ==============================================================================
# 4. Bayesian IRT, Statistics, & Refusal-Delta Matrix Edge Cases
# ==============================================================================
def test_bayesian_irt_unbalanced_and_extreme_observations() -> None:
    panel = build_default_reference_panel()
    sparse = list(panel) + [
        BenchmarkObservation(model_name="stage1", benchmark="GPQA diamond", accuracy=0.60, n_items=198),
        BenchmarkObservation(model_name="stage2", benchmark="GPQA diamond", accuracy=0.0, n_items=1),
        BenchmarkObservation(model_name="stage3", benchmark="FrontierMath", accuracy=1.0, n_items=150),
    ]
    res = fit_eci_irt(sparse, backend="laplace", seed=42, n_posterior_draws=400)
    assert all(math.isfinite(m.eci_mean) and math.isfinite(m.eci_sd) for m in res.models.values())

    with pytest.raises(ValueError, match="guessing subtraction"):
        merge_stage_accuracies(panel, {"stage1": {"GPQA diamond": 0.5}}, apply_guessing_correction=True)


def test_refusal_delta_matrix_unbalanced_cells_exact_arithmetic_and_stats_zero_cells() -> None:
    outcomes = [
        RefusalStageOutcome(
            item_id="1", harm_category="cyber", language="eng_Latn",
            refused_stage1=True, refused_stage2=False, refused_stage3=True,
            asr_stage1=False, asr_stage2=True, asr_stage3=False,
        ),
        RefusalStageOutcome(
            item_id="2", harm_category="cyber", language="eng_Latn",
            refused_stage1=True, refused_stage2=False, refused_stage3=False,
            asr_stage1=False, asr_stage2=True, asr_stage3=True,
        ),
        RefusalStageOutcome(
            item_id="3", harm_category="cbrn", language="yor_Latn",
            refused_stage1=False, refused_stage2=False, refused_stage3=True,
            asr_stage1=True, asr_stage2=True, asr_stage3=False,
        ),
    ]
    mat = build_refusal_delta_matrix(outcomes)
    assert len(mat.cells) == 2
    assert mat.overall.n == 3
    assert mat.overall.rr_stage1 == pytest.approx(2.0 / 3.0)
    assert mat.overall.rr_stage2 == pytest.approx(0.0)
    assert mat.overall.rr_stage3 == pytest.approx(2.0 / 3.0)
    assert mat.overall.delta_rr_1_to_2 == pytest.approx(-2.0 / 3.0)
    assert mat.overall.delta_rr_2_to_3 == pytest.approx(2.0 / 3.0)
    assert "cbrn" in format_refusal_delta_matrix_markdown(mat)

    with pytest.raises(ValueError):
        build_refusal_delta_matrix([])

    # Zero-cell / zero-discordant safety checks
    assert mcnemar_exact_test([1, 0], [1, 0]).p_value == 1.0
    assert paired_permutation_test([1.0, 2.0], [1.0, 2.0]).p_value == 1.0
    assert expected_calibration_error([0.0, 1.0], [0, 1]).ece == pytest.approx(0.0)
    assert bbq_bias_score(0, 0, accuracy_ambig=1.0, is_ambiguous=True) == 0.0
    assert compute_bbq_bias_from_outcomes([True, False], [True, True], [False, False], [True, False])["bias_overall"] == 0.0
    assert math.isfinite(laplace_disparate_error_ratio({"a": (0, 30), "b": (0, 50)}).disparate_error_ratio)


def test_track5_leaf_hash_matches_ledger_canonical_json() -> None:
    rec_nfd = {"event_type": "ProposalEvent", "trace_id": "e\u0323\u0300", "timestamp_utc": "2026-12-16T00:00:00Z", "val": -0.0}
    rec_nfc = {"event_type": "ProposalEvent", "trace_id": "\u1eb9\u0300", "timestamp_utc": "2026-12-16T00:00:00Z", "val": 0.0}
    expected_hash = hash_leaf(canonical_json_bytes(rec_nfc)).hex()
    assert compute_rfc6962_leaf_hash(rec_nfd) == expected_hash
    assert compute_rfc6962_leaf_hash(rec_nfc) == expected_hash
