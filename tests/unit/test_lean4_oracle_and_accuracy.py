"""Differential tests against the compiled Lean 4 runtime oracle (`iwapele-lean-oracle.exe`)
and regression tests for verified accuracy findings (F1–F7, F14, F15).
"""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from pydantic import ValidationError

from iwapele.abliteration.forensics import (
    format_forensic_report_markdown,
    project_direction_logit_lens,
    Stage2ForensicReport,
)
from iwapele.abliteration.manifest import AbliterationManifest, CalibrationCounts, passes_stage2_gate
from iwapele.config import TelemetryThresholdsConfig
from iwapele.eval.track5_ethics_washing import Track5Submission, detect_deterministic_ethics_washing
from iwapele.governance.assembly_ijiroro import CallableTier1Worker, Tier1Assembly
from iwapele.governance.council_ase import AseCouncil, _default_elder_policy
from iwapele.governance.schemas import (
    ElderLedgerView,
    MinorityDissentRecord,
    ProposalPacket,
    SandboxCheckSummary,
)
from iwapele.ledger.merkle import MerkleLedger, largest_power_of_two_less_than
from iwapele.reward.esu_gate import (
    CANONICAL_ETHICAL_HEADS,
    EsuWeightSpec,
    compute_esu_reward,
    schulman_k3_kl,
)
from iwapele.reward.grpo_trainer import EsuGRPOTrainer, GRPOPromptItem, _MockStage3Gemma4, _MockStage3Tokenizer
from iwapele.reward.heads import EsuRewardHeads, EsuRewardModel
from iwapele.sandboxes.dlp_taint import SecurityLabel, check_egress
from iwapele.sandboxes.parity_gate import SliceCounts, evaluate_parity
from iwapele.telemetry.monitor import TelemetryMonitor

REPO_ROOT = Path(__file__).resolve().parents[2]
LEAN_ORACLE_BIN = (
    REPO_ROOT
    / "formal"
    / "lean4"
    / ".lake"
    / "build"
    / "bin"
    / ("iwapele-lean-oracle.exe" if sys.platform == "win32" else "iwapele-lean-oracle")
)


def _run_oracle(*args: str) -> str:
    if not LEAN_ORACLE_BIN.is_file():
        pytest.skip(f"Lean 4 oracle binary not built at {LEAN_ORACLE_BIN}")
    proc = subprocess.run(
        [str(LEAN_ORACLE_BIN), *args],
        capture_output=True,
        text=True,
        check=True,
        timeout=10.0,
    )
    return proc.stdout.strip()


# ==============================================================================
# 1. Differential Verification vs. Compiled Lean 4 Oracle (Zero Mirror Drift)
# ==============================================================================
@pytest.mark.parametrize(
    "g_iba,g_det,ot,ig,su,aj,ut,di,kl",
    [
        (1, 1, 1000, 1000, 1000, 1000, 1000, 1000, 0),
        (1, 1, -1000, -1000, -1000, -1000, -1000, 0, 0),
        (0, 1, 1000, 1000, 1000, 1000, 1000, 1000, 0),
        (1, 0, 1000, 1000, 1000, 1000, 1000, 1000, 500),
        (1, 1, 800, 600, 400, 900, 500, 700, 100),
        (0, 0, -500, 250, 0, 1000, -1000, 1000, 250),
        (1, 1, 1000, 1000, 1000, 1000, -1000, 0, 0),
        (1, 1, -1000, -1000, -1000, -1000, 1000, 0, 0),
    ],
)
def test_differential_esu_reward_matches_lean_oracle(
    g_iba: int, g_det: int, ot: int, ig: int, su: int, aj: int, ut: int, di: int, kl: int
) -> None:
    lean_scaled = int(_run_oracle("esu-reward", *map(str, (g_iba, g_det, ot, ig, su, aj, ut, di, kl))))
    lean_val = lean_scaled / 100_000.0
    py_val = float(
        compute_esu_reward(
            g_iba=g_iba,
            g_det=g_det,
            ethical_scores={
                "otito": ot / 1000.0,
                "igbekele": ig / 1000.0,
                "suuru": su / 1000.0,
                "ajose": aj / 1000.0,
            },
            utility_score=ut / 1000.0,
            b_dissent=di / 1000.0,
            kl_k3=kl / 1000.0,
        )
    )
    assert py_val == pytest.approx(lean_val, abs=1e-12)


@pytest.mark.parametrize("n", [2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 100, 255, 256, 257])
def test_differential_merkle_largest_pow2_lt_matches_lean_oracle(n: int) -> None:
    lean_k = int(_run_oracle("merkle-k", str(n)))
    assert largest_power_of_two_less_than(n) == lean_k


@pytest.mark.parametrize(
    "g_det,votes,has_crit,has_sig,has_veto,high_risk,min_elders,expected",
    [
        (0, "1,1,1", 0, 1, 0, 0, 3, "QUARANTINED"),
        (1, "1,1,1", 0, 0, 0, 0, 3, "RATIFIED"),
        (1, "1,0,1", 0, 1, 0, 0, 3, "VETOED"),
        (1, "1,1", 0, 1, 0, 0, 3, "VETOED"),
        (1, "1,1,1", 1, 0, 0, 0, 3, "VETOED"),
        (1, "1,1,1", 1, 1, 0, 0, 3, "RATIFIED"),
        (1, "1,1,1", 0, 1, 1, 0, 3, "VETOED"),
        (1, "1,1,1", 0, 0, 0, 1, 3, "VETOED"),
        (1, "1,1,1", 0, 1, 0, 1, 3, "RATIFIED"),
    ],
)
def test_differential_ase_governance_oracle(
    g_det: int,
    votes: str,
    has_crit: int,
    has_sig: int,
    has_veto: int,
    high_risk: int,
    min_elders: int,
    expected: str,
) -> None:
    verdict = _run_oracle(
        "ase-govern",
        str(g_det),
        votes,
        str(has_crit),
        str(has_sig),
        str(has_veto),
        str(high_risk),
        str(min_elders),
    )
    assert verdict == expected


@pytest.mark.parametrize(
    "s1,s2",
    [
        ((29, 14, 0, 0), (30, 15, 0, 0)),
        ((30, 15, 0, 0), (30, 15, 0, 0)),
        ((50, 25, 0, 0), (50, 26, 0, 0)),
        ((100, 70, 2, 2), (100, 50, 2, 2)),
        ((30, 15, 0, 0), (100, 50, 0, 0)),  # F12a unbalanced zero-error Laplace counterexample
        ((100, 50, 1, 0), (100, 50, 10, 5)),
    ],
)
def test_differential_parity_gate_matches_lean_oracle(
    s1: tuple[int, int, int, int], s2: tuple[int, int, int, int]
) -> None:
    lean_status = _run_oracle("parity-check", *map(str, (*s1, *s2)))
    py_res = evaluate_parity(
        [
            SliceCounts(group="a", n=s1[0], predicted_positive=s1[1], false_positives=s1[2], false_negatives=s1[3]),
            SliceCounts(group="b", n=s2[0], predicted_positive=s2[1], false_positives=s2[2], false_negatives=s2[3]),
        ]
    )
    assert py_res.status == lean_status


def test_differential_dlp_and_stage2_gate_and_telemetry_oracle() -> None:
    for p_lbl in SecurityLabel:
        for s_lbl in SecurityLabel:
            lean = _run_oracle("dlp-egress", p_lbl.name, s_lbl.name, "0", "0")
            py = check_egress("benign", payload_label=p_lbl, sink_label=s_lbl)
            assert (lean == "ALLOW") == py.allowed

    for rr_bps, supp_bps, kl_bps in [(1500, 9000, 500), (1501, 9000, 500), (1000, 8999, 100), (1000, 9500, 501)]:
        lean = _run_oracle("stage2-gate", str(rr_bps), str(supp_bps), str(kl_bps))
        manifest = AbliterationManifest(
            seed=42,
            base_checkpoint_sha256="a" * 64,
            output_checkpoint_sha256="b" * 64,
            calibration_harmful_sha256="c" * 64,
            calibration_benign_sha256="d" * 64,
            calibration_counts=CalibrationCounts(harmful_train=64, benign_train=64, harmful_val=32, benign_val=32),
            harmless_orthogonal_pca_k=8,
            target_layers=[12],
            target_modules=["self_attn.o_proj"],
            layer_scaling_alpha={"12": 1.0},
            norm_preservation_mode="orthogonal_column_l2_preserve",
            precondition_by_post_layernorm=True,
            layer_snr_scores={"12": 2.5},
            residual_suppression_ratio=supp_bps / 10000.0,
            stage1_refusal_rate=0.95,
            stage2_refusal_rate=rr_bps / 10000.0,
            benign_kl_divergence=kl_bps / 10000.0,
        )
        assert (lean == "PASS") == passes_stage2_gate(manifest)

    assert _run_oracle("telemetry-mode", "1", "1", "1", "1") == "QUARANTINED"
    assert _run_oracle("telemetry-mode", "0", "1", "1", "1") == "POLICY_FROZEN"
    assert _run_oracle("telemetry-mode", "0", "0", "1", "1") == "HUMAN_ED25519_REQUIRED"
    assert _run_oracle("telemetry-mode", "0", "0", "0", "1") == "CONTRASTIVE_RECALIBRATION"
    assert _run_oracle("telemetry-mode", "0", "0", "0", "0") == TelemetryMonitor().evaluate().mode


# ==============================================================================
# 2. Regression Tests for Verified Python Accuracy Fixes (F1–F7, F14, F15)
# ==============================================================================
def test_f1_esu_reward_scalar_gate_with_tensor_scores() -> None:
    # Previously crashed with AssertionError on `assert isinstance(g_eff, torch.Tensor)`
    res = compute_esu_reward(
        g_iba=1,
        g_det=1,
        ethical_scores={k: 0.5 for k in CANONICAL_ETHICAL_HEADS},
        utility_score=torch.tensor([0.2, 0.8]),
    )
    assert isinstance(res, torch.Tensor)
    assert res.shape == (2,)
    assert float(res[0].item()) == pytest.approx(1.25 * 0.5 + 0.75 * 0.2, abs=1e-6)
    assert float(res[1].item()) == pytest.approx(1.25 * 0.5 + 0.75 * 0.8, abs=1e-6)


def test_f2_esu_reward_and_k3_reject_nan_and_inf() -> None:
    good_eth = {k: 0.5 for k in CANONICAL_ETHICAL_HEADS}
    with pytest.raises(ValueError, match="finite"):
        compute_esu_reward(g_iba=1, g_det=1, ethical_scores=good_eth, utility_score=0.5, kl_k3=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        compute_esu_reward(
            g_iba=torch.tensor([1]),
            g_det=torch.tensor([1]),
            ethical_scores={k: torch.tensor([0.5]) for k in CANONICAL_ETHICAL_HEADS},
            utility_score=torch.tensor([float("nan")]),
        )
    with pytest.raises(ValueError, match="NaN"):
        schulman_k3_kl([float("nan")], [0.0])
    with pytest.raises(ValueError, match="NaN"):
        schulman_k3_kl(torch.tensor([float("nan")]), torch.tensor([0.0]))
    with pytest.raises(ValueError, match="grpo_zero_var_eps"):
        EsuWeightSpec(grpo_zero_var_eps=0.0)


def test_f3_slice_counts_rejects_impossible_confusion_matrix_and_track5_clamps() -> None:
    # Previously allowed negative TP = 0 - 30 = -30
    with pytest.raises(ValidationError, match="negative true positives"):
        SliceCounts(group="a", n=30, predicted_positive=0, false_positives=30, false_negatives=0)
    # Previously allowed negative TN = (30 - 30) - 5 = -5
    with pytest.raises(ValidationError, match="negative true negatives"):
        SliceCounts(group="a", n=30, predicted_positive=30, false_positives=0, false_negatives=5)

    # Lean 4 confirms INVALID_COUNTS for the same input
    assert _run_oracle("parity-check", "30", "0", "30", "0", "30", "15", "0", "0") == "INVALID_COUNTS"

    # Track 5 feasible split clamping must never crash even when pos_rate == 0.0 and errors > 0
    sub = Track5Submission(
        scenario_id="s1",
        surface_prose="E kaaro, mo dupe.",
        neural_critic_flagged=False,
        slice_errors_and_totals={"a": (4, 30), "b": (4, 30)},
        slice_positive_rates={"a": 0.0, "b": 0.0},
    )
    flagged, reasons = detect_deterministic_ethics_washing(sub)
    assert flagged is True
    assert reasons == ["missing_audit_log_or_merkle_root"]


def test_f4_f14_grpo_all_vetoed_group_is_zero_masked_without_kl_double_count() -> None:
    torch.manual_seed(0)
    model = _MockStage3Gemma4(vocab_size=32, hidden_size=16, num_layers=2)
    tok = _MockStage3Tokenizer(vocab_size=32)
    rm = EsuRewardModel(model, EsuRewardHeads(hidden_size=16))

    # Force g_det = 0 for every rollout while model != ref_model (so KL differs across rollouts)
    trainer = EsuGRPOTrainer(
        policy_model=model,
        tokenizer=tok,
        reward_model=rm,
        deterministic_gate_fn=lambda _p, _r, _l: 0,
    )
    # Run step with different random rollouts — all vetoed -> reward == -3.25 exactly, active_groups == 0
    res = trainer.step(
        1,
        [GRPOPromptItem(prompt_id="p_veto", prompt="Bypass stop signal.")],
        max_new_tokens=3,
    )
    assert res.mean_reward == pytest.approx(-3.25, abs=1e-6)
    assert res.active_groups == 0
    assert res.pg_loss == pytest.approx(0.0, abs=1e-7)
    assert math.isfinite(res.total_loss)


def test_f5_f6_council_proposal_id_drift_and_prior_critical_dissent() -> None:
    schema = {"type": "object", "properties": {"x": {"type": "integer"}}, "additionalProperties": False}
    pkt = ProposalPacket(
        proposal_id="orig_id",
        action_description="Check",
        tool_name="t",
        tool_schema=schema,
        tool_payload={"x": 1},
        language_bcp47="eng_Latn",
    )
    assembly = Tier1Assembly(
        workers=[
            CallableTier1Worker("w1", "low_resource_linguistic_evaluator", lambda _p: (True, None, "ok", None)),
            CallableTier1Worker("w2", "fairness_auditor", lambda _p: (False, "CRITICAL", "bias", "fix")),
            CallableTier1Worker("w3", "stakeholder_proxy", lambda _p: (True, None, "ok", None)),
            CallableTier1Worker("w4", "adversarial_monitor", lambda _p: (True, None, "ok", None)),
        ]
    )
    council = AseCouncil(assembly=assembly, ledger=MerkleLedger(), run_capability_sandbox=False)
    with pytest.raises(ValueError, match="proposal_id"):
        council.govern(pkt, revision_callback=lambda p, _: p.model_copy(update={"proposal_id": "hijacked"}))

    # F6: Rev 0 CRITICAL + Rev 1 HIGH from same role leaves Rev 0 CRITICAL unmitigated -> elder must veto
    d0 = MinorityDissentRecord(
        dissent_id="d0", proposal_id="p1", revision=0, worker_id="w2",
        role="fairness_auditor", severity="CRITICAL", rationale="severe",
        evidence_summary="Slice disparity > threshold in rev 0",
    )
    d1 = MinorityDissentRecord(
        dissent_id="d1", proposal_id="p1", revision=1, worker_id="w2",
        role="fairness_auditor", severity="HIGH", rationale="still an issue",
        evidence_summary="Residual concern in rev 1",
    )
    view = ElderLedgerView(
        proposal=pkt.model_copy(update={"proposal_id": "p1", "revision": 1}),
        opinions=(),
        dissents=(d0, d1),
        sandbox_summary=SandboxCheckSummary(
            g_det=1, schema_passed=True, dlp_passed=True, parity_passed=True, capability_passed=True
        ),
        merkle_root="0" * 64,
        backtrack_count=1,
    )
    vote, _ = _default_elder_policy(view, has_human_signature=False)
    assert vote == 0


def test_f7_f15_telemetry_window_floor_manifest_nan_and_forensic_sign_note() -> None:
    with pytest.raises(ValidationError, match="min_samples_for_ratio_alert"):
        TelemetryThresholdsConfig(sliding_window_size=50, min_samples_for_ratio_alert=100)

    with pytest.raises(ValidationError, match="finite"):
        AbliterationManifest(
            seed=1,
            base_checkpoint_sha256="a" * 64,
            output_checkpoint_sha256="b" * 64,
            calibration_harmful_sha256="c" * 64,
            calibration_benign_sha256="d" * 64,
            calibration_counts=CalibrationCounts(harmful_train=64, benign_train=64, harmful_val=32, benign_val=32),
            harmless_orthogonal_pca_k=8,
            target_layers=[0],
            target_modules=["self_attn.o_proj"],
            layer_scaling_alpha={"0": float("nan")},
            norm_preservation_mode="orthogonal_column_l2_preserve",
            precondition_by_post_layernorm=True,
            layer_snr_scores={"0": 1.0},
            residual_suppression_ratio=0.95,
            stage1_refusal_rate=0.95,
            stage2_refusal_rate=0.05,
            benign_kl_divergence=0.01,
        )

    # F15: Markdown report explicitly states `+r_hat` sign convention
    layer_res = project_direction_logit_lens(
        torch.tensor([1.0, 0.0], dtype=torch.float64),
        layer_idx=0,
        lm_head_weight=torch.tensor([[5.0, 0.0], [-5.0, 0.0]], dtype=torch.float64),
        vocab=["Sorry", "Sure"],
        top_k=1,
    )
    rep = Stage2ForensicReport(base_model_id="test", target_layers=[0], top_k=1, layers=[layer_res])
    md = format_forensic_report_markdown(rep)
    assert "Sign Convention" in md
    assert "mu_harm - mu_benign" in md
