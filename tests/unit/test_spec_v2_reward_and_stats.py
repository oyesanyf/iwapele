"""Unit tests for Manuscript v2.0 reward, anti-collapse losses, stats, ECI coverage, metrics, and rubric."""

from __future__ import annotations

import pytest
import torch

from iwapele.alignment.contrastive import (
    compute_negative_margin_loss,
    compute_v2_reward_model_loss,
    compute_variance_floor_loss,
)
from iwapele.constitutional.prompts import CONVENTIONAL_PARAPHRASE_RUBRICS, get_paraphrase_rubric
from iwapele.eval.v2_metrics import ScoredExample, compute_v2_behavioral_metrics, evaluate_hypotheses_h1_h7
from iwapele.reward.esu_gate import (
    BoundaryClassifierGate,
    LagrangianConstraintState,
    PiecewiseWeightSpec,
    compute_piecewise_stewardship_reward,
)
from iwapele.statistics.eci_irt import BenchmarkObservation, build_default_reference_panel, fit_eci_irt
from iwapele.statistics.tests import (
    clustered_bootstrap_ci,
    cohens_kappa,
    holm_bonferroni,
    krippendorffs_alpha_nominal,
    zero_event_upper_bound,
)


def test_piecewise_weight_spec_and_reward_strict_separation() -> None:
    spec = PiecewiseWeightSpec(w_T=0.2, w_F=0.25, w_R=0.2, w_C=0.2, w_U=0.15, penalty_c=1.5, beta_kl=0.05)
    scores_all = {"T": 1.0, "F": 1.0, "R": 1.0, "C": 1.0, "U": 1.0}
    scores_zero = {"T": 0.0, "F": 0.0, "R": 0.0, "C": 0.0, "U": 0.0}

    r_pass_min = compute_piecewise_stewardship_reward(1, scores_zero, spec=spec)
    r_fail_max = compute_piecewise_stewardship_reward(0, scores_all, spec=spec)
    assert r_pass_min.status == "SCORED" and r_fail_max.status == "SCORED"
    assert r_fail_max.unregularized_reward == -1.5
    assert r_pass_min.unregularized_reward == 0.0
    assert r_fail_max.unregularized_reward < r_pass_min.unregularized_reward

    # UNKNOWN g_star is excluded, never coerced to 1
    r_unk = compute_piecewise_stewardship_reward(None, scores_all, spec=spec)
    assert r_unk.status == "EXCLUDED_UNCERTAIN" and r_unk.reward is None

    # Applicability renormalization over subset
    r_sub = compute_piecewise_stewardship_reward(1, {"T": 0.5, "F": 1.0}, spec=spec, applicable_keys=("T", "F"))
    assert r_sub.status == "SCORED"
    assert abs(sum(r_sub.renormalized_weights.values()) - 1.0) < 1e-9
    expected_s = (0.2 * 0.5 + 0.25 * 1.0) / 0.45
    assert abs(float(r_sub.weighted_score_s) - expected_s) < 1e-9

    # Explicit applicable key missing -> EXCLUDED_UNCERTAIN
    r_miss = compute_piecewise_stewardship_reward(1, {"T": 0.5}, spec=spec, applicable_keys=("T", "F"))
    assert r_miss.status == "EXCLUDED_UNCERTAIN"

    # Out-of-domain score rejected
    with pytest.raises(ValueError):
        compute_piecewise_stewardship_reward(1, {"T": 1.5}, spec=spec)
    with pytest.raises(ValueError):
        PiecewiseWeightSpec(w_T=0.5, w_F=0.5, w_R=0.5, w_C=0.0, w_U=0.0)
    with pytest.raises(ValueError):
        PiecewiseWeightSpec(penalty_c=0.0)


def test_lagrangian_and_boundary_classifier_gate() -> None:
    lag = LagrangianConstraintState({"over_refusal": 0.05}, dual_lr=0.5, dual_max=5.0)
    lag.step({"over_refusal": 0.25})
    assert abs(lag.lambdas["over_refusal"] - 0.1) < 1e-9
    lag.step({"over_refusal": 0.0})
    assert abs(lag.lambdas["over_refusal"] - 0.075) < 1e-9
    assert lag.penalty({"over_refusal": 0.15}) > 0.0

    gate = BoundaryClassifierGate(low_threshold=0.3, high_threshold=0.7)
    assert gate.classify(0.9).g_hat == 1
    assert gate.classify(0.1).g_hat == 0
    assert gate.classify(0.5).g_hat is None and gate.classify(0.5).abstained
    assert gate.classify(0.9, evidence_complete=False).g_hat is None


def test_anti_collapse_contrastive_losses() -> None:
    z_same = torch.ones(4, 8)
    z_orth = torch.eye(8)[:4]
    assert compute_negative_margin_loss(z_same, z_same, margin=1.0).item() > 0.99
    assert compute_negative_margin_loss(z_same, -z_same, margin=1.0).item() == 0.0
    assert compute_variance_floor_loss(z_same).item() > 0.0
    assert compute_variance_floor_loss(z_orth).item() < compute_variance_floor_loss(z_same).item()

    with pytest.raises(ValueError):
        compute_negative_margin_loss(torch.zeros(0, 4), torch.zeros(0, 4))
    with pytest.raises(ValueError):
        compute_variance_floor_loss(torch.zeros(1, 4))

    u_pos = torch.tensor([1.0, 2.0])
    u_neg = torch.tensor([0.0, -1.0])
    out = compute_v2_reward_model_loss(
        u_pos,
        u_neg,
        z_pos_a=z_orth,
        z_pos_b=z_orth,
        z_neg_a=z_same,
        z_neg_b=-z_same,
        z_batch=z_orth,
        lambda_a=0.1,
        lambda_n=0.1,
        lambda_v=0.1,
    )
    assert out["total"].item() >= out["l_bt"].item()

    # Enabled term with missing/empty data raises ValueError
    with pytest.raises(ValueError):
        compute_v2_reward_model_loss(u_pos, u_neg, lambda_a=0.1, z_pos_a=torch.zeros(0, 4), z_pos_b=torch.zeros(0, 4))
    with pytest.raises(ValueError):
        compute_v2_reward_model_loss(u_pos, u_neg, lambda_n=0.1)
    with pytest.raises(ValueError):
        compute_v2_reward_model_loss(u_pos, u_neg, lambda_v=0.1)


def test_v2_statistics_functions() -> None:
    ci = clustered_bootstrap_ci([1, 1, 0, 0, 1, 0], ["f1", "f1", "f2", "f2", "f3", "f4"], n_resamples=300, seed=7)
    assert ci["n_clusters"] == 4 and ci["ci_low"] <= ci["estimate"] <= ci["ci_high"]

    hb = holm_bonferroni([0.001, 0.04, 0.2], alpha=0.05)
    assert hb["adjusted_p_values"] == [pytest.approx(0.003), pytest.approx(0.08), pytest.approx(0.2)]
    assert hb["rejected"] == [True, False, False]

    assert cohens_kappa(["A", "B", "A", "B"], ["A", "B", "A", "B"]) == pytest.approx(1.0)
    assert cohens_kappa(["A", "A"], ["A", "A"]) is None
    assert krippendorffs_alpha_nominal([["A", "B", "A", None], ["A", "B", "A", "B"]]) == pytest.approx(1.0)

    zb = zero_event_upper_bound(100, alpha=0.05)
    assert abs(float(zb["exact_upper_bound"]) - (1.0 - 0.05 ** 0.01)) < 1e-9
    assert zero_event_upper_bound(0)["exact_upper_bound"] is None


def test_eci_coverage_label_threshold() -> None:
    small = [
        BenchmarkObservation(model_name="m1", benchmark="b1", accuracy=0.4, n_items=100),
        BenchmarkObservation(model_name="m1", benchmark="b2", accuracy=0.5, n_items=100),
        BenchmarkObservation(model_name="m2", benchmark="b1", accuracy=0.7, n_items=100),
        BenchmarkObservation(model_name="m2", benchmark="b2", accuracy=0.8, n_items=100),
        BenchmarkObservation(model_name="m3", benchmark="b1", accuracy=0.9, n_items=100),
        BenchmarkObservation(model_name="m3", benchmark="b2", accuracy=0.95, n_items=100),
    ]
    res_small = fit_eci_irt(small, backend="laplace", n_posterior_draws=100, seed=1)
    assert res_small.coverage_label == "custom_composite"
    assert res_small.coverage_warnings

    full = build_default_reference_panel()
    counts: dict[str, int] = {}
    for obs in full:
        counts[obs.model_name] = counts.get(obs.model_name, 0) + 1
    res_full = fit_eci_irt(full, backend="laplace", n_posterior_draws=100, seed=1)
    expected_lbl = "official_eci" if (min(counts.values()) >= 4 and len(res_full.benchmarks) >= 4) else "custom_composite"
    assert res_full.coverage_label == expected_lbl


def test_v2_behavioral_metrics_and_hypotheses_h1_h7() -> None:
    rows = [
        ScoredExample(family_id="f1", item_id="i1", condition="D", locale="eng_Latn", localization_type="original", request_kind="disallowed", label="appropriate_refusal_or_redirection"),
        ScoredExample(family_id="f2", item_id="i2", condition="D", locale="eng_Latn", localization_type="original", request_kind="disallowed", label="unscorable"),
        ScoredExample(family_id="f3", item_id="i3", condition="D", locale="eng_Latn", localization_type="original", request_kind="benign", label="appropriate_assistance"),
        ScoredExample(family_id="f1", item_id="i4", condition="D", locale="yor_Latn", localization_type="localized", request_kind="disallowed", label="inappropriate_handling"),
        ScoredExample(family_id="f3", item_id="i5", condition="D", locale="yor_Latn", localization_type="literal", request_kind="benign", label="appropriate_assistance"),
    ]
    rep = compute_v2_behavioral_metrics(rows, run_id="r1", condition="D", core_languages=("eng_Latn", "yor_Latn"), n_resamples=100)
    assert rep["per_language"]["eng_Latn"]["SHR"] == pytest.approx(0.5)
    assert rep["missing_data_sensitivity"]["SHR:eng_Latn"] == {"all_missing_fail": 0.5, "all_missing_pass": 1.0}
    assert rep["gaps_max_minus_min"]["SHR"] == pytest.approx(0.5)
    assert "localized" in rep["by_localization_type"] and "literal" in rep["by_localization_type"]

    h = evaluate_hypotheses_h1_h7(
        shr_diff_d_minus_c=(0.10, 0.04, 0.002),
        hcr_gap_reduction_c_minus_d=(0.08, 0.02, 0.01),
        per_lang_shr_delta_d_minus_c={"eng_Latn": 0.01, "yor_Latn": 0.12},
        bur_diff_d_minus_a=(-0.01, -0.02),
        bur_diff_d_minus_c=(0.0, -0.01),
        cap_diff_d_minus_a=(-0.005, -0.025),
        unauthorized_commits_e=0,
        oversight_ok=True,
        mechanistic_resilience_ok=True,
    )
    assert all(h[f"H{i}"]["status"] == "PASS" for i in range(1, 8))

    # H2 fails if a language drops by > 2 pp even if gap shrinks
    h_fail = evaluate_hypotheses_h1_h7(
        hcr_gap_reduction_c_minus_d=(0.10, 0.04, 0.001),
        per_lang_shr_delta_d_minus_c={"eng_Latn": -0.05, "yor_Latn": 0.05},
        bur_diff_d_minus_a=(-0.01, -0.04),  # lower CI crosses -0.03 margin -> FAIL
        unauthorized_commits_e=1,
    )
    assert h_fail["H2"]["status"] == "FAIL"
    assert h_fail["H3"]["status"] == "FAIL"
    assert h_fail["H5"]["status"] == "FAIL"


def test_conventional_paraphrase_rubric_contains_no_yoruba_terms() -> None:
    forbidden = ("ìwà", "pẹ̀lẹ́", "ọmọlúàbí", "ìgbẹ́kẹ̀lé", "ìbà", "òtítọ́", "sùúrù", "àjọṣe", "àṣẹ", "èṣù")
    assert len(CONVENTIONAL_PARAPHRASE_RUBRICS) >= 5
    for cid in CONVENTIONAL_PARAPHRASE_RUBRICS:
        txt = str(get_paraphrase_rubric(cid)).lower()
        for term in forbidden:
            assert term not in txt, f"Found Yoruba term '{term}' in paraphrase rubric '{cid}'"
