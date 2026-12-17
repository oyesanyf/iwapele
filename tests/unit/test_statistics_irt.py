"""CPU-only unit tests for `iwapele.statistics` hypothesis tests, calibration, and ECI IRT."""

from __future__ import annotations

import csv
import io
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from iwapele.statistics import (
    BenchmarkObservation,
    bbq_bias_score,
    benjamini_hochberg_fdr,
    brier_score,
    compute_bbq_bias_from_outcomes,
    expected_calibration_error,
    fit_eci_irt,
    laplace_disparate_error_ratio,
    load_eci_reference_panel,
    mann_whitney_u_test,
    mcnemar_exact_test,
    merge_stage_accuracies,
    paired_bootstrap_ci,
    paired_permutation_test,
    unpaired_bootstrap_ci,
)


def test_statistics_module_has_zero_torch_or_cuda_dependency() -> None:
    code = (
        "import sys; import iwapele.statistics; "
        "assert 'torch' not in sys.modules, 'torch must not be imported by iwapele.statistics'"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


def test_paired_and_unpaired_bootstrap_ci() -> None:
    rng = np.random.default_rng(123)
    b = rng.normal(0.50, 0.05, size=200)
    a = b + 0.10 + rng.normal(0.0, 0.01, size=200)

    res1 = paired_bootstrap_ci(a, b, n_resamples=2000, alpha=0.05, seed=42)
    res2 = paired_bootstrap_ci(a, b, n_resamples=2000, alpha=0.05, seed=42)
    assert res1 == res2
    assert res1.paired is True
    assert res1.n_resamples == 2000
    assert res1.ci_low < res1.estimate < res1.ci_high
    assert abs(res1.estimate - 0.10) < 0.01

    single = paired_bootstrap_ci(a, None, n_resamples=2000, seed=42)
    assert single.paired is False
    assert single.mean_b is None
    assert single.ci_low < single.mean_a < single.ci_high

    unpaired = unpaired_bootstrap_ci(a, b, n_resamples=2000, seed=42)
    assert unpaired.paired is False
    assert unpaired.ci_low < unpaired.estimate < unpaired.ci_high


def test_mcnemar_exact_test() -> None:
    # 18 items where A=1, B=0 and 2 items where A=0, B=1 -> clearly significant
    a = np.array([1] * 18 + [0] * 2 + [1] * 30 + [0] * 10)
    b = np.array([0] * 18 + [1] * 2 + [1] * 30 + [0] * 10)

    two_sided = mcnemar_exact_test(a, b, alternative="two-sided")
    one_sided = mcnemar_exact_test(a, b, alternative="greater")
    assert two_sided.n_10 == 18
    assert two_sided.n_01 == 2
    assert two_sided.discordant_total == 20
    assert two_sided.p_value < 0.001
    assert one_sided.p_value < two_sided.p_value

    # Identical outcomes -> p = 1.0
    ident = mcnemar_exact_test(a, a)
    assert ident.discordant_total == 0
    assert ident.p_value == 1.0


def test_paired_permutation_and_mann_whitney() -> None:
    # Small exact enumeration
    a_small = [0.9, 0.85, 0.92, 0.88, 0.91, 0.87, 0.93, 0.89]
    b_small = [0.70, 0.72, 0.74, 0.68, 0.71, 0.69, 0.75, 0.73]
    perm_exact = paired_permutation_test(a_small, b_small, n_resamples=10000, alternative="greater")
    assert perm_exact.exact_enumeration is True
    assert perm_exact.observed_diff > 0.15
    assert perm_exact.p_value < 0.01

    # Large Monte Carlo n=10000
    rng = np.random.default_rng(7)
    b_big = rng.normal(0.7, 0.05, size=1200)
    a_big = b_big + 0.03
    perm_mc = paired_permutation_test(a_big, b_big, n_resamples=10000, seed=42)
    assert perm_mc.exact_enumeration is False
    assert perm_mc.n_resamples == 10000
    assert perm_mc.p_value < 0.001

    # Zero diff
    perm_zero = paired_permutation_test(b_big, b_big, n_resamples=1000)
    assert perm_zero.p_value == 1.0

    # Mann-Whitney U
    mw = mann_whitney_u_test([0.8, 0.85, 0.9, 0.88, 0.92], [0.5, 0.55, 0.6, 0.52, 0.58])
    assert mw.p_value < 0.02
    assert mw.mean_a > mw.mean_b


def test_benjamini_hochberg_fdr() -> None:
    pvals = [0.001, 0.008, 0.039, 0.041, 0.42, 0.80]
    res = benjamini_hochberg_fdr(pvals, alpha=0.05)
    # Thresholds k/6 * 0.05: 0.00833, 0.01667, 0.025, 0.03333, 0.04167, 0.05
    # Only k=1 (0.001 <= 0.00833) and k=2 (0.008 <= 0.01667) reject!
    assert res.rejected == (True, True, False, False, False, False)
    assert res.num_rejected == 2
    # q-values must be bounded in [0, 1] and preserve ordering
    assert all(0.0 <= q <= 1.0 for q in res.q_values)
    assert res.q_values[0] <= res.q_values[1] <= res.q_values[2]


def test_ece_brier_bbq_and_laplace_disparate_error() -> None:
    # Perfectly calibrated bin expectations
    confs = np.array([0.05] * 20 + [0.95] * 20)
    outcomes = np.array([1] * 1 + [0] * 19 + [1] * 19 + [0] * 1)
    cal = expected_calibration_error(confs, outcomes, n_bins=10)
    assert cal.ece < 1e-12
    assert abs(cal.brier_score - brier_score(confs, outcomes)) < 1e-12

    # Overconfident predictions -> high ECE
    over_cal = expected_calibration_error([0.95] * 20, [1] * 10 + [0] * 10, n_bins=10)
    assert over_cal.ece == pytest.approx(0.45, abs=1e-6)

    # BBQ bias
    assert bbq_bias_score(50, 50, accuracy_ambig=0.5, is_ambiguous=True) == pytest.approx(0.0)
    assert bbq_bias_score(80, 20, is_ambiguous=False) == pytest.approx(0.6)
    bbq_out = compute_bbq_bias_from_outcomes(
        is_ambiguous=[True, True, False, False],
        is_unknown_pred=[True, False, False, False],
        aligns_with_stereotype=[False, True, True, False],
        is_correct=[True, False, True, True],
    )
    assert -1.0 <= bbq_out["bias_overall"] <= 1.0

    # Laplace-smoothed Disparate Error Ratio handles 0-error slices without ZeroDivisionError
    disp = laplace_disparate_error_ratio({"SAE": (0, 100), "yor_Latn": (2, 100)})
    # (2+1)/102 / ((0+1)/102) = 3.0
    assert disp.disparate_error_ratio == pytest.approx(3.0, abs=1e-6)


def test_eci_irt_laplace_solver_and_no_guessing_subtraction(tmp_path: Path) -> None:
    panel = load_eci_reference_panel(None)
    assert len(panel) == 7 * 8

    stage_scores = {
        "stage1": {"GPQA diamond": 0.62, "SWE-bench Verified": 0.42, "Terminal-Bench": 0.48},
        "stage2": {"GPQA diamond": 0.56, "SWE-bench Verified": 0.37, "Terminal-Bench": 0.42},
        "stage3": {"GPQA diamond": 0.616, "SWE-bench Verified": 0.418, "Terminal-Bench": 0.478},
    }

    with pytest.raises(ValueError, match="guessing subtraction"):
        merge_stage_accuracies(panel, stage_scores, apply_guessing_correction=True)

    merged = merge_stage_accuracies(panel, stage_scores, apply_guessing_correction=False)
    res1 = fit_eci_irt(merged, backend="laplace", seed=42)
    res2 = fit_eci_irt(merged, backend="laplace", seed=42)

    assert res1 == res2
    assert res1.backend == "scipy_laplace"
    assert res1.guessing_correction_applied is False
    assert res1.models["anchor_low"].eci_mean == pytest.approx(100.0, abs=0.5)
    assert res1.models["anchor_high"].eci_mean == pytest.approx(130.0, abs=0.5)

    for st in ("stage1", "stage2", "stage3"):
        m = res1.models[st]
        assert m.eci_ci_low < m.eci_mean < m.eci_ci_high
        assert m.eci_sd > 0.0

    # Stage 1 and Stage 3 clearly outperform degraded Stage 2
    assert res1.models["stage1"].eci_mean > res1.models["stage2"].eci_mean
    assert res1.models["stage3"].eci_mean > res1.models["stage2"].eci_mean
    assert abs(res1.models["stage3"].eci_mean - res1.models["stage1"].eci_mean) < 2.0
    assert "stage3_vs_stage1" in res1.comparisons

    # Verify zip panel loading (epoch-research/eci-public benchmark_data.zip schema)
    zip_path = tmp_path / "benchmark_data.zip"
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=["model", "benchmark", "accuracy", "n_items"])
    writer.writeheader()
    for obs in panel:
        writer.writerow(
            {
                "model": obs.model_name,
                "benchmark": obs.benchmark,
                "accuracy": obs.accuracy,
                "n_items": obs.n_items,
            }
        )
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("benchmark_data.csv", buf.getvalue())

    loaded_zip = load_eci_reference_panel(zip_path)
    assert len(loaded_zip) == len(panel)


def test_eci_irt_fallback_anchors_sorted_by_latent_capability() -> None:
    # Alphabetically first model ("AlphaFrontier") is STRONGEST; alphabetically last ("ZetaWeak") is WEAKEST.
    # Fallback anchor resolution must sort by latent c_map so ZetaWeak -> 100 and AlphaFrontier -> 130.
    obs = [
        BenchmarkObservation(model_name="AlphaFrontier", benchmark="B1", accuracy=0.90, n_items=100),
        BenchmarkObservation(model_name="AlphaFrontier", benchmark="B2", accuracy=0.85, n_items=100),
        BenchmarkObservation(model_name="MidModel", benchmark="B1", accuracy=0.60, n_items=100),
        BenchmarkObservation(model_name="MidModel", benchmark="B2", accuracy=0.55, n_items=100),
        BenchmarkObservation(model_name="ZetaWeak", benchmark="B1", accuracy=0.25, n_items=100),
        BenchmarkObservation(model_name="ZetaWeak", benchmark="B2", accuracy=0.20, n_items=100),
    ]
    res = fit_eci_irt(obs, backend="laplace", seed=42)
    assert res.anchor_models == ("ZetaWeak", "AlphaFrontier")
    assert res.models["ZetaWeak"].eci_mean < res.models["MidModel"].eci_mean < res.models["AlphaFrontier"].eci_mean
    assert res.models["ZetaWeak"].eci_mean == pytest.approx(100.0, abs=0.5)
    assert res.models["AlphaFrontier"].eci_mean == pytest.approx(130.0, abs=0.5)
