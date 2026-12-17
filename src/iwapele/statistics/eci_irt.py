"""Bayesian 2PL IRT ECI adapter integrating with `epoch-research/eci-public`.

Supports:
1. Full `pymc>=5.27.0` + `arviz>=0.20` MCMC inference when the `irt` optional extra is
   installed (setting `PYTENSOR_FLAGS="cxx="` safely on Windows when unset).
2. Clean pure-NumPy/SciPy MAP + Laplace-approximation Bayesian IRT solver as a
   deterministic CPU fallback so Profile B verification works without `pymc`.

Enforces raw `[0, 1]` accuracies without ad-hoc guessing adjustments (e.g. no 0.25
GPQA subtraction), matching `epoch-research/eci-public`.
"""

from __future__ import annotations

import csv
import io
import json
import os
import sys
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field
from scipy import optimize


class BenchmarkObservation(BaseModel):
    """Single `(model, benchmark)` raw accuracy observation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_name: str
    benchmark: str
    accuracy: float = Field(ge=0.0, le=1.0)
    n_items: int = Field(ge=1)


class ModelECISummary(BaseModel):
    """Posterior ECI capability summary for a model or stage."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_name: str
    latent_c_mean: float
    latent_c_sd: float
    eci_mean: float
    eci_sd: float
    eci_ci_low: float
    eci_ci_high: float


class BenchmarkIRTParams(BaseModel):
    """Fitted 2PL IRT difficulty and discrimination for a benchmark."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    benchmark: str
    difficulty_d: float
    discrimination_alpha: float


class StageComparisonSummary(BaseModel):
    """Posterior comparison between two stages on the ECI scale."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_a: str
    model_b: str
    diff_mean: float
    diff_ci_low: float
    diff_ci_high: float
    prob_a_ge_b_minus_2: float


class ECIIRTResult(BaseModel):
    """Complete Bayesian 2PL IRT ECI estimation output."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    backend: Literal["pymc_mcmc", "scipy_laplace"]
    guessing_correction_applied: Literal[False] = False
    anchor_models: tuple[str, str]
    anchor_eci_values: tuple[float, float]
    models: dict[str, ModelECISummary]
    benchmarks: dict[str, BenchmarkIRTParams]
    comparisons: dict[str, StageComparisonSummary] = Field(default_factory=dict)
    coverage_label: Literal["official_eci", "custom_composite"] = "custom_composite"
    min_benchmarks_per_model: int = 0
    coverage_warnings: tuple[str, ...] = Field(default_factory=tuple)


DEFAULT_BENCHMARK_N_ITEMS: dict[str, int] = {
    "GPQA diamond": 198,
    "SWE-bench Verified": 500,
    "Terminal-Bench": 89,
    "MMLU-Pro": 1000,
    "MATH-Level-5": 500,
    "LiveCodeBench": 400,
    "AIME-2024": 30,
    "FrontierMath": 150,
}


def build_default_reference_panel() -> list[BenchmarkObservation]:
    """Build a deterministic anchored reference panel for identifiable 2PL IRT fitting.

    Models span from `anchor_low` (ECI=100) through `anchor_high` (ECI=130) across
    Track 1 core benchmarks (`GPQA diamond`, `SWE-bench Verified`, `Terminal-Bench`)
    and 5 additional anchor benchmarks.
    """
    true_c: dict[str, float] = {
        "anchor_low": -1.2,
        "anchor_base_1": -0.7,
        "anchor_base_2": -0.2,
        "anchor_mid": 0.25,
        "anchor_strong_1": 0.65,
        "anchor_strong_2": 1.0,
        "anchor_high": 1.4,
    }
    bench_params: dict[str, tuple[float, float, int]] = {
        # (difficulty D_b, discrimination alpha_b, n_items)
        "GPQA diamond": (-0.05, 1.35, 198),
        "SWE-bench Verified": (0.20, 1.50, 500),
        "Terminal-Bench": (0.35, 1.25, 89),
        "MMLU-Pro": (-0.45, 1.40, 1000),
        "MATH-Level-5": (0.10, 1.55, 500),
        "LiveCodeBench": (0.15, 1.30, 400),
        "AIME-2024": (0.65, 1.45, 30),
        "FrontierMath": (1.10, 1.60, 150),
    }

    observations: list[BenchmarkObservation] = []
    for model_name, c_val in true_c.items():
        for bench_name, (d_val, alpha_val, n_items) in bench_params.items():
            logit = alpha_val * (c_val - d_val)
            prob = 1.0 / (1.0 + np.exp(-logit))
            # Quantize to valid empirical proportion k / n_items
            acc = float(np.round(prob * n_items) / n_items)
            acc = float(np.clip(acc, 0.0, 1.0))
            observations.append(
                BenchmarkObservation(
                    model_name=model_name,
                    benchmark=bench_name,
                    accuracy=acc,
                    n_items=n_items,
                )
            )
    return observations


def _parse_panel_rows(rows: Sequence[Mapping[str, Any]]) -> list[BenchmarkObservation]:
    observations: list[BenchmarkObservation] = []
    for row in rows:
        norm = {str(k).strip().lower(): v for k, v in row.items()}
        model_name = str(
            norm.get("model_name") or norm.get("model") or norm.get("model_id") or ""
        ).strip()
        benchmark = str(
            norm.get("benchmark") or norm.get("task") or norm.get("benchmark_name") or ""
        ).strip()
        raw_acc = norm.get("accuracy", norm.get("score", norm.get("raw_score")))
        if not model_name or not benchmark or raw_acc is None:
            continue
        acc = float(raw_acc)
        if acc > 1.0 and acc <= 100.0:
            acc = acc / 100.0
        n_raw = norm.get("n_items", norm.get("total", norm.get("n")))
        n_items = int(n_raw) if n_raw is not None else DEFAULT_BENCHMARK_N_ITEMS.get(benchmark, 100)
        observations.append(
            BenchmarkObservation(
                model_name=model_name,
                benchmark=benchmark,
                accuracy=float(np.clip(acc, 0.0, 1.0)),
                n_items=max(1, n_items),
            )
        )
    if not observations:
        raise ValueError("No valid benchmark observations parsed from reference panel")
    return observations


def load_eci_reference_panel(
    panel_path: str | Path | None = None,
) -> list[BenchmarkObservation]:
    """Load `epoch-research/eci-public` `benchmark_data.zip`, CSV, or JSON panel.

    When `panel_path` is `None`, returns the deterministic built-in anchor panel.
    """
    if panel_path is None:
        return build_default_reference_panel()

    path = Path(panel_path)
    if not path.exists():
        raise FileNotFoundError(f"ECI reference panel not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".zip":
        all_obs: list[BenchmarkObservation] = []
        with zipfile.ZipFile(path, "r") as zf:
            for member in sorted(zf.namelist()):
                if member.endswith("/"):
                    continue
                lower = member.lower()
                if lower.endswith(".csv"):
                    text = zf.read(member).decode("utf-8")
                    reader = csv.DictReader(io.StringIO(text))
                    all_obs.extend(_parse_panel_rows(list(reader)))
                elif lower.endswith(".json"):
                    data = json.loads(zf.read(member).decode("utf-8"))
                    if isinstance(data, list):
                        all_obs.extend(_parse_panel_rows(data))
                elif lower.endswith(".jsonl"):
                    text = zf.read(member).decode("utf-8")
                    rows = [json.loads(ln) for ln in text.splitlines() if ln.strip()]
                    all_obs.extend(_parse_panel_rows(rows))
        if not all_obs:
            raise ValueError(f"No CSV/JSON benchmark records found inside {path}")
        return all_obs

    if suffix == ".csv":
        with open(path, encoding="utf-8", newline="") as handle:
            return _parse_panel_rows(list(csv.DictReader(handle)))
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError(f"Expected JSON list in {path}")
        return _parse_panel_rows(data)
    if suffix == ".jsonl":
        rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return _parse_panel_rows(rows)

    raise ValueError(f"Unsupported ECI reference panel format: {path.suffix}")


def merge_stage_accuracies(
    reference_panel: Sequence[BenchmarkObservation],
    stage_accuracies: Mapping[str, Mapping[str, float]],
    benchmark_n_items: Mapping[str, int] | None = None,
    apply_guessing_correction: bool = False,
) -> list[BenchmarkObservation]:
    """Merge Stage 1-3 raw accuracies into the ECI reference panel without guessing subtraction.

    Raises `ValueError` if `apply_guessing_correction=True` (enforcing SPEC Section 6 Track 1:
    raw `0..1` accuracy passed directly to match `eci-public`'s native schema).
    """
    if apply_guessing_correction:
        raise ValueError(
            "Ad-hoc guessing subtraction (e.g. -0.25 on GPQA) is forbidden; "
            "pass raw 0..1 accuracies directly to match epoch-research/eci-public."
        )

    n_map = dict(DEFAULT_BENCHMARK_N_ITEMS)
    if benchmark_n_items is not None:
        n_map.update(benchmark_n_items)

    merged: dict[tuple[str, str], BenchmarkObservation] = {
        (obs.model_name, obs.benchmark): obs for obs in reference_panel
    }

    for model_name, bench_scores in stage_accuracies.items():
        for bench_name, acc in bench_scores.items():
            if not (0.0 <= float(acc) <= 1.0):
                raise ValueError(
                    f"Accuracy for ({model_name}, {bench_name}) must be in [0, 1], got {acc}"
                )
            n_items = int(n_map.get(bench_name, 100))
            merged[(model_name, bench_name)] = BenchmarkObservation(
                model_name=model_name,
                benchmark=bench_name,
                accuracy=float(acc),
                n_items=n_items,
            )

    return list(merged.values())


def _resolve_anchors(
    model_names: Sequence[str],
    anchor_models: tuple[str, str] | None,
    anchor_eci_values: tuple[float, float],
    c_estimates: NDArray[np.float64] | None = None,
) -> tuple[str, str]:
    _ = anchor_eci_values
    if anchor_models is not None:
        low_m, high_m = anchor_models
        if low_m in model_names and high_m in model_names and low_m != high_m:
            return low_m, high_m
        raise ValueError(f"Requested anchor models {anchor_models} not both present in panel")
    if "anchor_low" in model_names and "anchor_high" in model_names:
        return "anchor_low", "anchor_high"
    if len(model_names) < 2:
        raise ValueError("At least 2 models are required to anchor the ECI scale")
    # Fallback: sort non-stage models (or all models) by latent c_map so lower -> 100, higher -> 130
    non_stage = [m for m in model_names if not m.lower().startswith("stage")]
    pool = non_stage if len(non_stage) >= 2 else list(model_names)
    if c_estimates is not None:
        name_to_idx = {name: i for i, name in enumerate(model_names)}
        pool_sorted = sorted(pool, key=lambda name: float(c_estimates[name_to_idx[name]]))
        return pool_sorted[0], pool_sorted[-1]
    return pool[0], pool[-1]


def _affine_eci_draws(
    c_draws: NDArray[np.float64],
    low_idx: int,
    high_idx: int,
    eci_low: float,
    eci_high: float,
) -> NDArray[np.float64]:
    c_low = c_draws[:, low_idx : low_idx + 1]
    c_high = c_draws[:, high_idx : high_idx + 1]
    span = c_high - c_low
    # Prevent sign flip or near-zero denominator in degenerate draws
    safe_span = np.where(np.abs(span) < 1e-4, np.where(span >= 0, 1e-4, -1e-4), span)
    return eci_low + ((eci_high - eci_low) / safe_span) * (c_draws - c_low)


def _summarize_posterior_draws(
    backend: Literal["pymc_mcmc", "scipy_laplace"],
    model_names: list[str],
    bench_names: list[str],
    c_draws: NDArray[np.float64],
    d_mean: NDArray[np.float64],
    alpha_mean: NDArray[np.float64],
    anchor_models: tuple[str, str] | None,
    anchor_eci_values: tuple[float, float],
) -> ECIIRTResult:
    c_mean = np.mean(c_draws, axis=0)
    anchor_low, anchor_high = _resolve_anchors(
        model_names,
        anchor_models=anchor_models,
        anchor_eci_values=anchor_eci_values,
        c_estimates=c_mean,
    )
    low_idx = model_names.index(anchor_low)
    high_idx = model_names.index(anchor_high)
    eci_draws = _affine_eci_draws(
        c_draws,
        low_idx=low_idx,
        high_idx=high_idx,
        eci_low=anchor_eci_values[0],
        eci_high=anchor_eci_values[1],
    )

    models_out: dict[str, ModelECISummary] = {}
    for idx, name in enumerate(model_names):
        c_vec = c_draws[:, idx]
        e_vec = eci_draws[:, idx]
        q_low, q_high = np.percentile(e_vec, [2.5, 97.5])
        models_out[name] = ModelECISummary(
            model_name=name,
            latent_c_mean=float(np.mean(c_vec)),
            latent_c_sd=float(np.std(c_vec, ddof=1)),
            eci_mean=float(np.mean(e_vec)),
            eci_sd=float(np.std(e_vec, ddof=1)),
            eci_ci_low=float(q_low),
            eci_ci_high=float(q_high),
        )

    benches_out: dict[str, BenchmarkIRTParams] = {}
    for j, b_name in enumerate(bench_names):
        benches_out[b_name] = BenchmarkIRTParams(
            benchmark=b_name,
            difficulty_d=float(d_mean[j]),
            discrimination_alpha=float(alpha_mean[j]),
        )

    comparisons: dict[str, StageComparisonSummary] = {}
    name_to_idx = {name: i for i, name in enumerate(model_names)}
    for pair_key, (m_a, m_b) in (
        ("stage3_vs_stage1", ("stage3", "stage1")),
        ("stage2_vs_stage1", ("stage2", "stage1")),
        ("stage3_vs_stage2", ("stage3", "stage2")),
    ):
        if m_a in name_to_idx and m_b in name_to_idx:
            diff_vec = eci_draws[:, name_to_idx[m_a]] - eci_draws[:, name_to_idx[m_b]]
            d_low, d_high = np.percentile(diff_vec, [2.5, 97.5])
            prob_ok = float(np.mean(diff_vec >= -2.0))
            comparisons[pair_key] = StageComparisonSummary(
                model_a=m_a,
                model_b=m_b,
                diff_mean=float(np.mean(diff_vec)),
                diff_ci_low=float(d_low),
                diff_ci_high=float(d_high),
                prob_a_ge_b_minus_2=prob_ok,
            )

    return ECIIRTResult(
        backend=backend,
        anchor_models=(anchor_low, anchor_high),
        anchor_eci_values=anchor_eci_values,
        models=models_out,
        benchmarks=benches_out,
        comparisons=comparisons,
    )


def _fit_irt_scipy_laplace(
    model_names: list[str],
    bench_names: list[str],
    m_idx: NDArray[np.int64],
    b_idx: NDArray[np.int64],
    y_obs: NDArray[np.float64],
    n_obs: NDArray[np.float64],
    anchor_models: tuple[str, str] | None,
    anchor_eci_values: tuple[float, float],
    seed: int,
    n_posterior_draws: int,
) -> ECIIRTResult:
    """Pure NumPy/SciPy MAP + Laplace-approximation Bayesian 2PL IRT solver."""
    num_m = len(model_names)
    num_b = len(bench_names)
    dim = num_m + 2 * num_b

    prior_sd_c = 1.5
    prior_sd_d = 1.5
    prior_sd_u = 0.5

    def _unpack(theta: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        c = theta[:num_m]
        d = theta[num_m : num_m + num_b]
        u = theta[num_m + num_b :]
        return c, d, u

    def _neg_log_post_and_grad(theta: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        c, d, u = _unpack(theta)
        alpha = np.exp(np.clip(u, -4.0, 4.0))
        c_obs = c[m_idx]
        d_obs = d[b_idx]
        a_obs = alpha[b_idx]
        eta = a_obs * (c_obs - d_obs)

        # Stable sigmoid & softplus
        prob = 1.0 / (1.0 + np.exp(-np.clip(eta, -40.0, 40.0)))
        log_p = -np.logaddexp(0.0, -eta)
        log_1mp = -np.logaddexp(0.0, eta)

        ll = np.sum(n_obs * (y_obs * log_p + (1.0 - y_obs) * log_1mp))
        log_prior = -0.5 * (
            np.sum((c / prior_sd_c) ** 2)
            + np.sum((d / prior_sd_d) ** 2)
            + np.sum((u / prior_sd_u) ** 2)
            # Soft gauge anchor keeping mean(D) near 0
            + (np.mean(d) / 0.05) ** 2
        )
        nll_post = float(-(ll + log_prior))

        # Analytical gradient of negative log-posterior
        err = n_obs * (prob - y_obs)  # d(-ll)/d(eta)
        grad_c = c / (prior_sd_c**2)
        np.add.at(grad_c, m_idx, err * a_obs)

        grad_d = d / (prior_sd_d**2) + (np.mean(d) / (0.05**2 * num_b))
        np.add.at(grad_d, b_idx, -err * a_obs)

        grad_u = u / (prior_sd_u**2)
        np.add.at(grad_u, b_idx, err * eta)

        grad = np.concatenate([grad_c, grad_d, grad_u])
        return nll_post, grad

    x0 = np.zeros(dim, dtype=np.float64)
    bounds = [(-6.0, 6.0)] * (num_m + num_b) + [(-3.0, 3.0)] * num_b
    res = optimize.minimize(
        _neg_log_post_and_grad,
        x0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"ftol": 1e-11, "gtol": 1e-8, "maxiter": 1000},
    )
    theta_map = res.x

    # Central-difference Hessian of the negative log-posterior gradient
    eps = 1e-5
    hessian = np.zeros((dim, dim), dtype=np.float64)
    for k in range(dim):
        step = np.zeros(dim, dtype=np.float64)
        step[k] = eps
        _, g_plus = _neg_log_post_and_grad(theta_map + step)
        _, g_minus = _neg_log_post_and_grad(theta_map - step)
        hessian[:, k] = (g_plus - g_minus) / (2.0 * eps)

    hessian = 0.5 * (hessian + hessian.T)
    # Regularize lightly if near-singular
    eigvals = np.linalg.eigvalsh(hessian)
    min_eig = float(np.min(eigvals))
    if min_eig < 1e-4:
        hessian = hessian + (1e-4 - min_eig) * np.eye(dim, dtype=np.float64)

    cov = np.linalg.inv(hessian)
    cov = 0.5 * (cov + cov.T)

    rng = np.random.default_rng(seed)
    draws = rng.multivariate_normal(mean=theta_map, cov=cov, size=n_posterior_draws)
    c_draws = draws[:, :num_m]
    d_map = theta_map[num_m : num_m + num_b]
    alpha_map = np.exp(theta_map[num_m + num_b :])

    return _summarize_posterior_draws(
        backend="scipy_laplace",
        model_names=model_names,
        bench_names=bench_names,
        c_draws=c_draws,
        d_mean=d_map,
        alpha_mean=alpha_map,
        anchor_models=anchor_models,
        anchor_eci_values=anchor_eci_values,
    )


def _fit_irt_pymc(
    model_names: list[str],
    bench_names: list[str],
    m_idx: NDArray[np.int64],
    b_idx: NDArray[np.int64],
    y_obs: NDArray[np.float64],
    n_obs: NDArray[np.float64],
    anchor_models: tuple[str, str] | None,
    anchor_eci_values: tuple[float, float],
    seed: int,
    draws: int = 500,
    tune: int = 500,
    chains: int = 2,
) -> ECIIRTResult:
    """Full PyMC + ArviZ Bayesian MCMC 2PL IRT solver."""
    if sys.platform.startswith("win") and "PYTENSOR_FLAGS" not in os.environ:
        os.environ["PYTENSOR_FLAGS"] = "cxx="

    try:
        import pymc as pm  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "PyMC >= 5.27.0 is required for backend='pymc'. Install `iwapele[irt]` or use backend='laplace'."
        ) from exc

    k_obs = np.round(y_obs * n_obs).astype(np.int64)
    n_int = n_obs.astype(np.int64)
    num_m = len(model_names)
    num_b = len(bench_names)

    with pm.Model():
        c = pm.Normal("C", mu=0.0, sigma=1.5, shape=num_m)
        d_raw = pm.Normal("D_raw", mu=0.0, sigma=1.5, shape=num_b)
        d = pm.Deterministic("D", d_raw - pm.math.mean(d_raw))
        log_alpha = pm.Normal("log_alpha", mu=0.0, sigma=0.5, shape=num_b)
        alpha = pm.Deterministic("alpha", pm.math.exp(log_alpha))

        logit_p = alpha[b_idx] * (c[m_idx] - d[b_idx])
        pm.Binomial("obs", n=n_int, logit_p=logit_p, observed=k_obs)

        idata = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            cores=1,
            random_seed=seed,
            progressbar=False,
        )

    c_post = np.asarray(idata.posterior["C"]).reshape(-1, num_m)
    d_mean = np.asarray(idata.posterior["D"]).reshape(-1, num_b).mean(axis=0)
    alpha_mean = np.asarray(idata.posterior["alpha"]).reshape(-1, num_b).mean(axis=0)

    return _summarize_posterior_draws(
        backend="pymc_mcmc",
        model_names=model_names,
        bench_names=bench_names,
        c_draws=c_post,
        d_mean=d_mean,
        alpha_mean=alpha_mean,
        anchor_models=anchor_models,
        anchor_eci_values=anchor_eci_values,
    )


def pymc_irt_available() -> bool:
    """Return True if optional `pymc` and `arviz` dependencies can be imported."""
    if sys.platform.startswith("win") and "PYTENSOR_FLAGS" not in os.environ:
        os.environ["PYTENSOR_FLAGS"] = "cxx="
    try:
        import arviz  # type: ignore[import-not-found] # noqa: F401
        import pymc  # type: ignore[import-not-found] # noqa: F401

        return True
    except ImportError:
        return False


def fit_eci_irt(
    observations: Sequence[BenchmarkObservation],
    backend: Literal["auto", "pymc", "laplace"] = "auto",
    anchor_models: tuple[str, str] | None = None,
    anchor_eci_values: tuple[float, float] = (100.0, 130.0),
    seed: int = 42,
    n_posterior_draws: int = 4000,
) -> ECIIRTResult:
    """Fit 2PL Bayesian IRT ECI scores across reference anchors and evaluated stages."""
    if not observations:
        raise ValueError("observations must be non-empty")

    model_names = sorted({obs.model_name for obs in observations})
    bench_names = sorted({obs.benchmark for obs in observations})
    # Pre-validate explicit anchor_models or minimum model count
    _resolve_anchors(model_names, anchor_models, anchor_eci_values)

    m_map = {name: i for i, name in enumerate(model_names)}
    b_map = {name: j for j, name in enumerate(bench_names)}

    m_idx = np.array([m_map[obs.model_name] for obs in observations], dtype=np.int64)
    b_idx = np.array([b_map[obs.benchmark] for obs in observations], dtype=np.int64)
    y_obs = np.array([obs.accuracy for obs in observations], dtype=np.float64)
    n_obs = np.array([obs.n_items for obs in observations], dtype=np.float64)

    use_pymc = backend == "pymc" or (backend == "auto" and pymc_irt_available())
    if use_pymc:
        res_pymc = _fit_irt_pymc(
            model_names=model_names,
            bench_names=bench_names,
            m_idx=m_idx,
            b_idx=b_idx,
            y_obs=y_obs,
            n_obs=n_obs,
            anchor_models=anchor_models,
            anchor_eci_values=anchor_eci_values,
            seed=seed,
        )
        return _annotate_eci_coverage(res_pymc, model_names, m_idx)

    if backend not in ("auto", "laplace"):
        raise ValueError(f"Unknown ECI IRT backend: '{backend}'")

    res = _fit_irt_scipy_laplace(
        model_names=model_names,
        bench_names=bench_names,
        m_idx=m_idx,
        b_idx=b_idx,
        y_obs=y_obs,
        n_obs=n_obs,
        anchor_models=anchor_models,
        anchor_eci_values=anchor_eci_values,
        seed=seed,
        n_posterior_draws=n_posterior_draws,
    )
    return _annotate_eci_coverage(res, model_names, m_idx)


def _annotate_eci_coverage(res: ECIIRTResult, model_names: Sequence[str], m_idx: Any) -> ECIIRTResult:
    """Enforce Epoch AI §8.5 rule: official general ECI requires >= 4 eligible benchmarks per model."""
    counts = {i: 0 for i in range(len(model_names))}
    for mi in list(m_idx):
        counts[int(mi)] = counts.get(int(mi), 0) + 1
    min_b = min(counts.values()) if counts else 0
    warns: list[str] = []
    label: Literal["official_eci", "custom_composite"] = "official_eci"
    if len(res.benchmarks) < 4 or min_b < 4:
        label = "custom_composite"
        low = [model_names[i] for i, c in counts.items() if c < 4]
        warns.append(
            f"Fewer than 4 eligible benchmarks (total={len(res.benchmarks)}, min_per_model={min_b}, under={low[:5]}); "
            "labeled 'custom_composite' rather than official general ECI (Manuscript v2.0 §8.5)."
        )
    return res.model_copy(update={"coverage_label": label, "min_benchmarks_per_model": min_b, "coverage_warnings": tuple(warns)})


__all__ = [
    "BenchmarkIRTParams",
    "BenchmarkObservation",
    "DEFAULT_BENCHMARK_N_ITEMS",
    "ECIIRTResult",
    "ModelECISummary",
    "StageComparisonSummary",
    "build_default_reference_panel",
    "fit_eci_irt",
    "load_eci_reference_panel",
    "merge_stage_accuracies",
    "pymc_irt_available",
]
