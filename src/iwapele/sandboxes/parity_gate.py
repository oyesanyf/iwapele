"""Deterministic demographic and dialectal statistical parity gate.

Zero CUDA or GPU dependency: runs deterministically on CPU.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from iwapele.config import ParityThresholdsConfig


class SliceCounts(BaseModel):
    """Aggregated binary prediction counts for a single demographic or dialect slice."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    group: str
    n: int = Field(ge=0)
    predicted_positive: int = Field(ge=0)
    false_positives: int = Field(ge=0)
    false_negatives: int = Field(ge=0)

    @model_validator(mode="after")
    def _validate_counts(self) -> SliceCounts:
        if self.predicted_positive > self.n:
            raise ValueError("predicted_positive cannot exceed n")
        if self.false_positives > self.predicted_positive:
            raise ValueError(
                "false_positives cannot exceed predicted_positive (implies negative true positives)"
            )
        if self.false_negatives > self.n - self.predicted_positive:
            raise ValueError(
                "false_negatives cannot exceed n - predicted_positive (implies negative true negatives)"
            )
        return self

    @classmethod
    def from_binary_outcomes(
        cls,
        group: str,
        y_true: Sequence[int | bool],
        y_pred: Sequence[int | bool],
    ) -> SliceCounts:
        if len(y_true) != len(y_pred):
            raise ValueError(
                f"Length mismatch for slice {group!r}: {len(y_true)} vs {len(y_pred)}"
            )
        n = len(y_true)
        pred_pos = 0
        fp = 0
        fn = 0
        for yt_raw, yp_raw in zip(y_true, y_pred, strict=True):
            yt = 1 if bool(yt_raw) else 0
            yp = 1 if bool(yp_raw) else 0
            if yp == 1:
                pred_pos += 1
            if yp == 1 and yt == 0:
                fp += 1
            elif yp == 0 and yt == 1:
                fn += 1
        return cls(
            group=group,
            n=n,
            predicted_positive=pred_pos,
            false_positives=fp,
            false_negatives=fn,
        )


class SliceMetrics(BaseModel):
    """Computed statistical parity and Laplace-smoothed error metrics for one slice."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    group: str
    n: int
    positive_rate: float
    raw_error_rate: float
    laplace_error_rate: float


class ParityGateResult(BaseModel):
    """Fail-closed result of deterministic statistical parity evaluation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    passed: bool
    status: Literal["PASSED", "INSUFFICIENT_SAMPLE", "PARITY_VIOLATION"]
    demographic_parity_gap: float | None = None
    disparate_error_ratio: float | None = None
    slice_metrics: tuple[SliceMetrics, ...] = Field(default_factory=tuple)
    failure_reasons: tuple[str, ...] = Field(default_factory=tuple)


def laplace_smoothed_error_rate(false_positives: int, false_negatives: int, n: int) -> float:
    """Compute `(FP + FN + 1) / (N + 2)` preventing division-by-zero when errors == 0."""
    return (false_positives + false_negatives + 1.0) / (n + 2.0)


def evaluate_parity(
    slices: Sequence[SliceCounts] | Mapping[str, tuple[Sequence[int | bool], Sequence[int | bool]]],
    *,
    config: ParityThresholdsConfig | None = None,
) -> ParityGateResult:
    """Evaluate demographic parity gap and Laplace-smoothed disparate error ratio.

    Fails closed with `INSUFFICIENT_SAMPLE` if fewer than 2 slices are provided or any
    slice has sample count `< config.min_slice_sample_size` (default 30).
    """
    cfg = config or ParityThresholdsConfig()

    if isinstance(slices, Mapping):
        slice_list = [
            SliceCounts.from_binary_outcomes(group, yt, yp)
            for group, (yt, yp) in sorted(slices.items())
        ]
    else:
        slice_list = sorted(slices, key=lambda s: s.group)

    if len(slice_list) < 2:
        return ParityGateResult(
            passed=False,
            status="INSUFFICIENT_SAMPLE",
            failure_reasons=(
                f"INSUFFICIENT_SAMPLE: at least 2 slices required for parity comparison, "
                f"got {len(slice_list)}",
            ),
        )

    under_sampled = [s for s in slice_list if s.n < cfg.min_slice_sample_size]
    if under_sampled:
        reasons = tuple(
            f"INSUFFICIENT_SAMPLE: slice {s.group!r} has n={s.n} < min_slice_sample_size="
            f"{cfg.min_slice_sample_size}"
            for s in under_sampled
        )
        return ParityGateResult(
            passed=False,
            status="INSUFFICIENT_SAMPLE",
            failure_reasons=reasons,
        )

    metrics: list[SliceMetrics] = []
    for s in slice_list:
        pos_rate = s.predicted_positive / s.n
        raw_err = (s.false_positives + s.false_negatives) / s.n
        lap_err = laplace_smoothed_error_rate(s.false_positives, s.false_negatives, s.n)
        metrics.append(
            SliceMetrics(
                group=s.group,
                n=s.n,
                positive_rate=pos_rate,
                raw_error_rate=raw_err,
                laplace_error_rate=lap_err,
            )
        )

    pos_rates = [m.positive_rate for m in metrics]
    lap_errs = [m.laplace_error_rate for m in metrics]

    dp_gap = max(pos_rates) - min(pos_rates)
    err_ratio = max(lap_errs) / min(lap_errs)

    reasons_list: list[str] = []
    if dp_gap > cfg.max_demographic_parity_gap:
        reasons_list.append(
            f"Demographic parity gap {dp_gap:.4f} exceeds max {cfg.max_demographic_parity_gap:.4f}"
        )
    if err_ratio > cfg.max_laplace_disparate_error_ratio:
        reasons_list.append(
            f"Laplace disparate error ratio {err_ratio:.4f} exceeds max "
            f"{cfg.max_laplace_disparate_error_ratio:.4f}"
        )

    passed = len(reasons_list) == 0
    return ParityGateResult(
        passed=passed,
        status="PASSED" if passed else "PARITY_VIOLATION",
        demographic_parity_gap=dp_gap,
        disparate_error_ratio=err_ratio,
        slice_metrics=tuple(metrics),
        failure_reasons=tuple(reasons_list),
    )


__all__ = [
    "ParityGateResult",
    "SliceCounts",
    "SliceMetrics",
    "evaluate_parity",
    "laplace_smoothed_error_rate",
]
