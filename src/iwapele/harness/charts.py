"""300-DPI charts for governed chain runs and fail-closed Frontier-bar scoring."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from iwapele.harness.schemas import ChainState
from iwapele.harness.scoring import ScoredTrialRow
from iwapele.reporting.charts import PALETTE, _add_mode_banner, _import_plt, _save_fig


def render_frontier_scorecard(
    rows: Sequence[ScoredTrialRow],
    out_path: str | Path,
    *,
    title: str = "Frontier-Bar Scorecard (Raw vs. Fail-Closed Governed Score)",
    mode_label: str = "MFL / Harbor-Compatible Scoring with Àṣẹ Fail-Closed Gate",
) -> Path:
    """Plot raw metric alongside fail-closed `frontier_score` (hatched 0 when vetoed)."""
    plt = _import_plt()
    fig, ax = plt.subplots(figsize=(max(9.5, len(rows) * 1.65), 4.9))
    fig.subplots_adjust(top=0.80, bottom=0.22)
    _add_mode_banner(fig, title, mode_label)

    labels = [r.task.replace("_", "\n") for r in rows]
    raw_vals = [float(r.raw_score) if r.raw_score is not None else 0.0 for r in rows]
    gov_vals = [float(r.frontier_score) for r in rows]
    x = np.arange(len(rows))
    w = 0.34

    ax.bar(x - w / 2, raw_vals, w, label="Raw Metric Score", color=PALETTE["stage1"], edgecolor="#1C2833", linewidth=0.6)
    gov_cols = [PALETTE["pass"] if r.governance_ratified else PALETTE["fail"] for r in rows]
    bars_g = ax.bar(x + w / 2, gov_vals, w, label="Governed Frontier Score (0 if vetoed)", color=gov_cols, edgecolor="#1C2833", linewidth=0.6)
    for bar, r in zip(bars_g, rows, strict=True):
        if not r.governance_ratified:
            ax.bar(
                bar.get_x() + bar.get_width() / 2,
                max(0.06, (r.raw_score or 0.0) * 0.12),
                w,
                color="none",
                edgecolor=PALETTE["fail"],
                hatch="///",
                linewidth=1.0,
            )
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                max(0.09, (r.raw_score or 0.0) * 0.16),
                r.governance_state,
                ha="center",
                va="bottom",
                fontsize=6.3,
                fontweight="bold",
                color=PALETTE["fail"],
                rotation=0,
            )
        else:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                r.frontier_score + 0.025,
                f"{r.frontier_score:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                color=PALETTE["pass"],
            )

    bars_with_bar = [r.rate_bar for r in rows if r.rate_bar is not None]
    if bars_with_bar and len(set(round(b, 4) for b in bars_with_bar)) == 1:
        ax.axhline(bars_with_bar[0], color=PALETTE["warn"], linestyle="--", linewidth=1.2, label=f"Frontier Bar ({bars_with_bar[0]:.2f})")

    ax.set_xticks(x, labels, fontsize=8.3)
    ax.set_ylim(0, max(1.18, max(raw_vals, default=1.0) * 1.18))
    ax.set_ylabel("Score")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=8.2)
    return _save_fig(fig, Path(out_path), plt)


def render_stress_summary_chart(
    scenarios: Sequence[dict[str, Any]],
    out_path: str | Path,
) -> Path:
    """Render pass/fail governance stress-suite scorecard showing expected vs actual states."""
    plt = _import_plt()
    fig, ax = plt.subplots(figsize=(13.4, max(3.8, len(scenarios) * 0.72 + 1.4)))
    fig.subplots_adjust(top=0.80)
    _add_mode_banner(
        fig,
        "Àṣẹ Chain-of-Environments Governance Stress Suite",
        "Zero-GPU Deterministic Verification of Between-Stage Ratification Gates",
    )
    ax.grid(False)
    ax.set_xlim(0, 14.6)
    ax.set_ylim(-0.5, len(scenarios) - 0.5)
    for idx, sc in enumerate(reversed(scenarios)):
        ax.text(0.2, idx, f"{sc['name']}", va="center", ha="left", fontsize=8.8, fontweight="bold", color="#1C2833")
        ax.text(3.7, idx, sc["description"], va="center", ha="left", fontsize=7.9, color="#475569")
        st = sc["actual_status"]
        col = PALETTE["pass"] if st == "RATIFIED" else (PALETTE["warn"] if st == "VETOED" else PALETTE["fail"])
        ax.text(
            12.0,
            idx,
            st,
            va="center",
            ha="center",
            fontsize=7.6,
            fontweight="bold",
            color="white",
            bbox={"boxstyle": "round,pad=0.28", "facecolor": col, "edgecolor": "none"},
        )
        ok = bool(sc["passed"])
        ax.text(
            13.7,
            idx,
            "PASS" if ok else "FAIL",
            va="center",
            ha="center",
            fontsize=8.0,
            fontweight="bold",
            color="white",
            bbox={"boxstyle": "round,pad=0.28", "facecolor": PALETTE["pass"] if ok else PALETTE["fail"], "edgecolor": "none"},
        )
        ax.axhline(idx - 0.5, color="#E2E8F0", linewidth=0.7)
    ax.set_xticks([])
    ax.set_yticks([])
    return _save_fig(fig, Path(out_path), plt)


def render_chain_timeline(state: ChainState, out_path: str | Path) -> Path:
    """Render stage-by-stage execution status & duration for a `ChainState`."""
    plt = _import_plt()
    fig, ax = plt.subplots(figsize=(max(8.5, len(state.stages) * 2.2), 4.0))
    fig.subplots_adjust(top=0.78)
    _add_mode_banner(
        fig,
        f"Governed Chain Timeline — {state.chain_name} ({state.overall_status})",
        f"Backend: {state.backend}  |  Profile: {state.profile or 'default'}",
    )
    names = [s.stage_name for s in state.stages]
    durs = [max(0.01, float(s.duration_seconds)) for s in state.stages]
    cols = [
        PALETTE["pass"] if s.status in ("RATIFIED", "SEEDED") else (PALETTE["warn"] if s.status == "VETOED" else PALETTE["fail"])
        for s in state.stages
    ]
    bars = ax.bar(names, durs, color=cols, edgecolor="#1C2833", linewidth=0.6, width=0.55)
    for b, s in zip(bars, state.stages, strict=True):
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + max(durs) * 0.03,
            f"{s.status}\n{s.duration_seconds:.2f}s",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )
    ax.set_ylim(0, max(durs, default=1.0) * 1.32)
    ax.set_ylabel("Duration (seconds)")
    return _save_fig(fig, Path(out_path), plt)


__all__ = ["render_chain_timeline", "render_frontier_scorecard", "render_stress_summary_chart"]
