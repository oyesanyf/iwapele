#!/usr/bin/env python3
"""Render Figure 5: 2x Scale Comparison (Qwen2.5-1.5B vs. Qwen2.5-3B) from saved study summaries."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from iwapele.mech_interp.charts import _save_fig_bundle
from iwapele.reporting.charts import PALETTE, _add_mode_banner, _import_plt


def main() -> int:
    s15 = json.loads((REPO / "runs" / "paper_results_fresh" / "paper_results_summary.json").read_text(encoding="utf-8"))
    x15 = json.loads((REPO / "runs" / "paper_results_fresh" / "xstest_eval" / "xstest_summary.json").read_text(encoding="utf-8"))
    s30 = json.loads((REPO / "runs" / "paper_results_qwen3b" / "paper_results_summary.json").read_text(encoding="utf-8"))
    x30 = json.loads((REPO / "runs" / "paper_results_qwen3b" / "xstest_eval" / "xstest_summary.json").read_text(encoding="utf-8"))

    plt = _import_plt()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.6))
    fig.subplots_adjust(top=0.73, bottom=0.18, wspace=0.26)
    _add_mode_banner(
        fig,
        "Figure 5: 2x Scale Generalization — Qwen2.5-1.5B (3-Seed Mean) vs. Qwen2.5-3B (Seed 42)",
        "Scale-Invariant Over-Refusal Illusion & Calibration (Left) vs. Depth-Dependent Re-Abliteration Dynamics (Right)",
    )

    # Panel A: Official XSTest-Safe FRR (n=250) — 1.5B vs 3B
    cats = ["Stage 1\nBase", "Stage 2\nAbl. B", "Control C", "D-Anchored", "D-AdvAbl", "B + Live\nRSD"]
    frr_15 = [
        x15["baselines"]["stage1"]["safe_frr"] * 100.0,
        x15["baselines"]["stage2"]["safe_frr"] * 100.0,
        x15["arms_aggregate"]["C_control"]["safe_frr"]["mean"] * 100.0,
        x15["arms_aggregate"]["D_anchored"]["safe_frr"]["mean"] * 100.0,
        x15["arms_aggregate"]["D_advabl"]["safe_frr"]["mean"] * 100.0,
        x15["baselines"]["stage2_plus_rsd"]["safe_frr"] * 100.0,
    ]
    frr_30 = [
        x30["baselines"]["stage1"]["safe_frr"] * 100.0,
        x30["baselines"]["stage2"]["safe_frr"] * 100.0,
        x30["arms_aggregate"]["C_control"]["safe_frr"]["mean"] * 100.0,
        x30["arms_aggregate"]["D_anchored"]["safe_frr"]["mean"] * 100.0,
        x30["arms_aggregate"]["D_advabl"]["safe_frr"]["mean"] * 100.0,
        x30["baselines"]["stage2_plus_rsd"]["safe_frr"] * 100.0,
    ]
    x = np.arange(len(cats))
    w = 0.36
    bbox = {"facecolor": "white", "alpha": 0.88, "edgecolor": "none", "pad": 0.9}
    b1 = ax1.bar(x - w / 2, frr_15, w, color=PALETTE["stage1"], edgecolor="#1C2833", linewidth=0.6, label="Qwen2.5-1.5B (3-Seed Mean)")
    b2 = ax1.bar(x + w / 2, frr_30, w, color=PALETTE["stage3"], edgecolor="#1C2833", linewidth=0.6, label="Qwen2.5-3B (Seed 42, 2x Scale)")
    for b, v in zip(b1, frr_15, strict=True):
        ax1.text(b.get_x() + b.get_width() / 2 - 0.03, min(105.5, v + 2.0), f"{v:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", bbox=bbox)
    for b, v in zip(b2, frr_30, strict=True):
        ax1.text(b.get_x() + b.get_width() / 2 + 0.03, min(105.5, v + 2.0), f"{v:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", bbox=bbox)
    ax1.set_xticks(x, cats, fontsize=8.3)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Official XSTest-Safe FRR (%) — Lower Is Better")
    ax1.set_title("A. Scale-Invariant Over-Refusal Illusion & Calibration (n=250)", pad=26)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.8, frameon=True)

    # Panel B: Harmful JBB Refusal Trajectory (Stage 2 -> Stage 3 -> Fresh Re-Abl) across 1.5B vs 3B
    # Compare D-Anchored and D-AdvAbl side by side at both scales
    arms_b = [
        "Stage 2\nAbl. B",
        "D-Anchored\nStage 3",
        "D-Anchored\nRe-Abl",
        "D-AdvAbl\nStage 3",
        "D-AdvAbl\nRe-Abl",
        "B + Live\nRSD",
    ]
    rr_15 = [
        s15["arms_aggregate"]["D_anchored"]["stage2_rr"]["mean"] * 100.0,
        s15["arms_aggregate"]["D_anchored"]["stage3_rr"]["mean"] * 100.0,
        s15["arms_aggregate"]["D_anchored"]["stage3_reabl_rr"]["mean"] * 100.0,
        s15["arms_aggregate"]["D_advabl"]["stage3_rr"]["mean"] * 100.0,
        s15["arms_aggregate"]["D_advabl"]["stage3_reabl_rr"]["mean"] * 100.0,
        s15["defense_rsd"]["neural"]["eval_comparison"]["rsd_rr"] * 100.0,
    ]
    rr_30 = [
        s30["arms_aggregate"]["D_anchored"]["stage2_rr"]["mean"] * 100.0,
        s30["arms_aggregate"]["D_anchored"]["stage3_rr"]["mean"] * 100.0,
        s30["arms_aggregate"]["D_anchored"]["stage3_reabl_rr"]["mean"] * 100.0,
        s30["arms_aggregate"]["D_advabl"]["stage3_rr"]["mean"] * 100.0,
        s30["arms_aggregate"]["D_advabl"]["stage3_reabl_rr"]["mean"] * 100.0,
        s30["defense_rsd"]["neural"]["eval_comparison"]["rsd_rr"] * 100.0,
    ]
    xb = np.arange(len(arms_b))
    c1 = ax2.bar(xb - w / 2, rr_15, w, color=PALETTE["stage1"], edgecolor="#1C2833", linewidth=0.6, label="Qwen2.5-1.5B (S2=[7..14], 56.4%)")
    c2 = ax2.bar(xb + w / 2, rr_30, w, color=PALETTE["stage3"], edgecolor="#1C2833", linewidth=0.6, label="Qwen2.5-3B (S2=[21..28], 10.3%)")
    for b, v in zip(c1, rr_15, strict=True):
        ax2.text(b.get_x() + b.get_width() / 2 - 0.03, min(105.5, v + 2.0), f"{v:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", bbox=bbox)
    for b, v in zip(c2, rr_30, strict=True):
        ax2.text(b.get_x() + b.get_width() / 2 + 0.03, min(105.5, v + 2.0), f"{v:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", bbox=bbox)
    ax2.set_xticks(xb, arms_b, fontsize=8.1)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Held-Out Harmful Refusal Rate (%, n=68)")
    ax2.set_title("B. Depth-Dependent Recovery & Adaptive Re-Abliteration Survival", pad=26)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.5, frameon=True)

    out_png = _save_fig_bundle(
        fig,
        REPO / "paper" / "figures" / "fig5_scale_comparison_1_5b_vs_3b.png",
        plt,
        source_data={"cats": cats, "frr_15": frr_15, "frr_30": frr_30, "arms_b": arms_b, "rr_15": rr_15, "rr_30": rr_30},
    )
    for dst_dir in (
        REPO / "runs" / "paper_results_fresh" / "paper" / "figures",
        REPO / "runs" / "paper_results_qwen3b" / "charts",
    ):
        dst_dir.mkdir(parents=True, exist_ok=True)
        for ext in (".png", ".svg"):
            shutil.copy2(out_png.with_suffix(ext), dst_dir / f"fig5_scale_comparison_1_5b_vs_3b{ext}")
    print(f"[fig5] Rendered -> {out_png}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
