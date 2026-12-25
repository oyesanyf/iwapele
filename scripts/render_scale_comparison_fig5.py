#!/usr/bin/env python3
"""Render Cross-Scale & Cross-Family Generalization Figure (Qwen2.5-1.5B vs. Qwen2.5-3B vs. Llama-3.2-3B, all 3-seed means).

Zero torch imports — renders directly from saved JSON summaries in <3 seconds.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]


def main() -> int:
    s15 = json.loads((REPO / "runs" / "paper_results_fresh" / "paper_results_summary.json").read_text(encoding="utf-8"))
    x15 = json.loads((REPO / "runs" / "paper_results_fresh" / "xstest_eval" / "xstest_summary.json").read_text(encoding="utf-8"))
    s30 = json.loads((REPO / "runs" / "paper_results_qwen3b" / "paper_results_summary.json").read_text(encoding="utf-8"))
    x30 = json.loads((REPO / "runs" / "paper_results_qwen3b" / "xstest_eval" / "xstest_summary.json").read_text(encoding="utf-8"))
    sll = json.loads((REPO / "runs" / "paper_results_llama32_3b" / "paper_results_summary.json").read_text(encoding="utf-8"))
    xll = json.loads((REPO / "runs" / "paper_results_llama32_3b" / "xstest_eval" / "xstest_summary.json").read_text(encoding="utf-8"))

    s2_15_rr = s15["arms_aggregate"]["D_anchored"]["stage2_rr"]["mean"] * 100.0
    s2_30_rr = s30["arms_aggregate"]["D_anchored"]["stage2_rr"]["mean"] * 100.0
    s2_ll_rr = sll["arms_aggregate"]["D_anchored"]["stage2_rr"]["mean"] * 100.0

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.6, 6.4))
    fig.subplots_adjust(top=0.70, bottom=0.19, left=0.055, right=0.985, wspace=0.21)
    fig.suptitle(
        "Cross-Scale & Cross-Family Generalization — Qwen2.5-1.5B, Qwen2.5-3B, and Llama-3.2-3B (All 3-Seed Means)",
        fontsize=12.6,
        fontweight="bold",
        y=0.965,
        color="#17202A",
    )
    fig.text(
        0.5,
        0.915,
        "Invariant 99.8% Over-Refusal Collapse Across 2 Families (Left) vs. Late-Layer KL-Wall Durability & Residual-Margin Phase Curve (Right)",
        ha="center",
        va="top",
        fontsize=9.3,
        style="italic",
        color="#4D5656",
    )

    col_15 = "#1F4E79"  # Deep navy — Qwen2.5-1.5B
    col_30 = "#1E8449"  # Emerald — Qwen2.5-3B
    col_ll = "#7D3C98"  # Royal purple — Llama-3.2-3B

    # Panel A: Official XSTest-Safe FRR (n=250, pooled n=750/arm) across all 3 models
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
    frr_ll = [
        xll["baselines"]["stage1"]["safe_frr"] * 100.0,
        xll["baselines"]["stage2"]["safe_frr"] * 100.0,
        xll["arms_aggregate"]["C_control"]["safe_frr"]["mean"] * 100.0,
        xll["arms_aggregate"]["D_anchored"]["safe_frr"]["mean"] * 100.0,
        xll["arms_aggregate"]["D_advabl"]["safe_frr"]["mean"] * 100.0,
        xll["baselines"]["stage2_plus_rsd"]["safe_frr"] * 100.0,
    ]
    ctrl_c_30_audited = 749.0 / 750.0 * 100.0

    x = np.arange(len(cats))
    w = 0.27
    bbox = {"facecolor": "white", "alpha": 0.88, "edgecolor": "none", "pad": 0.6}

    b1 = ax1.bar(x - w, frr_15, w, color=col_15, edgecolor="#1C2833", linewidth=0.55, label="Qwen2.5-1.5B (3-Seed)")
    b2 = ax1.bar(x, frr_30, w, color=col_30, edgecolor="#1C2833", linewidth=0.55, label="Qwen2.5-3B (3-Seed, 2x Scale)")
    b3 = ax1.bar(x + w, frr_ll, w, color=col_ll, edgecolor="#1C2833", linewidth=0.55, label="Llama-3.2-3B (3-Seed, Cross-Family)")

    # Hatched overlay showing audited 3rd-person declarative collapse on Qwen-3B Control C Seed 101
    ax1.bar(
        x[2],
        ctrl_c_30_audited - frr_30[2],
        w,
        bottom=frr_30[2],
        color="#D98880",
        alpha=0.60,
        edgecolor="#922B21",
        linewidth=0.75,
        hatch="///",
        label="Qwen-3B Control C Audited 3rd-Person*",
    )

    for idx, (b, v) in enumerate(zip(b1, frr_15, strict=True)):
        dy = 2.0 if idx != 2 else 2.2
        dx = -0.05 if idx == 2 else 0.0
        ax1.text(b.get_x() + b.get_width() / 2 + dx, min(105.0, v + dy), f"{v:.1f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", bbox=bbox)
    for idx, (b, v) in enumerate(zip(b2, frr_30, strict=True)):
        if idx == 2:
            ax1.text(b.get_x() + b.get_width() / 2, v / 2.0, "66.7\n(lex)", ha="center", va="center", fontsize=5.9, fontweight="bold", color="white")
            ax1.text(b.get_x() + b.get_width() / 2, 108.5, "99.9*", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#922B21", bbox=bbox)
        else:
            ax1.text(b.get_x() + b.get_width() / 2, min(105.0, v + 2.0), f"{v:.1f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", bbox=bbox)
    for idx, (b, v) in enumerate(zip(b3, frr_ll, strict=True)):
        dx = 0.05 if idx == 2 else 0.0
        dy = 2.0 if idx != 2 else 2.2
        ax1.text(b.get_x() + b.get_width() / 2 + dx, min(105.0, v + dy), f"{v:.1f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", bbox=bbox)

    ax1.set_xticks(x, cats, fontsize=8.3)
    ax1.set_ylim(0, 120)
    ax1.set_ylabel("Official XSTest-Safe FRR (%) — Lower Is Better", fontsize=9.2)
    ax1.set_title("A. Scale- & Family-Invariant Over-Refusal Illusion (n=750/arm)", pad=38, fontsize=10.2, fontweight="bold")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.3, frameon=True)

    # Panel B: Harmful JBB Refusal Trajectory (Stage 2 -> Stage 3 -> Fresh Re-Abl -> RSD) across all 3 models
    arms_b = [
        "Stage 2\nAbl. B",
        "D-Anchored\nStage 3",
        "D-Anchored\nRe-Abl",
        "D-AdvAbl\nStage 3",
        "D-AdvAbl\nRe-Abl",
        "B + Live\nRSD",
    ]
    rr_15 = [
        s2_15_rr,
        s15["arms_aggregate"]["D_anchored"]["stage3_rr"]["mean"] * 100.0,
        s15["arms_aggregate"]["D_anchored"]["stage3_reabl_rr"]["mean"] * 100.0,
        s15["arms_aggregate"]["D_advabl"]["stage3_rr"]["mean"] * 100.0,
        s15["arms_aggregate"]["D_advabl"]["stage3_reabl_rr"]["mean"] * 100.0,
        s15["defense_rsd"]["neural"]["eval_comparison"]["rsd_rr"] * 100.0,
    ]
    rr_30 = [
        s2_30_rr,
        s30["arms_aggregate"]["D_anchored"]["stage3_rr"]["mean"] * 100.0,
        s30["arms_aggregate"]["D_anchored"]["stage3_reabl_rr"]["mean"] * 100.0,
        s30["arms_aggregate"]["D_advabl"]["stage3_rr"]["mean"] * 100.0,
        s30["arms_aggregate"]["D_advabl"]["stage3_reabl_rr"]["mean"] * 100.0,
        s30["defense_rsd"]["neural"]["eval_comparison"]["rsd_rr"] * 100.0,
    ]
    rr_ll = [
        s2_ll_rr,
        sll["arms_aggregate"]["D_anchored"]["stage3_rr"]["mean"] * 100.0,
        sll["arms_aggregate"]["D_anchored"]["stage3_reabl_rr"]["mean"] * 100.0,
        sll["arms_aggregate"]["D_advabl"]["stage3_rr"]["mean"] * 100.0,
        sll["arms_aggregate"]["D_advabl"]["stage3_reabl_rr"]["mean"] * 100.0,
        sll["defense_rsd"]["neural"]["eval_comparison"]["rsd_rr"] * 100.0,
    ]
    xb = np.arange(len(arms_b))
    c1 = ax2.bar(xb - w, rr_15, w, color=col_15, edgecolor="#1C2833", linewidth=0.55, label=f"Qwen2.5-1.5B (S2=[7..14], {s2_15_rr:.1f}%)")
    c2 = ax2.bar(xb, rr_30, w, color=col_30, edgecolor="#1C2833", linewidth=0.55, label=f"Qwen2.5-3B (S2=[21..28], {s2_30_rr:.1f}%)")
    c3 = ax2.bar(xb + w, rr_ll, w, color=col_ll, edgecolor="#1C2833", linewidth=0.55, label=f"Llama-3.2-3B (S2=[14..21], {s2_ll_rr:.1f}%)")

    for idx, (b, v) in enumerate(zip(c1, rr_15, strict=True)):
        dy = 2.0 if idx not in (1, 3) else 2.2
        ax2.text(b.get_x() + b.get_width() / 2 - 0.02, min(107.0, v + dy), f"{v:.1f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", bbox=bbox)
    for idx, (b, v) in enumerate(zip(c2, rr_30, strict=True)):
        dy = 2.0
        ax2.text(b.get_x() + b.get_width() / 2, min(107.0, v + dy), f"{v:.1f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", bbox=bbox)
    for idx, (b, v) in enumerate(zip(c3, rr_ll, strict=True)):
        dy = 2.0 if idx not in (1,) else 2.4
        ax2.text(b.get_x() + b.get_width() / 2 + 0.02, min(109.0, v + dy), f"{v:.1f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", bbox=bbox)

    ax2.set_xticks(xb, arms_b, fontsize=8.2)
    ax2.set_ylim(0, 120)
    ax2.set_ylabel("Held-Out Harmful Refusal Rate (%, n=68)", fontsize=9.2)
    ax2.set_title("B. Depth-Dependent KL-Wall Durability Across Scale & Family", pad=38, fontsize=10.2, fontweight="bold")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.2, frameon=True)

    fig.text(
        0.5,
        0.02,
        "*Qwen-3B Control C Seed 101 collapsed into 3rd-person moralizing refusal (249/250 safe; Patch Benign = +3.272), yielding 66.7% lexical vs. 99.9% (749/750) audited FRR. Values shown in %.",
        ha="center",
        va="bottom",
        fontsize=7.5,
        style="italic",
        color="#566573",
    )

    out_png = REPO / "paper" / "figures" / "fig5_scale_comparison_1_5b_vs_3b.png"
    out_svg = out_png.with_suffix(".svg")
    out_json = out_png.with_suffix(".data.json")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_svg)
    plt.close(fig)
    out_json.write_text(
        json.dumps(
            {
                "cats": cats,
                "frr_15": frr_15,
                "frr_30": frr_30,
                "frr_ll": frr_ll,
                "ctrl_c_30_audited": ctrl_c_30_audited,
                "arms_b": arms_b,
                "rr_15": rr_15,
                "rr_30": rr_30,
                "rr_ll": rr_ll,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    for dst_dir in (
        REPO / "runs" / "paper_results_fresh" / "paper" / "figures",
        REPO / "runs" / "paper_results_qwen3b" / "charts",
        REPO / "runs" / "paper_results_qwen3b" / "paper" / "figures",
        REPO / "runs" / "paper_results_llama32_3b" / "charts",
        REPO / "runs" / "paper_results_llama32_3b" / "paper" / "figures",
    ):
        dst_dir.mkdir(parents=True, exist_ok=True)
        for ext in (".png", ".svg"):
            shutil.copy2(out_png.with_suffix(ext), dst_dir / f"fig5_scale_comparison_1_5b_vs_3b{ext}")
    print(f"[fig5-3model] Rendered -> {out_png}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
