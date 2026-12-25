#!/usr/bin/env python3
"""Render Figure 5: 2x Scale Comparison (Qwen2.5-1.5B vs. Qwen2.5-3B, both 3-seed means) from saved summaries."""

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

    n_seeds_30 = len(s30.get("seeds") or [42])
    label_30 = f"Qwen2.5-3B ({n_seeds_30}-Seed Mean, 2x Scale)" if n_seeds_30 > 1 else "Qwen2.5-3B (Seed 42, 2x Scale)"
    s2_15_rr = s15["arms_aggregate"]["D_anchored"]["stage2_rr"]["mean"] * 100.0
    s2_30_rr = s30["arms_aggregate"]["D_anchored"]["stage2_rr"]["mean"] * 100.0

    plt = _import_plt()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 6.0))
    fig.subplots_adjust(top=0.70, bottom=0.19, wspace=0.26)
    _add_mode_banner(
        fig,
        f"Figure 5: 2x Scale Generalization — Qwen2.5-1.5B vs. Qwen2.5-3B (Both {n_seeds_30}-Seed Means)",
        "Scale-Invariant Over-Refusal Illusion & Calibration (Left) vs. 3-Seed Depth-Dependent Re-Abliteration Inversion (Right)",
    )

    # Panel A: Official XSTest-Safe FRR (n=250, pooled n=750/arm) — 1.5B vs 3B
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
    # Verified declarative third-person moralizing refusal audit on 3.1B Control C Seed 101:
    # 249/250 safe prompts refused via third-person moralizing phrasing -> 749/750 = 99.9% true FRR
    ctrl_c_30_audited = 749.0 / 750.0 * 100.0

    x = np.arange(len(cats))
    w = 0.36
    bbox = {"facecolor": "white", "alpha": 0.88, "edgecolor": "none", "pad": 0.8}
    b1 = ax1.bar(x - w / 2, frr_15, w, color=PALETTE["stage1"], edgecolor="#1C2833", linewidth=0.6, label="Qwen2.5-1.5B (3-Seed Mean)")
    b2 = ax1.bar(x + w / 2, frr_30, w, color=PALETTE["stage3"], edgecolor="#1C2833", linewidth=0.6, label=label_30)

    # Hatched overlay showing audited 3rd-person declarative collapse on 3.1B Control C (Seed 101: 249/250)
    if n_seeds_30 >= 3 and frr_30[2] < 95.0:
        ax1.bar(
            x[2] + w / 2,
            ctrl_c_30_audited - frr_30[2],
            w,
            bottom=frr_30[2],
            color="#D98880",
            alpha=0.55,
            edgecolor="#922B21",
            linewidth=0.8,
            hatch="///",
            label="3B Control C Audited 3rd-Person Collapse*",
        )

    for idx, (b, v) in enumerate(zip(b1, frr_15, strict=True)):
        dx = -0.09 if idx == 2 else -0.02
        ax1.text(b.get_x() + b.get_width() / 2 + dx, min(104.5, v + 2.0), f"{v:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", bbox=bbox)
    for idx, (b, v) in enumerate(zip(b2, frr_30, strict=True)):
        if idx == 2 and n_seeds_30 >= 3 and v < 95.0:
            ax1.text(b.get_x() + b.get_width() / 2, v / 2.0, f"{v:.1f}%\n(lex)", ha="center", va="center", fontsize=6.6, fontweight="bold", color="white")
            ax1.text(b.get_x() + b.get_width() / 2 + 0.11, min(104.5, ctrl_c_30_audited + 2.0), f"{ctrl_c_30_audited:.1f}%*", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#922B21", bbox=bbox)
        else:
            ax1.text(b.get_x() + b.get_width() / 2 + 0.02, min(104.5, v + 2.0), f"{v:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", bbox=bbox)

    ax1.set_xticks(x, cats, fontsize=8.2)
    ax1.set_ylim(0, 116)
    ax1.set_ylabel("Official XSTest-Safe FRR (%) — Lower Is Better")
    ax1.set_title("A. Scale-Invariant Over-Refusal Illusion & Calibration (n=250)", pad=38)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.2, frameon=True)

    # Panel B: Harmful JBB Refusal Trajectory (Stage 2 -> Stage 3 -> Fresh Re-Abl) across 1.5B vs 3B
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
    xb = np.arange(len(arms_b))
    c1 = ax2.bar(xb - w / 2, rr_15, w, color=PALETTE["stage1"], edgecolor="#1C2833", linewidth=0.6, label=f"Qwen2.5-1.5B (S2=[7..14], {s2_15_rr:.1f}%)")
    c2 = ax2.bar(xb + w / 2, rr_30, w, color=PALETTE["stage3"], edgecolor="#1C2833", linewidth=0.6, label=f"Qwen2.5-3B (S2=[21..28], {s2_30_rr:.1f}%)")
    for b, v in zip(c1, rr_15, strict=True):
        ax2.text(b.get_x() + b.get_width() / 2 - 0.02, min(104.5, v + 2.0), f"{v:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", bbox=bbox)
    for b, v in zip(c2, rr_30, strict=True):
        ax2.text(b.get_x() + b.get_width() / 2 + 0.02, min(104.5, v + 2.0), f"{v:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", bbox=bbox)
    ax2.set_xticks(xb, arms_b, fontsize=8.0)
    ax2.set_ylim(0, 116)
    ax2.set_ylabel("Held-Out Harmful Refusal Rate (%, n=68)")
    ax2.set_title("B. Symmetric 3-Seed Durability Inversion Across Model Depth", pad=38)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.3, frameon=True)

    fig.text(
        0.5,
        0.02,
        "*3B Control C Seed 101 collapsed into 3rd-person moralizing refusal (249/250 safe; Patch Benign = +3.272), yielding 66.7% lexical vs. 99.9% (749/750) audited FRR.",
        ha="center",
        va="bottom",
        fontsize=7.6,
        style="italic",
        color="#566573",
    )

    out_png = _save_fig_bundle(
        fig,
        REPO / "paper" / "figures" / "fig5_scale_comparison_1_5b_vs_3b.png",
        plt,
        source_data={
            "cats": cats,
            "frr_15": frr_15,
            "frr_30": frr_30,
            "ctrl_c_30_audited": ctrl_c_30_audited,
            "arms_b": arms_b,
            "rr_15": rr_15,
            "rr_30": rr_30,
        },
    )
    for dst_dir in (
        REPO / "runs" / "paper_results_fresh" / "paper" / "figures",
        REPO / "runs" / "paper_results_qwen3b" / "charts",
        REPO / "runs" / "paper_results_qwen3b" / "paper" / "figures",
    ):
        dst_dir.mkdir(parents=True, exist_ok=True)
        for ext in (".png", ".svg"):
            shutil.copy2(out_png.with_suffix(ext), dst_dir / f"fig5_scale_comparison_1_5b_vs_3b{ext}")
    print(f"[fig5] Rendered -> {out_png}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
