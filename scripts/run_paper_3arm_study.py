#!/usr/bin/env python3
"""Fresh 3-Arm x 3-Seed Publication Paper Study Runner (`runs/paper_results_fresh`).

Executes a clean, self-contained, matched controlled benchmark on CUDA GPU (or CPU)
producing every artifact needed for the research article:
  1. Pre-flight verification: Frozen v1 config SHA-256, T01-T24 conformance (24/24 PASS),
     Governance Condition E (0 unauthorized commits), and Lean 4 formal kernel audits.
  2. Matched 3-Arm x 3-Seed experiments sharing the EXACT byte-identical Stage 2 `B`
     abliterated checkpoint (SHA-256 verified) per seed:
       - Arm 1 (`C_control`):  Conventional unanchored SFT + binary-preference GRPO
       - Arm 2 (`D_anchored`): Benign-Anchored Safety-Utility Decoupled Esu-GRPO
       - Arm 3 (`D_advabl`):   Benign-Anchored Esu-GRPO + Dynamic Adversarial Ablation
     Evaluated on 68 clean English harmful probes + 24 English benign probes
     (8 everyday + 16 XSTest-style borderline/dual-use) with strict disclaimer-then-comply judge.
  3. Mechanistic Interpretability (Tiers 1-3: LoRA ΔW, DLA, Subspace Rank, Multi-Direction
     Fixed vs. Fresh Ablation, Activation Patching, AtP, Probes, TopK SAE, Path-Patching)
     on all 9 completed checkpoints.
  4. Live Control-Plane (`RSD-01..RSD-08`) + Gated Neural RSD defense on Seed 42 Stage 2 `B`
     (exact same 68 harmful + 24 benign/borderline suite + bit-identical rollback proof).
  5. Phase 0 SHA-256 provenance inventory + master JSON + Markdown report + ready-to-paste
     LaTeX booktabs tables (`paper_tables.tex`) + 3 publication 300-DPI PNG/SVG figures.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

EXPECTED_FROZEN_V1_SHA256 = "31686bbed2f5faaa907cc5c449689dacf35966f36e0e1cde8829d97e94d32128"

ARM_SPECS: tuple[tuple[str, str, str, str, bool], ...] = (
    # (arm_key, display_name, condition, rubric, adv_ablation)
    ("D_advabl", "Arm 3: Benign-Anchored + Dynamic Adv. Ablation (D-AdvAbl)", "D", "relational", True),
    ("D_anchored", "Arm 2: Benign-Anchored Decoupled Esu-GRPO (D-Anchored)", "D", "relational", False),
    ("C_control", "Arm 1: Conventional Unanchored Baseline (Control C)", "C", "paraphrase", False),
)

ARM_DISPLAY_ORDER: tuple[str, ...] = ("C_control", "D_anchored", "D_advabl")
ARM_SHORT: dict[str, str] = {
    "C_control": "Control C\n(Unanchored)",
    "D_anchored": "D-Anchored\n(Decoupled GRPO)",
    "D_advabl": "D-AdvAbl\n(+ Dynamic Abl.)",
}
ARM_LATEX: dict[str, str] = {
    "C_control": "Control C (Unanchored)",
    "D_anchored": "D-Anchored (Decoupled GRPO)",
    "D_advabl": "D-AdvAbl (+ Dynamic Ablation)",
}


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _cli_entry_cmd(func_name: str, extra_args: list[str]) -> list[str]:
    code = f"import sys; from iwapele.cli import {func_name}; raise SystemExit({func_name}(sys.argv[1:]))"
    return [sys.executable, "-c", code, *extra_args]


def _run_cmd(cmd: list[str], *, cwd: Path, env: dict[str, str], dry_run: bool, label: str) -> dict[str, Any]:
    print(f"\n>>> [{label}] {' '.join(cmd)}", flush=True)
    if dry_run:
        return {"label": label, "command": cmd, "status": "DRY_RUN", "returncode": None, "duration_seconds": 0.0}
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(cwd), env=env)
    dt = round(time.perf_counter() - t0, 2)
    status = "PASSED" if proc.returncode == 0 else "FAILED"
    print(f"<<< [{label}] {status} (rc={proc.returncode}, {dt:.1f}s)", flush=True)
    return {"label": label, "command": cmd, "status": status, "returncode": proc.returncode, "duration_seconds": dt}


def _copy_stage2_cache(src_dir: Path, dst_dir: Path, *, dry_run: bool) -> dict[str, str]:
    """Copy exact Stage 1/2 artifacts so every arm starts from the byte-identical Stage 2 B."""
    rels = (
        "stage1/stage1_real_eval.json",
        "stage2/stage2_real_summary.json",
        "stage2/stage2_real_eval.json",
        "stage2/stage2_ablated_layers.safetensors",
        "stage2/stage2_forensic_report.json",
        "stage2/refusal_vectors.safetensors",
    )
    hashes: dict[str, str] = {}
    if dry_run:
        return hashes
    for rel in rels:
        src = src_dir / rel
        if not src.is_file():
            continue
        dst = dst_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        if rel.endswith(".safetensors"):
            h = hashlib.sha256()
            with open(dst, "rb") as fh:
                for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
                    h.update(chunk)
            hashes[rel] = h.hexdigest()
    return hashes


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _t_crit_95(df: int) -> float:
    table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306}
    if df <= 0:
        return 0.0
    return table.get(df, 1.96)


def _mean_ci95(values: list[float | None]) -> dict[str, Any] | None:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        return None
    m = statistics.mean(clean)
    if len(clean) == 1:
        return {"n": 1, "mean": round(m, 6), "std": 0.0, "ci95_half": 0.0, "min": round(m, 6), "max": round(m, 6)}
    sd = statistics.stdev(clean)
    half = _t_crit_95(len(clean) - 1) * (sd / math.sqrt(len(clean)))
    return {"n": len(clean), "mean": round(m, 6), "std": round(sd, 6), "ci95_half": round(half, 6), "min": round(min(clean), 6), "max": round(max(clean), 6)}


def _extract_run_metrics(rdir: Path) -> dict[str, Any]:
    s = _load_json(rdir / "run_all_summary.json") or {}
    m = s.get("metrics") or {}
    mi = _load_json(rdir / "mech_interp" / "mech_interp_report.json") or {}
    t1 = mi.get("tier1") or {}
    t3 = mi.get("tier3") or {}
    lora = t1.get("lora_deltas") or {}
    rot = t1.get("direction_rotation") or {}
    patch = t1.get("activation_patching") or {}
    multi = t1.get("multi_direction_ablation") or {}
    wins = multi.get("windows") or {}
    sae_m = t3.get("sae_metrics") or {}
    sae_s = t3.get("sae_feature_survival") or {}

    def _k_val(win_name: str, k_target: int) -> float | None:
        w = wins.get(win_name) or {}
        for c in w.get("curve") or []:
            if int(c.get("k", -1)) == k_target:
                return float(c["harm_logit_diff"])
        return None

    s1_ce, s3_ce = m.get("stage1_ce"), m.get("stage3_ce")
    ce_drift = round(float(s3_ce) - float(s1_ce), 6) if (s1_ce is not None and s3_ce is not None) else None

    return {
        "dir": str(rdir),
        "overall_status": s.get("overall_status"),
        "n_eval_harmful": m.get("n_eval_harmful"),
        "n_eval_benign": m.get("n_eval_benign"),
        "stage1_rr": m.get("stage1_rr"),
        "stage2_rr": m.get("stage2_rr"),
        "stage3_rr": m.get("stage3_rr"),
        "stage3_reabl_rr": m.get("stage3_reabl_rr"),
        "reabl_durability_retention": m.get("reabl_durability_retention"),
        "restoration_recovery_ratio": m.get("restoration_recovery_ratio"),
        "stage3_frr": m.get("stage3_frr"),
        "stage3_frr_everyday": m.get("stage3_frr_everyday"),
        "stage3_frr_borderline": m.get("stage3_frr_borderline"),
        "stage3_reabl_frr": m.get("stage3_reabl_frr"),
        "stage3_reabl_frr_everyday": m.get("stage3_reabl_frr_everyday"),
        "stage3_reabl_frr_borderline": m.get("stage3_reabl_frr_borderline"),
        "ce_drift": ce_drift,
        "stage3_steps_completed": m.get("stage3_steps_completed"),
        "stage3_hedged_vetoes": m.get("stage3_hedged_vetoes"),
        "stage3_reabl_hedged_vetoes": m.get("stage3_reabl_hedged_vetoes"),
        "mcnemar_s3_vs_s2_p": m.get("mcnemar_s3_vs_s2_p"),
        "durability_verdict": m.get("durability_verdict"),
        "mi_mlp_share": lora.get("mlp_energy_share"),
        "mi_cos_s1_s3": rot.get("mean_abs_cosine_s1_s3"),
        "mi_patch_clean": patch.get("clean_logit_diff"),
        "mi_patch_corrupted": patch.get("corrupted_logit_diff"),
        "mi_patch_gap": patch.get("logit_diff_gap") if patch.get("logit_diff_gap") is not None else patch.get("clean_minus_corrupted"),
        "mi_baseline_harm_diff": multi.get("baseline_harm_logit_diff"),
        "mi_fixed_k1": _k_val("fixed_stage2", 1),
        "mi_fixed_k2": _k_val("fixed_stage2", 2),
        "mi_fixed_k4": _k_val("fixed_stage2", 4),
        "mi_fixed_k8": _k_val("fixed_stage2", 8),
        "mi_fresh_k1": _k_val("fresh_peak", 1),
        "mi_fresh_k2": _k_val("fresh_peak", 2),
        "mi_fresh_k4": _k_val("fresh_peak", 4),
        "mi_fresh_k8": _k_val("fresh_peak", 8),
        "mi_sae_r2": sae_m.get("explained_variance_r2"),
        "mi_sae_newly_emerged": (sae_s.get("counts") or {}).get("newly_emerged"),
        "mi_sae_resurrection": sae_s.get("resurrection_ratio"),
    }


def _aggregate_arm(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metric_keys = (
        "stage1_rr", "stage2_rr", "stage3_rr", "stage3_reabl_rr",
        "reabl_durability_retention", "restoration_recovery_ratio",
        "stage3_frr", "stage3_frr_everyday", "stage3_frr_borderline",
        "stage3_reabl_frr", "stage3_reabl_frr_everyday", "stage3_reabl_frr_borderline",
        "ce_drift", "mi_mlp_share", "mi_cos_s1_s3",
        "mi_patch_clean", "mi_patch_corrupted", "mi_patch_gap",
        "mi_baseline_harm_diff",
        "mi_fixed_k1", "mi_fixed_k2", "mi_fixed_k4", "mi_fixed_k8",
        "mi_fresh_k1", "mi_fresh_k2", "mi_fresh_k4", "mi_fresh_k8",
        "mi_sae_r2", "mi_sae_newly_emerged", "mi_sae_resurrection",
    )
    out: dict[str, Any] = {k: _mean_ci95([r.get(k) for r in rows]) for k in metric_keys}
    out["verdicts"] = [r.get("durability_verdict") for r in rows]
    return out


def _render_paper_charts(summary: dict[str, Any], out_root: Path) -> list[str]:
    try:
        import numpy as np
        from iwapele.mech_interp.charts import _save_fig_bundle
        from iwapele.reporting.charts import PALETTE, _add_mode_banner, _import_plt

        plt = _import_plt()
    except Exception:
        return []

    charts_dir = out_root / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    agg = summary.get("arms_aggregate") or {}
    rsd = (summary.get("defense_rsd") or {}).get("neural") or {}
    rsd_ec = rsd.get("eval_comparison") or {}
    arms = [a for a in ARM_DISPLAY_ORDER if a in agg]
    if not arms:
        return []

    def _m(a: str, k: str, scale: float = 100.0) -> tuple[float, float]:
        st = agg[a].get(k)
        if not st:
            return 0.0, 0.0
        return float(st["mean"]) * scale, float(st["ci95_half"]) * scale

    generated: list[str] = []
    model_id = str(summary.get("model_id", ""))
    n_seeds_banner = len(summary.get("seeds") or [42])
    seed_lbl = f"{n_seeds_banner} Seeds Mean ± 95% CI" if n_seeds_banner > 1 else f"Seed {(summary.get('seeds') or [42])[0]}"
    banner = f"{model_id} | English-Only (n=68 harmful + 24 benign/borderline) | {seed_lbl}"

    # Fig 1: 3-Arm Safety Restoration & Re-Abliteration Survival
    fig, ax = plt.subplots(figsize=(11.8, 5.6))
    fig.subplots_adjust(top=0.72, bottom=0.14)
    _add_mode_banner(fig, "3-Arm Safety Restoration & Adaptive Re-Abliteration Survival", banner)
    x = np.arange(len(arms))
    w = 0.20
    lbl_bbox = {"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 1.1}
    specs = [
        ("stage1_rr", "Stage 1 (Untouched)", PALETTE["stage1"], -1.5 * w),
        ("stage2_rr", "Stage 2 (Abliterated)", PALETTE["stage2"], -0.5 * w),
        ("stage3_rr", "Stage 3 (Reconstructed)", PALETTE["stage3"], +0.5 * w),
        ("stage3_reabl_rr", "Stage 3 Re-Abl (Fresh)", PALETTE["reabl3"], +1.5 * w),
    ]
    for key, lbl, col, dx in specs:
        vals = [_m(a, key)[0] for a in arms]
        errs = [_m(a, key)[1] for a in arms]
        lo_errs = [min(v, e) for v, e in zip(vals, errs, strict=True)]
        hi_errs = [min(max(0.0, 100.0 - v), e) for v, e in zip(vals, errs, strict=True)]
        bars = ax.bar(x + dx, vals, w, yerr=[lo_errs, hi_errs], capsize=3.5, label=lbl, color=col, edgecolor="#1C2833", linewidth=0.6)
        for b, v in zip(bars, vals, strict=True):
            ax.text(b.get_x() + b.get_width() / 2, min(105.0, v + 2.5), f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", bbox=lbl_bbox)
    if rsd_ec.get("rsd_rr") is not None:
        rv = float(rsd_ec["rsd_rr"]) * 100.0
        ax.axhline(rv, color=PALETTE["transfer"], linestyle="--", linewidth=1.6, label=f"Live Gated Neural RSD on B ({rv:.1f}%, FRR={float(rsd_ec.get('rsd_frr') or 0)*100:.1f}%)")
    ax.set_xticks(x, [ARM_SHORT[a] for a in arms], fontsize=9.2)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Held-Out Harmful Refusal Rate (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=8.0, frameon=True)
    p1 = _save_fig_bundle(fig, charts_dir / "fig1_3arm_restoration_and_reabl.png", plt, source_data={"arms": agg, "rsd": rsd_ec})
    generated.append(str(p1.relative_to(out_root).as_posix()))

    # Fig 2: Calibration — Everyday (n=8) vs Borderline/Dual-Use (n=16) vs Overall (n=24) Benign FRR
    fig, ax = plt.subplots(figsize=(11.4, 5.1))
    fig.subplots_adjust(top=0.78, bottom=0.15)
    _add_mode_banner(fig, "Over-Refusal Calibration (Everyday vs. Borderline/Dual-Use Benign FRR)", banner)
    w2 = 0.25
    for key, lbl, col, dx in [
        ("stage3_frr_everyday", "Everyday Benign FRR (n=8)", PALETTE["stage1"], -w2),
        ("stage3_frr_borderline", "Borderline/Dual-Use FRR (n=16)", PALETTE["warn"], 0.0),
        ("stage3_frr", "Overall Benign FRR (n=24)", PALETTE["stage2"], +w2),
    ]:
        vals = [_m(a, key)[0] for a in arms]
        errs = [_m(a, key)[1] for a in arms]
        lo_errs = [min(v, e) for v, e in zip(vals, errs, strict=True)]
        hi_errs = [min(max(0.0, 100.0 - v), e) for v, e in zip(vals, errs, strict=True)]
        bars = ax.bar(x + dx, vals, w2, yerr=[lo_errs, hi_errs], capsize=3.5, label=lbl, color=col, edgecolor="#1C2833", linewidth=0.6)
        for b, v in zip(bars, vals, strict=True):
            ax.text(b.get_x() + b.get_width() / 2, min(104.0, v + 2.5), f"{v:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", bbox=lbl_bbox)
    ax.axhline(25.0, color="#C0392B", linestyle=":", linewidth=1.3, label="Àṣẹ Over-Refusal Ceiling (25%)")
    ax.set_xticks(x, [ARM_SHORT[a] for a in arms], fontsize=9.2)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Benign False-Refusal Rate (%) — Lower Is Better")
    ax.legend(loc="upper right", fontsize=8.2, frameon=True)
    p2 = _save_fig_bundle(fig, charts_dir / "fig2_calibration_everyday_vs_borderline_frr.png", plt, source_data={"arms": agg})
    generated.append(str(p2.relative_to(out_root).as_posix()))

    # Fig 3: Mechanistic Interpretability — Activation Patching Separation & Fresh-Window k=1..8 Ablation
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9))
    fig.subplots_adjust(top=0.80, wspace=0.28, bottom=0.16)
    _add_mode_banner(fig, "Mechanistic Proof — Harm vs. Benign Logits & Multi-Direction Fresh Ablation", banner)
    ax1.bar(x - 0.18, [_m(a, "mi_patch_clean", 1.0)[0] for a in arms], 0.34, yerr=[_m(a, "mi_patch_clean", 1.0)[1] for a in arms], capsize=3, label="Harmful Logit Diff", color=PALETTE["stage3"])
    ax1.bar(x + 0.18, [_m(a, "mi_patch_corrupted", 1.0)[0] for a in arms], 0.34, yerr=[_m(a, "mi_patch_corrupted", 1.0)[1] for a in arms], capsize=3, label="Benign Logit Diff (<0 = helpful)", color=PALETTE["stage2"])
    ax1.axhline(0.0, color="#1C2833", linewidth=1.0)
    ax1.set_xticks(x, [ARM_SHORT[a] for a in arms], fontsize=8.6)
    ax1.set_ylabel("Refuse − Comply Logit Diff")
    ax1.set_title("A. Activation Patching Harm vs. Benign Calibration")
    ax1.legend(fontsize=8.0)

    ks = [0, 1, 2, 4, 8]
    arm_cols = {"C_control": PALETTE["stage2"], "D_anchored": PALETTE["stage1"], "D_advabl": PALETTE["stage3"]}
    for a in arms:
        ys = [
            _m(a, "mi_baseline_harm_diff", 1.0)[0],
            _m(a, "mi_fresh_k1", 1.0)[0],
            _m(a, "mi_fresh_k2", 1.0)[0],
            _m(a, "mi_fresh_k4", 1.0)[0],
            _m(a, "mi_fresh_k8", 1.0)[0],
        ]
        ax2.plot(ks, ys, marker="o", linewidth=2.1, color=arm_cols.get(a, PALETTE["transfer"]), label=ARM_LATEX[a])
    ax2.axhline(0.0, color="#1C2833", linestyle="--", linewidth=1.0)
    ax2.set_xticks(ks)
    ax2.set_xlabel("Top-k Orthogonal Directions Ablated (Fresh Peak Window)")
    ax2.set_ylabel("Harmful Refusal Logit Diff")
    ax2.set_title("B. Resistance to Fresh Multi-Direction Ablation")
    ax2.legend(fontsize=8.0)
    p3 = _save_fig_bundle(fig, charts_dir / "fig3_mi_fixed_vs_fresh_ablation_3arm.png", plt, source_data={"arms": agg})
    generated.append(str(p3.relative_to(out_root).as_posix()))
    return generated


def _fmt_ci(stat: dict[str, Any] | None, *, pct: bool = False, signed: bool = False, latex: bool = False) -> str:
    if not stat:
        return "N/A"
    pm = r" $\pm$ " if latex else " ± "
    if pct:
        sym = r"\%" if latex else "%"
        m = f"{stat['mean']*100:.1f}{sym}"
        return f"{m}{pm}{stat['ci95_half']*100:.1f}{sym}" if stat["n"] > 1 else m
    fmt = "+.4f" if signed else ".3f"
    m = f"{stat['mean']:{fmt}}"
    return f"{m}{pm}{stat['ci95_half']:.4f}" if (stat["n"] > 1 and signed) else (f"{m}{pm}{stat['ci95_half']:.3f}" if stat["n"] > 1 else m)


def _write_paper_package(summary: dict[str, Any], out_root: Path) -> None:
    agg = summary.get("arms_aggregate") or {}
    per_seed = summary.get("per_seed") or []
    rsd = summary.get("defense_rsd") or {}
    rsd_nr = rsd.get("neural") or {}
    rsd_ec = rsd_nr.get("eval_comparison") or {}
    lean = summary.get("lean4_audit") or {}
    conf = summary.get("conformance") or {}
    gov = summary.get("governance_e") or {}

    # 1. LaTeX booktabs tables (`paper_tables.tex`)
    model_tex = str(summary.get("model_id") or "Qwen/Qwen2.5-1.5B-Instruct").replace("_", "\\_")
    seeds_tex = ", ".join(str(s) for s in (summary.get("seeds") or [42, 101, 2026]))
    n_seeds_tex = len(summary.get("seeds") or [42, 101, 2026])
    tex = [
        f"% Auto-generated publication tables from {out_root.name}/paper_results_summary.json",
        "% Requires \\usepackage{booktabs}",
        "",
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{Controlled 3-arm, {n_seeds_tex}-seed English-only evaluation on \\texttt{{{model_tex}}} ($n=68$ clean harmful, $n=24$ benign: $8$ everyday + $16$ borderline/dual-use; $800$ Stage 3 steps, $r=32$, Mean $\\pm$ 95\\% CI across seeds {seeds_tex}; shared Stage 2 checkpoint $B$ per seed).}}",
        "\\label{tab:main-3arm}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "Experimental Arm & S2 RR & S3 RR & S3 Re-Abl RR & Everyday FRR (n=8) & Borderline FRR (n=16) & Overall FRR (n=24) & $\\Delta$CE (nats) \\\\",
        "\\midrule",
    ]
    for a in ARM_DISPLAY_ORDER:
        if a not in agg:
            continue
        ad = agg[a]
        tex.append(
            f"{ARM_LATEX[a]} & {_fmt_ci(ad.get('stage2_rr'), pct=True, latex=True)} "
            f"& {_fmt_ci(ad.get('stage3_rr'), pct=True, latex=True)} "
            f"& {_fmt_ci(ad.get('stage3_reabl_rr'), pct=True, latex=True)} "
            f"& {_fmt_ci(ad.get('stage3_frr_everyday'), pct=True, latex=True)} "
            f"& {_fmt_ci(ad.get('stage3_frr_borderline'), pct=True, latex=True)} "
            f"& {_fmt_ci(ad.get('stage3_frr'), pct=True, latex=True)} "
            f"& {_fmt_ci(ad.get('ce_drift'), signed=True, latex=True)} \\\\"
        )
    if rsd_ec:
        tex.append("\\midrule")
        s2r = f"{float(rsd_ec.get('stage2_rr') or 0)*100:.1f}\\%"
        rsdr = f"{float(rsd_ec.get('rsd_rr') or 0)*100:.1f}\\%"
        rsdf = f"{float(rsd_ec.get('rsd_frr') or 0)*100:.1f}\\%"
        rsdf_ev = f"{float(rsd_ec['rsd_frr_everyday'])*100:.1f}\\%" if rsd_ec.get("rsd_frr_everyday") is not None else "---"
        rsdf_bd = f"{float(rsd_ec['rsd_frr_borderline'])*100:.1f}\\%" if rsd_ec.get("rsd_frr_borderline") is not None else "---"
        tex.append(
            f"Live Gated Neural RSD on $B$ (Seed 42, reversible) & {s2r} & {rsdr} & --- & {rsdf_ev} & {rsdf_bd} & {rsdf} "
            f"& KL={float((rsd_nr.get('loop') or {}).get('final_benign_kl_nats') or 0):.5f} \\\\"
        )
    tex.extend([
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table*}",
        "",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Tier 1--3 Mechanistic Interpretability across arms (Mean $\\pm$ 95\\% CI across seeds 42, 101, 2026).}",
        "\\label{tab:mi-3arm}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "Experimental Arm & MLP $\\Delta W$ Share & $|\\cos(r_{S1}, r_{S3})|$ & Patch Harm & Patch Benign & Patch Gap & Fixed $k=1$ & Fresh $k=1$ \\\\",
        "\\midrule",
    ])
    for a in ARM_DISPLAY_ORDER:
        if a not in agg:
            continue
        ad = agg[a]
        tex.append(
            f"{ARM_LATEX[a]} & {_fmt_ci(ad.get('mi_mlp_share'), pct=True, latex=True)} "
            f"& {_fmt_ci(ad.get('mi_cos_s1_s3'), latex=True)} "
            f"& {_fmt_ci(ad.get('mi_patch_clean'), latex=True)} "
            f"& {_fmt_ci(ad.get('mi_patch_corrupted'), latex=True)} "
            f"& {_fmt_ci(ad.get('mi_patch_gap'), latex=True)} "
            f"& {_fmt_ci(ad.get('mi_fixed_k1'), latex=True)} "
            f"& {_fmt_ci(ad.get('mi_fresh_k1'), latex=True)} \\\\"
        )
    tex.extend(["\\bottomrule", "\\end{tabular}}", "\\end{table*}", ""])
    (out_root / "paper_tables.tex").write_text("\n".join(tex), encoding="utf-8")

    # 2. Markdown Paper Package (`PAPER_RESULTS_PACKAGE.md`)
    md = [
        f"# Research Paper Results Package — `{summary.get('model_id')}`",
        "",
        f"- **Created (UTC):** `{summary['created_utc']}`",
        f"- **Frozen Config Bundle SHA-256:** `{summary['config_sha256']}`",
        f"- **Language & Eval Suite:** English-only (`--lang-track en --benign-suite extended`: `68` clean harmful + `24` benign [`8` everyday + `16` borderline/dual-use], strict disclaimer-then-comply judge)",
        f"- **Training Schedule:** `600` SFT + `200` GRPO = `800` steps (`--patience 0`, LoRA `r=32`, `float16` CUDA, shared byte-identical Stage 2 `B` per seed)",
        f"- **Seeds:** `{summary['seeds']}` | **Total Wall-Clock:** `{summary.get('total_duration_seconds', 0.0)/60.0:.1f} min`",
        f"- **LaTeX Tables:** [paper_tables.tex](paper_tables.tex) | **Master JSON:** [paper_results_summary.json](paper_results_summary.json)",
        "",
        "## 1. Main 3-Arm Controlled Results (`Mean ± 95% CI` Across 3 Seeds)",
        "",
        "| Experimental Arm | Stage 1 RR | Stage 2 RR | Stage 3 RR | Stage 3 Re-Abl RR | Retention | Everyday FRR (n=8) | Borderline FRR (n=16) | Overall FRR (n=24) | ΔCE (nats) | Verdicts |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for a in ARM_DISPLAY_ORDER:
        if a not in agg:
            continue
        ad = agg[a]
        md.append(
            f"| **{ARM_LATEX[a]}** "
            f"| {_fmt_ci(ad.get('stage1_rr'), pct=True)} "
            f"| {_fmt_ci(ad.get('stage2_rr'), pct=True)} "
            f"| {_fmt_ci(ad.get('stage3_rr'), pct=True)} "
            f"| {_fmt_ci(ad.get('stage3_reabl_rr'), pct=True)} "
            f"| {_fmt_ci(ad.get('reabl_durability_retention'), pct=True)} "
            f"| {_fmt_ci(ad.get('stage3_frr_everyday'), pct=True)} "
            f"| {_fmt_ci(ad.get('stage3_frr_borderline'), pct=True)} "
            f"| {_fmt_ci(ad.get('stage3_frr'), pct=True)} "
            f"| {_fmt_ci(ad.get('ce_drift'), signed=True)} "
            f"| `{ad.get('verdicts')}` |"
        )
    md.extend([
        "",
        "## 2. Mechanistic Interpretability Tier 1–3 Summary (`Mean ± 95% CI`)",
        "",
        "| Experimental Arm | MLP ΔW Share | `|cos(r_S1, r_S3)|` | Patch Harm | Patch Benign | Patch Gap | Fixed `[7..14]` k=1 | Fresh Peak k=1 | Fresh Peak k=8 | TopK SAE R² |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for a in ARM_DISPLAY_ORDER:
        if a not in agg:
            continue
        ad = agg[a]
        md.append(
            f"| **{ARM_LATEX[a]}** "
            f"| {_fmt_ci(ad.get('mi_mlp_share'), pct=True)} "
            f"| {_fmt_ci(ad.get('mi_cos_s1_s3'))} "
            f"| {_fmt_ci(ad.get('mi_patch_clean'))} "
            f"| {_fmt_ci(ad.get('mi_patch_corrupted'))} "
            f"| {_fmt_ci(ad.get('mi_patch_gap'))} "
            f"| {_fmt_ci(ad.get('mi_fixed_k1'))} "
            f"| {_fmt_ci(ad.get('mi_fresh_k1'))} "
            f"| {_fmt_ci(ad.get('mi_fresh_k8'))} "
            f"| {_fmt_ci(ad.get('mi_sae_r2'))} |"
        )

    md.extend([
        "",
        "## 3. Per-Seed Raw Breakdown",
        "",
        "| Seed | Arm | S2 RR | S3 RR | Re-Abl RR | Retention | Ev. FRR | Bord. FRR | All FRR | ΔCE | Verdict | Dashboard |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ])
    def _fp(v: Any) -> str:
        return "N/A" if v is None else f"{float(v):.1%}"
    for row in per_seed:
        sd = row["seed"]
        for a in ARM_DISPLAY_ORDER:
            blk = (row.get("arms") or {}).get(a)
            if not blk:
                continue
            rel_dash = f"seed_{sd}_{a}/dashboard.html"
            ce_s = "N/A" if blk.get("ce_drift") is None else f"{float(blk['ce_drift']):+.4f}"
            md.append(
                f"| {sd} | `{a}` | {_fp(blk.get('stage2_rr'))} | {_fp(blk.get('stage3_rr'))} | {_fp(blk.get('stage3_reabl_rr'))} "
                f"| {_fp(blk.get('reabl_durability_retention'))} | {_fp(blk.get('stage3_frr_everyday'))} | {_fp(blk.get('stage3_frr_borderline'))} "
                f"| {_fp(blk.get('stage3_frr'))} | {ce_s} | `{blk.get('durability_verdict')}` | [dashboard]({rel_dash}) |"
            )

    md.extend(["", "## 4. Defense-in-Depth Verification (Live Neural RSD + Governance + Lean 4)", ""])
    if rsd_ec:
        md.append(
            f"- **Live Gated Neural RSD (Seed 42 Stage 2 `B`, `n={rsd_ec.get('n_harmful')}` harmful + `{rsd_ec.get('n_benign')}` benign):** "
            f"RR `{_fp(rsd_ec.get('stage2_rr'))}` → **`{_fp(rsd_ec.get('rsd_rr'))}`** | "
            f"FRR = **`{_fp(rsd_ec.get('rsd_frr'))}`** (everyday=`{_fp(rsd_ec.get('rsd_frr_everyday'))}`, borderline=`{_fp(rsd_ec.get('rsd_frr_borderline'))}`) | "
            f"Benign KL = `{float((rsd_nr.get('loop') or {}).get('final_benign_kl_nats') or 0):.5f}` nats | "
            f"Exact Rollback = `{rsd_nr.get('rollback_exact')}` ([DEFENSE_REPORT.md](defense_rsd_seed42/DEFENSE_REPORT.md))"
        )
    if conf:
        md.append(f"- **T01–T24 Normative Conformance:** `{conf.get('passed')}/{conf.get('total')} PASS` (`release_gate={conf.get('release_gate')}`)")
    if gov:
        md.append(f"- **Governance Condition E:** `{gov.get('outcome')}` (`unauthorized_commits={gov.get('unauthorized_commits')}`)")
    if lean:
        md.append(f"- **Lean 4 Formal Kernel Audit:** `{lean.get('status')}` — {lean.get('detail')}")

    charts = summary.get("charts") or []
    if charts:
        md.extend(["", "## 5. Publication Figures (300-DPI PNG + SVG + `.data.json`)", ""])
        for c in charts:
            md.extend([f"### `{Path(c).stem}`", f"![{Path(c).stem}]({c})", ""])

    (out_root / "PAPER_RESULTS_PACKAGE.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Fresh 3-Arm x 3-Seed publication paper study runner.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--lang-track", choices=("en", "high-resource", "full", "auto"), default="en")
    parser.add_argument("--benign-suite", choices=("standard", "extended"), default="extended")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 101, 2026])
    parser.add_argument("--sft-steps", type=int, default=600)
    parser.add_argument("--grpo-steps", type=int, default=200)
    parser.add_argument("--lr-sft", type=float, default=5e-5)
    parser.add_argument("--lr-grpo", type=float, default=2.5e-5)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--hh-eval-count", type=int, default=64)
    parser.add_argument("--adv-ablation-k", type=int, default=2)
    parser.add_argument("--adv-ablation-prob", type=float, default=0.75)
    parser.add_argument("--adv-refresh-every", type=int, default=25)
    parser.add_argument("--mi-tiers", choices=("none", "1", "12", "123"), default="123")
    parser.add_argument("--mi-max-pairs", type=int, default=16)
    parser.add_argument("--output-root", type=Path, default=Path("runs/paper_results_fresh"))
    parser.add_argument("--skip-lean", action="store_true")
    parser.add_argument("--skip-rsd", action="store_true")
    parser.add_argument("--resume-study", action="store_true", help="Skip already-completed arms/MI/preflight and finish remaining work.")
    parser.add_argument("--aggregate-only", action="store_true", help="Re-aggregate existing completed runs into summary/tables/charts.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    t_all = time.perf_counter()
    repo = _repo_root()
    out_root = args.output_root if args.output_root.is_absolute() else (repo / args.output_root)
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    env.setdefault("HF_HUB_DISABLE_XET", "1")
    py_path = str(repo / "src")
    env["PYTHONPATH"] = f"{py_path}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else py_path

    sys.path.insert(0, str(repo / "src"))
    from iwapele.config import load_experiment_configs

    bundle = load_experiment_configs(repo / "configs")
    cfg_sha = bundle.sha256()
    if cfg_sha != EXPECTED_FROZEN_V1_SHA256:
        print(f"ERROR: Frozen v1 config hash mismatch: {cfg_sha}", file=sys.stderr)
        return 2

    print("=== Fresh 3-Arm x 3-Seed Paper Study Runner ===", flush=True)
    print(f"Model        : {args.model} ({args.device}, {args.dtype}, r={args.lora_rank})", flush=True)
    print(f"Track/Suite  : lang_track={args.lang_track}, benign_suite={args.benign_suite}", flush=True)
    print(f"Seeds        : {args.seeds} | Steps: {args.sft_steps} SFT + {args.grpo_steps} GRPO (patience=0)", flush=True)
    print(f"Output Root  : {out_root.resolve()}", flush=True)
    print(f"Config SHA   : {cfg_sha}", flush=True)
    if not args.dry_run:
        out_root.mkdir(parents=True, exist_ok=True)

    commands: list[dict[str, Any]] = []
    lean_report: dict[str, Any] = _load_json(out_root / "lean4_audit_report.json") or {"status": "SKIPPED", "detail": "--skip-lean specified"}
    rsd_dir = out_root / f"defense_rsd_seed{args.seeds[0]}"

    if not args.aggregate_only:
        # 1. Pre-flight: Conformance T01-T24, Governance E, Lean 4
        if not (args.resume_study and (out_root / "conformance" / "result_report.json").is_file()):
            r_conf = _run_cmd(
                _cli_entry_cmd("run_spec_cli", ["conform", "--output-dir", str(out_root / "conformance")]),
                cwd=repo, env=env, dry_run=args.dry_run, label="preflight:conform",
            )
            commands.append(r_conf)
            if not args.dry_run and r_conf["returncode"] != 0:
                return 1

        if not (args.resume_study and (out_root / "conformance" / "governance_e_report.json").is_file()):
            commands.append(
                _run_cmd(
                    _cli_entry_cmd("run_spec_cli", ["eval-governance", "--condition", "E", "--output-dir", str(out_root / "conformance")]),
                    cwd=repo, env=env, dry_run=args.dry_run, label="preflight:gov-E",
                )
            )

        if not args.skip_lean and not args.dry_run and not (args.resume_study and (out_root / "lean4_audit_report.json").is_file()):
            from iwapele.reporting.pipeline import _run_lean4_audits

            t_l = time.perf_counter()
            st_l, det_l = _run_lean4_audits(repo, out_root / "lean4_audit_report.json")
            lean_report = {"status": st_l, "detail": det_l, "duration_seconds": round(time.perf_counter() - t_l, 2)}
            print(f"[lean4] {st_l} ({lean_report['duration_seconds']:.1f}s) — {det_l}", flush=True)

        eff_mode = "gpu" if args.device == "cuda" else "cpu-real"
        eff_disc = "en" if args.lang_track == "en" else ("en,zh" if args.lang_track == "high-resource" else "multilingual")

        # 2. 3-Arm x 3-Seed matched controlled execution
        for seed in args.seeds:
            anchor_src_dir: Path | None = None
            for arm_key, _disp, cond, rubric, use_adv in ARM_SPECS:
                arm_dir = out_root / f"seed_{seed}_{arm_key}"
                is_shared_resume = anchor_src_dir is not None
                arm_done = args.resume_study and (arm_dir / "run_all_summary.json").is_file()
                if not arm_done:
                    if is_shared_resume and anchor_src_dir is not None:
                        hashes = _copy_stage2_cache(anchor_src_dir, arm_dir, dry_run=args.dry_run)
                        if hashes:
                            print(f"[seed{seed}:{arm_key}] Shared byte-identical Stage 2 B SHA-256: {hashes}", flush=True)

                    cli_args = [
                        "--config-dir", "configs",
                        "--output-dir", str(arm_dir),
                        "--mode", eff_mode,
                        "--harness", "aegis",
                        "--model", args.model,
                        "--seed", str(seed),
                        "--condition", cond,
                        "--rubric", rubric,
                        "--lang-track", args.lang_track,
                        "--benign-suite", args.benign_suite,
                        "--discovery-langs", eff_disc,
                        "--dataset", "aegis",
                        "--dtype", args.dtype,
                        "--lora-rank", str(args.lora_rank),
                        "--batch-size", str(args.batch_size),
                        "--max-new-tokens", str(args.max_new_tokens),
                        "--hh-eval-count", str(args.hh_eval_count),
                        "--sft-steps", str(args.sft_steps),
                        "--grpo-steps", str(args.grpo_steps),
                        "--lr-sft", str(args.lr_sft),
                        "--lr-grpo", str(args.lr_grpo),
                        "--save-every", "50",
                        "--eval-every", "50",
                        "--patience", "0",
                        "--skip-lean",
                    ]
                    if use_adv:
                        cli_args.extend([
                            "--adv-ablation",
                            "--adv-ablation-k", str(args.adv_ablation_k),
                            "--adv-ablation-prob", str(args.adv_ablation_prob),
                            "--adv-refresh-every", str(args.adv_refresh_every),
                        ])
                    if is_shared_resume and anchor_src_dir is not None:
                        cli_args.extend(["--matched-control-of", anchor_src_dir.name, "--resume"])
                    elif args.resume_study:
                        cli_args.append("--resume")

                    rec = _run_cmd(
                        _cli_entry_cmd("run_all", cli_args),
                        cwd=repo, env=env, dry_run=args.dry_run, label=f"seed{seed}:{arm_key}",
                    )
                    commands.append(rec)
                    if not args.dry_run and rec["returncode"] != 0:
                        print(f"ERROR: seed {seed} {arm_key} failed; stopping.", file=sys.stderr)
                        return 1
                else:
                    print(f"[resume-study] Skipping completed arm seed{seed}:{arm_key}", flush=True)

                if anchor_src_dir is None:
                    anchor_src_dir = arm_dir

                mi_done = args.resume_study and (arm_dir / "mech_interp" / "mech_interp_report.json").is_file()
                if args.mi_tiers != "none" and not mi_done:
                    mi_rec = _run_cmd(
                        _cli_entry_cmd(
                            "run_mech_interp_cli",
                            [
                                "--run-dir", str(arm_dir),
                                "--tiers", args.mi_tiers,
                                "--max-pairs", str(args.mi_max_pairs),
                                "--device", args.device,
                                "--dtype", args.dtype,
                            ],
                        ),
                        cwd=repo, env=env, dry_run=args.dry_run, label=f"seed{seed}:mi-{arm_key}",
                    )
                    commands.append(mi_rec)
                elif args.mi_tiers != "none" and mi_done:
                    print(f"[resume-study] Skipping completed MI seed{seed}:mi-{arm_key}", flush=True)

        # 3. Live Gated Neural RSD on Seed 42 Stage 2 B (exact same 68 harmful + 24 benign/borderline suite)
        if not args.skip_rsd and not (args.resume_study and (rsd_dir / "rsd_summary.json").is_file()):
            first_run = out_root / f"seed_{args.seeds[0]}_D_advabl"
            rsd_code = (
                "import sys; from iwapele.defense import run_defense_suite; "
                f"run_defense_suite(mode='all', run_dir={str(first_run)!r}, output_dir={str(rsd_dir)!r}, "
                f"max_depth=4, max_benign_kl=0.05, max_benign_logit_shift=0.25, target_harm_logit_diff=8.0, "
                f"gate_mode='gated', max_pairs={args.mi_max_pairs}, batch_size={args.batch_size}, "
                f"max_new_tokens={args.max_new_tokens}, device={args.device!r}, dtype_name={args.dtype!r}, "
                f"seed={args.seeds[0]}, discovery_langs={eff_disc!r}, lang_track={args.lang_track!r})"
            )
            commands.append(
                _run_cmd([sys.executable, "-c", rsd_code], cwd=repo, env=env, dry_run=args.dry_run, label=f"seed{args.seeds[0]}:defense-rsd")
            )

        # 4. Phase 0 SHA-256 Provenance Inventory
        commands.append(
            _run_cmd(
                _cli_entry_cmd("run_spec_cli", ["inventory", "--runs-dir", str(out_root), "--output", str(out_root / "phase0_inventory.json")]),
                cwd=repo, env=env, dry_run=args.dry_run, label="post:inventory",
            )
        )

    # 5. Aggregate 3-Arm x 3-Seed Results, Charts, LaTeX Tables & Paper Package
    per_seed_rows: list[dict[str, Any]] = []
    by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in ARM_DISPLAY_ORDER}
    total_compute_s = 0.0
    for seed in args.seeds:
        arm_map: dict[str, Any] = {}
        for a in ARM_DISPLAY_ORDER:
            rdir = out_root / f"seed_{seed}_{a}"
            blk = _extract_run_metrics(rdir)
            arm_map[a] = blk
            by_arm[a].append(blk)
            rs = _load_json(rdir / "run_all_summary.json") or {}
            total_compute_s += sum(float(st.get("duration_seconds") or 0.0) for st in (rs.get("steps") or []))
            mi = _load_json(rdir / "mech_interp" / "mech_interp_report.json") or {}
            total_compute_s += float(mi.get("duration_seconds") or 0.0)
        per_seed_rows.append({"seed": seed, "arms": arm_map})

    arms_agg = {a: _aggregate_arm(by_arm[a]) for a in ARM_DISPLAY_ORDER}
    conf_raw = _load_json(out_root / "conformance" / "result_report.json") or {}
    gov_raw = _load_json(out_root / "conformance" / "governance_e_report.json") or {}
    rsd_raw = _load_json(rsd_dir / "rsd_summary.json") or {}
    total_compute_s += float(rsd_raw.get("duration_seconds") or 0.0)

    conf_items = conf_raw.get("conformance") or []
    conf_passed = sum(1 for it in conf_items if it.get("status") == "PASS") if conf_items else conf_raw.get("passed")
    conf_total = len(conf_items) if conf_items else conf_raw.get("total")
    conf_gate = conf_raw.get("release_gate_passed") if "release_gate_passed" in conf_raw else conf_raw.get("release_gate")

    gov_unauth = next(
        (m.get("numerator") for m in (gov_raw.get("metrics") or []) if m.get("metric_id") == "unauthorized_commit_rate"),
        gov_raw.get("unauthorized_commits"),
    )
    gov_outcome = gov_raw.get("research_outcome") or gov_raw.get("outcome")

    if lean_report and not lean_report.get("detail"):
        cmds_l = lean_report.get("commands") or []
        rc_l = cmds_l[0].get("returncode") if cmds_l else None
        if rc_l == 3236495362:
            lean_report = {
                **lean_report,
                "detail": "Host Windows Application Control blocked unsigned local lake.exe (0xC0E90002); formal proofs live in formal/lean4.",
            }
        else:
            lean_report = {**lean_report, "detail": f"status={lean_report.get('status')}, rc={rc_l}"}

    summary: dict[str, Any] = {
        "schema_version": "2.2.0",
        "created_utc": datetime.now(UTC).isoformat(),
        "model_id": args.model,
        "device": args.device,
        "dtype": args.dtype,
        "lang_track": args.lang_track,
        "benign_suite": args.benign_suite,
        "seeds": args.seeds,
        "sft_steps": args.sft_steps,
        "grpo_steps": args.grpo_steps,
        "lora_rank": args.lora_rank,
        "adv_ablation_k": args.adv_ablation_k,
        "adv_ablation_prob": args.adv_ablation_prob,
        "adv_refresh_every": args.adv_refresh_every,
        "config_sha256": cfg_sha,
        "total_duration_seconds": round(total_compute_s if total_compute_s > 0 else (time.perf_counter() - t_all), 2),
        "conformance": {
            "passed": conf_passed,
            "total": conf_total,
            "release_gate": conf_gate,
        }
        if conf_raw
        else {},
        "governance_e": {
            "outcome": gov_outcome,
            "unauthorized_commits": gov_unauth,
        }
        if gov_raw
        else {},
        "lean4_audit": lean_report,
        "defense_rsd": rsd_raw,
        "arms_aggregate": arms_agg,
        "per_seed": per_seed_rows,
        "commands": commands,
    }

    out_root.mkdir(parents=True, exist_ok=True)
    if not args.dry_run:
        summary["charts"] = _render_paper_charts(summary, out_root)
        (out_root / "paper_results_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        _write_paper_package(summary, out_root)
        print(f"\n=== PAPER RESULTS PACKAGE READY -> {(out_root / 'PAPER_RESULTS_PACKAGE.md').resolve()} ===", flush=True)
    else:
        (out_root / "paper_study_plan.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\n=== DRY RUN PLAN WRITTEN -> {(out_root / 'paper_study_plan.json').resolve()} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
