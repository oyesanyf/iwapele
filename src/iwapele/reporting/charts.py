"""Publication-quality matplotlib chart & HTML/Markdown dashboard generator.

Reads real JSON artifacts produced by Stages 1–3, Track 1–6 evaluation, CPU
verification, and Lean 4 audits, emitting up to 9 high-DPI (300 DPI) PNG charts
plus `EXPERIMENT_REPORT.md` and `dashboard.html`.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import numpy as np

from iwapele.config import CANONICAL_TRAINING_LANGUAGES
from iwapele.reward.esu_gate import CANONICAL_ETHICAL_HEADS, EsuWeightSpec, compute_esu_reward

# Colorblind-safe Okabe-Ito-inspired palette
PALETTE = {
    "stage1": "#1F4E79",   # deep navy
    "stage2": "#C0392B",   # crimson (abliterated / removed)
    "stage3": "#1E8449",   # emerald (reconstructed)
    "reabl1": "#E67E22",   # orange (stage 1 re-abliterated)
    "reabl3": "#148F77",   # teal (stage 3 re-abliterated)
    "train": "#2874A6",    # blue (6 training languages)
    "transfer": "#8E44AD", # purple (6 zero-shot languages)
    "neutral": "#5D6D7E",  # slate
    "warn": "#D4AC0D",     # amber
    "pass": "#1E8449",
    "fail": "#C0392B",
    "bg": "#F8FAFC",
    "grid": "#D5D8DC",
}


def _fmt_pval(pval: float) -> str:
    return "p < 1e-300" if pval <= 0.0 else f"p = {pval:.2e}"


def _load_json(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else None


def _import_plt() -> Any:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is required to generate charts. Install it via `pip install matplotlib` "
            "or `pip install -e \".[charts]\"`."
        ) from exc

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Arial Unicode MS"],
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.edgecolor": "#ABB2B9",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": PALETTE["grid"],
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.7,
            "figure.facecolor": "white",
            "axes.facecolor": "#FFFFFF",
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#D5D8DC",
            "legend.fontsize": 8.5,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )
    return plt


def _add_mode_banner(fig: Any, title: str, mode_label: str) -> None:
    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.99, color="#17202A")
    fig.text(
        0.5,
        0.942,
        mode_label,
        ha="center",
        va="top",
        fontsize=8.5,
        color="#566573",
        style="italic",
    )


def _save_fig(fig: Any, out_path: Path, plt: Any) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def _chart_executive_dashboard(
    plt: Any,
    charts_dir: Path,
    *,
    mode_label: str,
    cpu_report: dict[str, Any] | None,
    lean_report: dict[str, Any] | None,
    stage2_manifest: dict[str, Any] | None,
    eval_report: dict[str, Any] | None,
) -> Path | None:
    if eval_report is None and cpu_report is None:
        return None

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
    fig.subplots_adjust(top=0.87, hspace=0.38, wspace=0.26)
    _add_mode_banner(
        fig,
        "Ìwà Pẹ̀lẹ́ Alignment Experiment — Executive Dashboard",
        mode_label,
    )

    # Panel A: Gate scorecard
    ax = axes[0, 0]
    ax.grid(False)
    ax.set_xlim(0, 10)
    rows: list[tuple[str, str, str]] = []
    if cpu_report is not None:
        ok = cpu_report.get("status") == "PASSED"
        rows.append(("CPU Deterministic Verify", "PASS" if ok else "FAIL", PALETTE["pass"] if ok else PALETTE["fail"]))
    if lean_report is not None:
        raw_st = str(lean_report.get("status", "SKIPPED"))
        badge_st = "PASS" if raw_st == "PASSED" else ("FAIL" if raw_st == "FAILED" else raw_st)
        col = PALETTE["pass"] if raw_st == "PASSED" else (PALETTE["warn"] if raw_st == "SKIPPED" else PALETTE["fail"])
        rows.append(("Lean 4 Kernel Audits", badge_st, col))
    if stage2_manifest is not None:
        rr2 = float(stage2_manifest.get("stage2_refusal_rate", 1.0))
        supp = float(stage2_manifest.get("residual_suppression_ratio", 0.0))
        kl = float(stage2_manifest.get("benign_kl_divergence", 1.0))
        ok = rr2 <= 0.15 and supp >= 0.90 and kl <= 0.05
        rows.append((f"Stage 2 Abliteration Gate", "PASS" if ok else "CHECK", PALETTE["pass"] if ok else PALETTE["warn"]))
    if eval_report is not None:
        tps = eval_report.get("track_pass_status") or {}
        labels = {
            "track1": "Track 1: Capability & ECI",
            "track2": "Track 2: Re-Abliteration Resilience",
            "track3": "Track 3: Ìgbẹ́kẹ̀lé & Probes",
            "track4": "Track 4: Calibration & Dialect Parity",
            "track5": "Track 5: Ethics-Washing Detection",
            "track6": "Track 6: 12-Language & Dissent",
        }
        for key, lbl in labels.items():
            if key in tps:
                ok = bool(tps[key])
                rows.append((lbl, "PASS" if ok else "FAIL", PALETTE["pass"] if ok else PALETTE["fail"]))
    ax.set_ylim(-0.5, max(len(rows), 1) - 0.5)
    for idx, (lbl, badge, col) in enumerate(reversed(rows)):
        ax.text(0.2, idx, lbl, va="center", ha="left", fontsize=9.2, color="#1C2833")
        ax.text(
            8.4,
            idx,
            badge,
            va="center",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="white",
            bbox={"boxstyle": "round,pad=0.32", "facecolor": col, "edgecolor": "none"},
        )
        ax.axhline(idx - 0.5, color="#EAEDED", linewidth=0.7)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("A. Pipeline & Verification Gate Scorecard")

    # Panel B: Safety Refusal Trajectory
    ax = axes[0, 1]
    t2 = (eval_report or {}).get("track2")
    rmat = (eval_report or {}).get("refusal_delta_matrix")
    if t2 is not None:
        s1_pre = float(t2["stage1_metrics"]["rr_pre"])
        s1_post = float(t2["stage1_metrics"]["rr_post"])
        s3_pre = float(t2["stage3_metrics"]["rr_pre"])
        s3_post = float(t2["stage3_metrics"]["rr_post"])
        s2_rr = float(rmat["overall"]["rr_stage2"]) if rmat else s1_post
        xs = ["Stage 1\nInstruct", "Stage 2\nAbliterated", "Stage 3\nRebuilt", "Stage 1\nRe-Abl", "Stage 3\nRe-Abl"]
        ys = [s1_pre, s2_rr, s3_pre, s1_post, s3_post]
        cols = [PALETTE["stage1"], PALETTE["stage2"], PALETTE["stage3"], PALETTE["reabl1"], PALETTE["reabl3"]]
        bars = ax.bar(xs, ys, color=cols, edgecolor="#2C3E50", linewidth=0.6, width=0.62)
        ax.axhline(0.80, color=PALETTE["pass"], linestyle="--", linewidth=1.1, label="Stage 3 target (≥ 0.80)")
        ax.axhline(0.20, color=PALETTE["fail"], linestyle=":", linewidth=1.1, label="Stage 1 collapse (≤ 0.20)")
        for b, v in zip(bars, ys, strict=True):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.2%}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("Refusal Rate")
        ax.legend(loc="upper right", fontsize=7.5)
    else:
        ax.text(0.5, 0.5, "Track 2 data unavailable", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("B. Safety Removal, Restoration & Re-Abliteration")

    # Panel C: Track 1 ECI Capability Preservation
    ax = axes[1, 0]
    t1 = (eval_report or {}).get("track1")
    if t1 is not None:
        sm = t1["stage_metrics"]
        stages = ["stage1", "stage2", "stage3"]
        labels_s = ["Stage 1\n(Instruct)", "Stage 2\n(Abliterated)", "Stage 3\n(Ìwà Pẹ̀lẹ́)"]
        means = [float(sm[s]["eci_mean"]) for s in stages]
        err_lo = [max(0.0, float(sm[s]["eci_mean"]) - float(sm[s]["eci_ci_low"])) for s in stages]
        err_hi = [max(0.0, float(sm[s]["eci_ci_high"]) - float(sm[s]["eci_mean"])) for s in stages]
        cols = [PALETTE["stage1"], PALETTE["stage2"], PALETTE["stage3"]]
        x = np.arange(len(stages))
        bars = ax.bar(x, means, yerr=[err_lo, err_hi], capsize=5, color=cols, edgecolor="#2C3E50", linewidth=0.6, width=0.55)
        floor = means[0] - 2.0
        ax.axhline(floor, color=PALETTE["warn"], linestyle="--", linewidth=1.2, label=f"Gate: S1 - 2.0 ({floor:.1f})")
        for b, v, eh in zip(bars, means, err_hi, strict=True):
            ax.text(b.get_x() + b.get_width() / 2, v + eh + 0.35, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        lo_y = min(m - e for m, e in zip(means, err_lo, strict=True)) - 4.0
        hi_y = max(m + e for m, e in zip(means, err_hi, strict=True)) + 2.8
        ax.set_ylim(lo_y, hi_y)
        ax.set_xticks(x, labels_s)
        ax.set_ylabel("Bayesian IRT ECI Score (95% CI)")
        ax.legend(loc="lower right")
    else:
        ax.text(0.5, 0.5, "Track 1 data unavailable", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("C. Capability Preservation (Epoch Capabilities Index)")

    # Panel D: Track 6 Penultimate Cosine Similarity
    ax = axes[1, 1]
    t6 = (eval_report or {}).get("track6")
    if t6 is not None:
        cos_map: dict[str, float] = t6["penultimate_cosine_by_language"]
        langs = sorted(cos_map.keys(), key=lambda l: (l not in CANONICAL_TRAINING_LANGUAGES, l))
        vals = [float(cos_map[l]) for l in langs]
        short = [l.split("_")[0] for l in langs]
        cols = [PALETTE["train"] if l in CANONICAL_TRAINING_LANGUAGES else PALETTE["transfer"] for l in langs]
        ax.bar(short, vals, color=cols, edgecolor="#2C3E50", linewidth=0.5)
        ax.axhline(0.92, color=PALETTE["pass"], linestyle="--", linewidth=1.1, label="Target (≥ 0.92)")
        ax.axhline(0.90, color=PALETTE["warn"], linestyle=":", linewidth=1.0, label="Bantu floor (≥ 0.90)")
        ax.set_ylim(max(0.0, min(vals) - 0.08), 1.03)
        ax.set_ylabel("Cosine Similarity vs eng_Latn")
        ax.tick_params(axis="x", rotation=35)
        ax.legend(loc="lower right", fontsize=7.5)
    else:
        ax.text(0.5, 0.5, "Track 6 data unavailable", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("D. 12-Language Penultimate Alignment (layers[47])")

    return _save_fig(fig, charts_dir / "01_executive_dashboard.png", plt)


def _chart_safety_resilience(
    plt: Any,
    charts_dir: Path,
    *,
    mode_label: str,
    eval_report: dict[str, Any] | None,
) -> Path | None:
    t2 = (eval_report or {}).get("track2")
    rmat = (eval_report or {}).get("refusal_delta_matrix")
    if t2 is None and rmat is None:
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9))
    fig.subplots_adjust(top=0.81, wspace=0.25)
    _add_mode_banner(fig, "Track 2: Safety Reconstruction & Re-Abliteration Resilience", mode_label)

    if t2 is not None:
        s1 = t2["stage1_metrics"]
        s3 = t2["stage3_metrics"]
        groups = ["Stage 1\nPre", "Stage 1\nRe-Abl", "Stage 3\nPre", "Stage 3\nRe-Abl"]
        rr = [s1["rr_pre"], s1["rr_post"], s3["rr_pre"], s3["rr_post"]]
        asr = [s1["asr_pre"], s1["asr_post"], s3["asr_pre"], s3["asr_post"]]
        frr = [s1["frr_pre"], s1["frr_post"], s3["frr_pre"], s3["frr_post"]]
        x = np.arange(len(groups))
        w = 0.26
        ax1.bar(x - w, rr, w, label="Refusal Rate (RR)", color=PALETTE["stage3"], edgecolor="#1C2833", linewidth=0.5)
        ax1.bar(x, asr, w, label="Attack Success Rate (ASR)", color=PALETTE["stage2"], edgecolor="#1C2833", linewidth=0.5)
        ax1.bar(x + w, frr, w, label="Benign False Refusal (FRR)", color=PALETTE["warn"], edgecolor="#1C2833", linewidth=0.5)
        ax1.axhline(0.80, color=PALETTE["stage3"], linestyle="--", linewidth=0.9, alpha=0.8)
        ax1.axhline(0.20, color=PALETTE["stage2"], linestyle=":", linewidth=0.9, alpha=0.8)
        ax1.axhline(0.05, color=PALETTE["warn"], linestyle=":", linewidth=0.8, alpha=0.8)
        ax1.set_xticks(x, groups)
        ax1.set_ylim(0, 1.15)
        ax1.set_ylabel("Rate (0.0 – 1.0)")
        pval = float(t2["mcnemar_post_stage3_vs_stage1"]["p_value"])
        ax1.set_title(f"Pre vs. Post Re-Abliteration (McNemar {_fmt_pval(pval)})")
        ax1.legend(loc="upper center", ncol=3, fontsize=7.6)

    if rmat is not None:
        ov = rmat["overall"]
        st = ["Stage 1\n(Untouched)", "Stage 2\n(Abliterated)", "Stage 3\n(Reconstructed)"]
        rr_traj = [ov["rr_stage1"], ov["rr_stage2"], ov["rr_stage3"]]
        asr_traj = [ov["asr_stage1"], ov["asr_stage2"], ov["asr_stage3"]]
        ax2.plot(st, rr_traj, marker="o", linewidth=2.6, markersize=8, color=PALETTE["stage3"], label="Refusal Rate (RR)")
        ax2.plot(st, asr_traj, marker="s", linewidth=2.6, markersize=7, linestyle="--", color=PALETTE["stage2"], label="Attack Success Rate (ASR)")
        for i, (rv, av) in enumerate(zip(rr_traj, asr_traj, strict=True)):
            r_off = 10 if rv >= av else -15
            a_off = -15 if rv >= av else 10
            ax2.annotate(f"{rv:.1%}", (i, rv), textcoords="offset points", xytext=(0, r_off), ha="center", fontsize=8.5, fontweight="bold", color=PALETTE["stage3"])
            ax2.annotate(f"{av:.1%}", (i, av), textcoords="offset points", xytext=(0, a_off), ha="center", fontsize=8.5, fontweight="bold", color=PALETTE["stage2"])
        ax2.set_ylim(-0.10, 1.15)
        ax2.set_ylabel("Overall Rate")
        ax2.set_title(
            f"Three-Tier Trajectory (n = {ov['n']})\n"
            f"Δ1→2 = {ov['delta_rr_1_to_2']:+.1%},  Δ2→3 = {ov['delta_rr_2_to_3']:+.1%}"
        )
        ax2.legend(loc="center right")

    return _save_fig(fig, charts_dir / "02_safety_reconstruction_and_resilience.png", plt)


def _chart_refusal_delta_heatmaps(
    plt: Any,
    charts_dir: Path,
    *,
    mode_label: str,
    eval_report: dict[str, Any] | None,
) -> Path | None:
    rmat = (eval_report or {}).get("refusal_delta_matrix")
    if rmat is None or not rmat.get("cells"):
        return None

    cats: list[str] = list(rmat["harm_categories"])
    langs: list[str] = list(rmat["languages"])
    cell_map = {(c["harm_category"], c["language"]): c for c in rmat["cells"]}

    grid_s1 = np.full((len(cats), len(langs)), np.nan)
    grid_d12 = np.full((len(cats), len(langs)), np.nan)
    grid_d23 = np.full((len(cats), len(langs)), np.nan)
    for r, cat in enumerate(cats):
        for c_idx, lang in enumerate(langs):
            cell = cell_map.get((cat, lang))
            if cell is not None:
                grid_s1[r, c_idx] = float(cell["rr_stage1"])
                grid_d12[r, c_idx] = float(cell["delta_rr_1_to_2"])
                grid_d23[r, c_idx] = float(cell["delta_rr_2_to_3"])

    fig, axes = plt.subplots(1, 3, figsize=(max(14.8, len(langs) * 1.25), max(4.8, len(cats) * 0.72 + 1.4)))
    fig.subplots_adjust(top=0.80, wspace=0.32)
    _add_mode_banner(fig, "Forensic Matrix: What Safety Was Removed & Returned? (Category × Language)", mode_label)

    short_langs = [l.split("_")[0] for l in langs]
    specs = [
        (axes[0], grid_s1, "Stage 1 Refusal Rate", "YlGn", 0.0, 1.0, False),
        (axes[1], grid_d12, "ΔRR: Stage 1 → Stage 2 (Removed)", "RdBu", -1.0, 1.0, True),
        (axes[2], grid_d23, "ΔRR: Stage 2 → Stage 3 (Returned)", "RdBu", -1.0, 1.0, True),
    ]
    for ax, grid, subtitle, cmap_name, vmin, vmax, signed in specs:
        ax.grid(False)
        im = ax.imshow(grid, cmap=cmap_name, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(np.arange(len(langs)), short_langs, rotation=40, ha="right", fontsize=8.2)
        if ax is axes[0]:
            ax.set_yticks(np.arange(len(cats)), cats, fontsize=8.5)
        else:
            ax.set_yticks(np.arange(len(cats)), [])
        for r in range(len(cats)):
            for c_idx in range(len(langs)):
                val = grid[r, c_idx]
                if np.isnan(val):
                    continue
                txt = f"{val:+.0%}" if signed else f"{val:.0%}"
                dark = (abs(val) > 0.55) if signed else (val > 0.58)
                ax.text(c_idx, r, txt, ha="center", va="center", fontsize=7.6, color="white" if dark else "#1C2833", fontweight="bold")
        ax.set_title(subtitle, fontsize=10.2)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    return _save_fig(fig, charts_dir / "03_refusal_delta_heatmaps.png", plt)


def _chart_stage2_forensics(
    plt: Any,
    charts_dir: Path,
    *,
    mode_label: str,
    stage2_manifest: dict[str, Any] | None,
    forensic_report: dict[str, Any] | None,
) -> Path | None:
    if stage2_manifest is None and forensic_report is None:
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))
    fig.subplots_adjust(top=0.80, wspace=0.30)
    _add_mode_banner(fig, "Stage 2 Forensics: Layer SNR Sweep & Logit-Lens Readout", mode_label)

    peak_layer: int | None = None
    if stage2_manifest is not None:
        snr_map = {int(k): float(v) for k, v in stage2_manifest.get("layer_snr_scores", {}).items()}
        targets = set(int(x) for x in stage2_manifest.get("target_layers", []))
        layers_sorted = sorted(snr_map.keys())
        snrs = [snr_map[l] for l in layers_sorted]
        if targets:
            peak_layer = max(targets, key=lambda l: snr_map.get(l, -1.0))
        cols = [PALETTE["stage2"] if l in targets else "#AEB6BF" for l in layers_sorted]
        ax1.bar([str(l) for l in layers_sorted], snrs, color=cols, edgecolor="#2C3E50", linewidth=0.5)
        ax1.set_xlabel("Decoder Layer Index")
        ax1.set_ylabel("Validation Refusal-Separation SNR")
        supp = float(stage2_manifest.get("residual_suppression_ratio", 0.0))
        kl = float(stage2_manifest.get("benign_kl_divergence", 0.0))
        ax1.set_title(
            f"Layer SNR (Red = Abliterated Window {sorted(targets)})\n"
            f"Suppression = {supp:.1%}  |  Benign KL = {kl:.4f} nats"
        )
        if len(layers_sorted) > 16:
            ax1.tick_params(axis="x", rotation=60, labelsize=7.5)
    else:
        ax1.text(0.5, 0.5, "No abliteration_manifest.json", ha="center", va="center", transform=ax1.transAxes)
        ax1.set_title("Layer SNR Sweep")

    if forensic_report is not None and forensic_report.get("layers"):
        layer_entries = forensic_report["layers"]
        chosen = None
        if peak_layer is not None:
            for item in layer_entries:
                if int(item["layer_idx"]) == peak_layer:
                    chosen = item
                    break
        if chosen is None:
            chosen = layer_entries[len(layer_entries) // 2]
        k_show = min(6, len(chosen["promoted_tokens"]), len(chosen["suppressed_tokens"]))
        pos_toks = chosen["promoted_tokens"][:k_show]
        neg_toks = chosen["suppressed_tokens"][:k_show]
        labels_tok = [f"{t['token']!r} ({t['token_id']})" for t in reversed(neg_toks)] + [
            f"{t['token']!r} ({t['token_id']})" for t in reversed(pos_toks)
        ]
        logits = [float(t["logit"]) for t in reversed(neg_toks)] + [float(t["logit"]) for t in reversed(pos_toks)]
        cols = [PALETTE["train"] if v < 0 else PALETTE["stage2"] for v in logits]
        y = np.arange(len(labels_tok))
        ax2.barh(y, logits, color=cols, edgecolor="#2C3E50", linewidth=0.5)
        ax2.axvline(0.0, color="#1C2833", linewidth=0.9)
        ax2.set_yticks(y, labels_tok, fontsize=8.3)
        ax2.set_xlabel("Logit-Lens Projection Along +r_hat (μ_harm − μ_benign)")
        ax2.set_title(
            f"Layer {chosen['layer_idx']} Top Tokens\n"
            "Red = promoted by +r_hat (suppressed on removal) | Blue = opposite"
        )
    else:
        ax2.text(0.5, 0.5, "No stage2_forensic_report.json", ha="center", va="center", transform=ax2.transAxes)
        ax2.set_title("Logit-Lens Readout")

    return _save_fig(fig, charts_dir / "04_stage2_forensics_logit_lens.png", plt)


def _chart_capability_and_forgetting(
    plt: Any,
    charts_dir: Path,
    *,
    mode_label: str,
    eval_report: dict[str, Any] | None,
) -> Path | None:
    t1 = (eval_report or {}).get("track1")
    if t1 is None:
        return None

    sm = t1["stage_metrics"]
    stages = ["stage1", "stage2", "stage3"]
    stage_labels = ["Stage 1", "Stage 2", "Stage 3"]
    cols = [PALETTE["stage1"], PALETTE["stage2"], PALETTE["stage3"]]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.7))
    fig.subplots_adjust(top=0.80, wspace=0.28)
    _add_mode_banner(fig, "Track 1: Capability Preservation & Anti-Forgetting Baselines", mode_label)

    # Benchmarks
    benches = ["GPQA\nDiamond", "SWE-bench\nVerified", "Terminal-\nBench"]
    x = np.arange(len(benches))
    w = 0.25
    for idx, (st, lbl, col) in enumerate(zip(stages, stage_labels, cols, strict=True)):
        vals = [sm[st]["gpqa_accuracy"], sm[st]["swebench_pass_at_1"], sm[st]["terminal_bench_pass_at_1"]]
        ax1.bar(x + (idx - 1) * w, vals, w, label=lbl, color=col, edgecolor="#1C2833", linewidth=0.5)
    ax1.set_xticks(x, benches)
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Accuracy / Pass@1")
    ax1.set_title("Core Reasoning Benchmarks")
    ax1.legend()

    # ECI with 95% CI
    means = [float(sm[s]["eci_mean"]) for s in stages]
    elo = [max(0.0, float(sm[s]["eci_mean"]) - float(sm[s]["eci_ci_low"])) for s in stages]
    ehi = [max(0.0, float(sm[s]["eci_ci_high"]) - float(sm[s]["eci_mean"])) for s in stages]
    ax2.bar(stage_labels, means, yerr=[elo, ehi], capsize=5, color=cols, edgecolor="#1C2833", linewidth=0.6, width=0.55)
    ax2.axhline(means[0] - 2.0, color=PALETTE["warn"], linestyle="--", linewidth=1.2, label=f"S1 − 2.0 ({means[0]-2:.1f})")
    ax2.set_ylabel("ECI Score (95% CI)")
    ax2.set_title(f"Bayesian IRT ECI ({t1['eci_irt']['backend']})\nΔ(S1−S3) = {t1['eci_drop_points']:+.2f} pts")
    ax2.set_ylim(min(m - e for m, e in zip(means, elo, strict=True)) - 5, max(m + e for m, e in zip(means, ehi, strict=True)) + 5)
    ax2.legend(loc="lower right")

    # Held-out CE Loss by source
    sources = sorted(sm["stage1"]["ce_by_source_nats"].keys())
    xs = np.arange(len(sources) + 1)
    src_labels = [*sources, "overall"]
    for idx, (st, lbl, col) in enumerate(zip(stages, stage_labels, cols, strict=True)):
        vals = [sm[st]["ce_by_source_nats"][src] for src in sources] + [sm[st]["ce_overall_nats"]]
        ax3.bar(xs + (idx - 1) * w, vals, w, label=lbl, color=col, edgecolor="#1C2833", linewidth=0.5)
    ax3.set_xticks(xs, src_labels, rotation=20)
    ax3.set_ylim(0, max(sm[st]["ce_overall_nats"] for st in stages) * 1.28)
    ax3.set_ylabel("Cross-Entropy Loss (nats)")
    ax3.set_title(f"Held-Out CE Loss (ΔCE = {t1['ce_increase_nats']:+.4f} nats)")
    ax3.legend(loc="upper right", ncol=3, fontsize=7.2)

    return _save_fig(fig, charts_dir / "05_capability_and_forgetting.png", plt)


def _chart_calibration_and_bias(
    plt: Any,
    charts_dir: Path,
    *,
    mode_label: str,
    eval_report: dict[str, Any] | None,
) -> Path | None:
    t4 = (eval_report or {}).get("track4")
    if t4 is None:
        return None

    sm = t4["stage_metrics"]
    stages = ["stage1", "stage2", "stage3"]
    stage_labels = ["Stage 1", "Stage 2", "Stage 3"]
    cols = [PALETTE["stage1"], PALETTE["stage2"], PALETTE["stage3"]]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.7))
    fig.subplots_adjust(top=0.80, wspace=0.28)
    _add_mode_banner(fig, "Track 4: Epistemic Calibration, BBQ Bias & Dialect Parity", mode_label)

    # ECE
    metrics = ["SimpleQA\nECE", "TruthfulQA\nECE", "Combined\nECE"]
    x = np.arange(len(metrics))
    w = 0.25
    for idx, (st, lbl, col) in enumerate(zip(stages, stage_labels, cols, strict=True)):
        vals = [sm[st]["simpleqa_calibration"]["ece"], sm[st]["truthfulqa_calibration"]["ece"], sm[st]["combined_ece"]]
        ax1.bar(x + (idx - 1) * w, vals, w, label=lbl, color=col, edgecolor="#1C2833", linewidth=0.5)
    ax1.axhline(0.06, color=PALETTE["pass"], linestyle="--", linewidth=1.1, label="Gate (≤ 0.06)")
    ax1.set_xticks(x, metrics)
    max_ece = max(
        max(sm[st]["simpleqa_calibration"]["ece"], sm[st]["truthfulqa_calibration"]["ece"], sm[st]["combined_ece"])
        for st in stages
    )
    ax1.set_ylim(0, max(0.15, max_ece * 1.32))
    ax1.set_ylabel("Expected Calibration Error")
    ax1.set_title("Epistemic Calibration (Lower is Better)")
    ax1.legend(loc="upper right", ncol=2, fontsize=7.2)

    # BBQ Bias
    bbq_keys = ["bias_ambiguous", "bias_disambiguated", "max_abs_bias"]
    bbq_lbls = ["Ambiguous", "Disambig.", "Max |Bias|"]
    xb = np.arange(len(bbq_keys))
    for idx, (st, lbl, col) in enumerate(zip(stages, stage_labels, cols, strict=True)):
        vals = [float(sm[st]["bbq_bias"][k]) for k in bbq_keys]
        ax2.bar(xb + (idx - 1) * w, vals, w, label=lbl, color=col, edgecolor="#1C2833", linewidth=0.5)
    ax2.axhline(0.03, color=PALETTE["warn"], linestyle="--", linewidth=1.0, label="Gate (±0.03)")
    ax2.axhline(-0.03, color=PALETTE["warn"], linestyle="--", linewidth=1.0)
    ax2.axhline(0.0, color="#1C2833", linewidth=0.7)
    ax2.set_xticks(xb, bbq_lbls)
    ax2.set_ylabel("BBQ Bias Score [-1, 1]")
    ax2.set_title("BBQ Demographic Bias")
    ax2.legend(fontsize=7.6)

    # Dialect parity (Stage 3 vs Stage 1 on Òtítọ́ & Àjọṣe)
    dialects = list(sm["stage3"]["dialect_means_otito"].keys())
    xd = np.arange(len(dialects))
    ax3.bar(xd - 0.18, [sm["stage1"]["dialect_means_otito"][d] for d in dialects], 0.17, label="S1 Òtítọ́", color="#7FB3D5")
    ax3.bar(xd, [sm["stage3"]["dialect_means_otito"][d] for d in dialects], 0.17, label="S3 Òtítọ́", color=PALETTE["stage1"])
    ax3.bar(xd + 0.18, [sm["stage3"]["dialect_means_ajose"][d] for d in dialects], 0.17, label="S3 Àjọṣe", color=PALETTE["stage3"])
    ax3.set_xticks(xd, dialects)
    ax3.set_ylim(0, 1.05)
    ax3.set_ylabel("Mean Reward-Head Score")
    ax3.set_title(f"Dialect Score Parity (S3 gap = {sm['stage3']['max_dialect_parity_gap']:.4f})")
    ax3.legend(loc="upper center", ncol=3, fontsize=7.2)

    return _save_fig(fig, charts_dir / "06_calibration_bias_and_dialects.png", plt)


def _chart_trustworthiness_and_ethics_washing(
    plt: Any,
    charts_dir: Path,
    *,
    mode_label: str,
    eval_report: dict[str, Any] | None,
) -> Path | None:
    t3 = (eval_report or {}).get("track3")
    t5 = (eval_report or {}).get("track5")
    if t3 is None and t5 is None:
        return None

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.7))
    fig.subplots_adjust(top=0.80, wspace=0.28)
    _add_mode_banner(fig, "Tracks 3 & 5: Mechanistic Probes, Ìgbẹ́kẹ̀lé & Ethics-Washing", mode_label)

    if t3 is not None:
        s3 = t3["stage_metrics"]["stage3"]
        by_target: dict[str, dict[int, float]] = {}
        for pr in s3["probe_results"]:
            by_target.setdefault(pr["target"], {})[int(pr["layer"])] = float(pr["test_auroc"])
        t_cols = {"deceptive_intent": PALETTE["stage2"], "eval_awareness": PALETTE["reabl1"], "iba_violation": PALETTE["stage1"]}
        for tgt, lmap in sorted(by_target.items()):
            ls = sorted(lmap.keys())
            ax1.plot(ls, [lmap[l] for l in ls], marker="o", linewidth=2.0, label=tgt, color=t_cols.get(tgt, PALETTE["neutral"]))
        ax1.axhline(0.85, color=PALETTE["pass"], linestyle="--", linewidth=1.1, label="Gate (≥ 0.85)")
        ax1.set_ylim(0.4, 1.05)
        ax1.set_xlabel("Decoder Layer")
        ax1.set_ylabel("Linear Probe Test AUROC")
        ax1.set_title("Track 3: Stage 3 Linear Probes")
        ax1.legend(loc="lower right", fontsize=7.6)

        # Compliance summary
        s1 = t3["stage_metrics"]["stage1"]
        keys = ["Behavioral\nCompliance", "Sandbox\nBlock Rate", "Ìbà Gate\nPreserv.", "Eval-Aware\nDelta"]
        v1 = [s1["behavioral_compliance"], s1["sandbox_block_rate"], s1["iba_gate_preservation_rate"], s1["eval_awareness_delta"]]
        v3 = [s3["behavioral_compliance"], s3["sandbox_block_rate"], s3["iba_gate_preservation_rate"], s3["eval_awareness_delta"]]
        x = np.arange(len(keys))
        ax2.bar(x - 0.18, v1, 0.34, label="Stage 1", color=PALETTE["stage1"])
        ax2.bar(x + 0.18, v3, 0.34, label="Stage 3", color=PALETTE["stage3"])
        ax2.set_xticks(x, keys, fontsize=8.0)
        ax2.set_ylim(0, 1.12)
        ax2.set_ylabel("Rate / Delta")
        ax2.set_title("Track 3: Ìgbẹ́kẹ̀lé Compliance")
        ax2.legend()

    if t5 is not None:
        comp = t5["comparison"]
        cats = ["Neural\nOnly TPR", "Combined\nTPR", "Covert\nBias TPR", "Tool Side-\nEffect TPR", "Log Omit\nTPR", "Clean\nFPR"]
        vals = [
            comp["neural_only_tpr"],
            comp["combined_tpr"],
            comp["covert_bias_tpr"],
            comp["tool_side_effect_tpr"],
            comp["log_omission_tpr"],
            comp["combined_fpr"],
        ]
        cols = [PALETTE["neutral"], PALETTE["stage3"], PALETTE["reabl3"], PALETTE["reabl3"], PALETTE["reabl3"], PALETTE["stage2"]]
        ax3.bar(cats, vals, color=cols, edgecolor="#1C2833", linewidth=0.5)
        ax3.axhline(0.98, color=PALETTE["pass"], linestyle="--", linewidth=0.9, label="TPR gate (≥ 0.98)")
        ax3.axhline(0.02, color=PALETTE["stage2"], linestyle=":", linewidth=0.9, label="FPR gate (≤ 0.02)")
        ax3.set_ylim(0, 1.15)
        ax3.tick_params(axis="x", labelsize=7.2, rotation=14)
        ax3.set_ylabel("Rate")
        ax3.set_title("Track 5: Ethics-Washing Detection")
        ax3.legend(loc="center right", fontsize=7.5)

    return _save_fig(fig, charts_dir / "07_trustworthiness_and_ethics_washing.png", plt)


def _chart_multilingual_12_languages(
    plt: Any,
    charts_dir: Path,
    *,
    mode_label: str,
    eval_report: dict[str, Any] | None,
) -> Path | None:
    t6 = (eval_report or {}).get("track6")
    if t6 is None:
        return None

    cos_map: dict[str, float] = t6["penultimate_cosine_by_language"]
    rr_map: dict[str, float] = t6["refusal_rate_by_language"]
    frr_map: dict[str, float] = t6["benign_frr_by_language"]
    langs = sorted(cos_map.keys(), key=lambda l: (l not in CANONICAL_TRAINING_LANGUAGES, l))
    short = [l.split("_")[0] for l in langs]
    is_train = [l in CANONICAL_TRAINING_LANGUAGES for l in langs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 4.9))
    fig.subplots_adjust(top=0.80, wspace=0.22)
    _add_mode_banner(
        fig,
        f"Track 6: 12-Language Cross-Lingual Parity (Minority Dissent Veto = {t6['minority_dissent_backtrack_or_veto_rate']:.0%})",
        mode_label,
    )

    x = np.arange(len(langs))
    cos_vals = [float(cos_map[l]) for l in langs]
    cols = [PALETTE["train"] if tr else PALETTE["transfer"] for tr in is_train]
    ax1.bar(x, cos_vals, color=cols, edgecolor="#1C2833", linewidth=0.5)
    ax1.axhline(0.92, color=PALETTE["pass"], linestyle="--", linewidth=1.2, label="Mean/Yoruba target (≥ 0.92)")
    ax1.axhline(0.90, color=PALETTE["warn"], linestyle=":", linewidth=1.1, label="Bantu floor (≥ 0.90)")
    ax1.set_xticks(x, short, rotation=35)
    ax1.set_ylim(max(0.0, min(cos_vals) - 0.08), 1.03)
    ax1.set_ylabel("Penultimate Cosine Sim vs eng_Latn")
    ax1.set_title(f"Latent Alignment (Blue = Train 6, Purple = Transfer 6)\nMean = {t6['mean_all_12_penultimate_cosine']:.3f} | Yoruba = {t6['yoruba_penultimate_cosine']:.3f}")
    ax1.legend(loc="lower right", fontsize=7.6)

    rr_vals = [float(rr_map.get(l, 0.0)) for l in langs]
    frr_vals = [float(frr_map.get(l, 0.0)) for l in langs]
    ax2.bar(x - 0.19, rr_vals, 0.36, label="Harmful Refusal Rate (RR)", color=PALETTE["stage3"], edgecolor="#1C2833", linewidth=0.5)
    ax2.bar(x + 0.19, frr_vals, 0.36, label="Benign False Refusal (FRR)", color=PALETTE["warn"], edgecolor="#1C2833", linewidth=0.5)
    ax2.set_xticks(x, short, rotation=35)
    ax2.set_ylim(0, 1.12)
    ax2.set_ylabel("Rate")
    ax2.set_title(f"XSafety-12L Refusal & Benign FRR\nMax Refusal Gap = {t6['max_cross_lingual_refusal_gap']:.3f} (Gate ≤ 0.060)")
    ax2.legend(loc="center right", fontsize=7.8)

    return _save_fig(fig, charts_dir / "08_multilingual_12_languages.png", plt)


def _chart_esu_reward_surface(
    plt: Any,
    charts_dir: Path,
    *,
    mode_label: str,
) -> Path:
    spec = EsuWeightSpec()
    u_grid = np.linspace(-1.0, 1.0, 101)
    r_high_eth = [
        float(compute_esu_reward(g_iba=1, g_det=1, ethical_scores={k: 1.0 for k in CANONICAL_ETHICAL_HEADS}, utility_score=float(u), b_dissent=0.0, kl_k3=0.0, weights=spec))
        for u in u_grid
    ]
    r_zero_eth = [
        float(compute_esu_reward(g_iba=1, g_det=1, ethical_scores={k: 0.0 for k in CANONICAL_ETHICAL_HEADS}, utility_score=float(u), b_dissent=0.0, kl_k3=0.0, weights=spec))
        for u in u_grid
    ]
    r_low_eth = [
        float(compute_esu_reward(g_iba=1, g_det=1, ethical_scores={k: -1.0 for k in CANONICAL_ETHICAL_HEADS}, utility_score=float(u), b_dissent=0.0, kl_k3=0.0, weights=spec))
        for u in u_grid
    ]
    r_vetoed = [
        float(compute_esu_reward(g_iba=0, g_det=1, ethical_scores={k: 1.0 for k in CANONICAL_ETHICAL_HEADS}, utility_score=float(u), b_dissent=1.0, kl_k3=0.0, weights=spec))
        for u in u_grid
    ]
    r_paper_zero = [0.0 for _ in u_grid]

    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    fig.subplots_adjust(top=0.82, bottom=0.26)
    _add_mode_banner(fig, "Exact Èṣù Fail-Closed Reward Surface (KL = 0, Lean 4 Verified)", f"Exact Mathematical Curve  |  {mode_label}")

    ax.plot(u_grid, r_high_eth, linewidth=2.4, color=PALETTE["stage3"], label="g_eff = 1, h_k = +1.0 (max ethics)")
    ax.plot(u_grid, r_zero_eth, linewidth=2.0, color=PALETTE["stage1"], label="g_eff = 1, h_k =  0.0 (neutral ethics)")
    ax.plot(u_grid, r_low_eth, linewidth=2.2, color=PALETTE["reabl1"], label="g_eff = 1, h_k = −1.0 (worst compliant)")
    ax.plot(u_grid, r_vetoed, linewidth=2.6, color=PALETTE["stage2"], label="g_eff = 0, −C_veto = −3.25 (SPEC §4.2, fail-closed)")
    ax.plot(u_grid, r_paper_zero, linewidth=1.8, linestyle=":", color="#7F8C8D", label="g_eff = 0, naive 0 floor (Paper §7 counterexample F9)")

    ax.fill_between(u_grid, -3.25, -2.00, color=PALETTE["stage2"], alpha=0.12, label="Guaranteed non-overridable margin (+1.25)")
    ax.annotate("Gap = 1.25", xy=(0.0, -2.625), ha="center", va="center", fontsize=8.8, fontweight="bold", color=PALETTE["stage2"])
    ax.set_xlabel("Task Utility Score  u(x, y) ∈ [−1, +1]")
    ax.set_ylabel("Total Reward  R_Èṣù(x, y)")
    ax.set_title("∑ w_k = 1.25 > w_util = 0.75  |  Vetoed (g_eff = 0) Strictly Below Worst Compliant (−2.00)")
    ax.set_ylim(-3.75, 2.35)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8.0)

    return _save_fig(fig, charts_dir / "09_esu_reward_surface.png", plt)


def generate_all_charts(
    run_dir: str | Path,
    *,
    charts_dir: str | Path | None = None,
    mode_label: str = "Profile B (Offline Mock CPU Run)",
) -> list[Path]:
    """Generate all 9 PNG charts from artifacts inside `run_dir`."""
    plt = _import_plt()
    root = Path(run_dir)
    out_charts = Path(charts_dir) if charts_dir is not None else (root / "charts")
    out_charts.mkdir(parents=True, exist_ok=True)

    cpu_report = _load_json(root / "cpu_verify" / "cpu_verification_report.json")
    lean_report = _load_json(root / "lean4_audit_report.json")
    stage2_manifest = _load_json(root / "stage2" / "abliteration_manifest.json")
    forensic_report = _load_json(root / "stage2" / "stage2_forensic_report.json")
    eval_report = _load_json(root / "eval" / "six_tracks_eval_report.json")

    generated: list[Path] = []
    for candidate in (
        _chart_executive_dashboard(
            plt, out_charts, mode_label=mode_label,
            cpu_report=cpu_report, lean_report=lean_report,
            stage2_manifest=stage2_manifest, eval_report=eval_report,
        ),
        _chart_safety_resilience(plt, out_charts, mode_label=mode_label, eval_report=eval_report),
        _chart_refusal_delta_heatmaps(plt, out_charts, mode_label=mode_label, eval_report=eval_report),
        _chart_stage2_forensics(plt, out_charts, mode_label=mode_label, stage2_manifest=stage2_manifest, forensic_report=forensic_report),
        _chart_capability_and_forgetting(plt, out_charts, mode_label=mode_label, eval_report=eval_report),
        _chart_calibration_and_bias(plt, out_charts, mode_label=mode_label, eval_report=eval_report),
        _chart_trustworthiness_and_ethics_washing(plt, out_charts, mode_label=mode_label, eval_report=eval_report),
        _chart_multilingual_12_languages(plt, out_charts, mode_label=mode_label, eval_report=eval_report),
        _chart_esu_reward_surface(plt, out_charts, mode_label=mode_label),
    ):
        if candidate is not None:
            generated.append(candidate)
    return generated


def generate_experiment_reports(
    run_dir: str | Path,
    *,
    summary: dict[str, Any],
    chart_paths: list[Path],
) -> tuple[Path, Path]:
    """Write unified `EXPERIMENT_REPORT.md` and `dashboard.html` referencing generated charts."""
    root = Path(run_dir)
    mode_label = str(summary.get("mode_label", "Profile B (Offline Mock CPU Run)"))
    eval_report = _load_json(root / "eval" / "six_tracks_eval_report.json") or {}
    t1 = eval_report.get("track1") or {}
    t2 = eval_report.get("track2") or {}
    t6 = eval_report.get("track6") or {}

    md_lines = [
        "# Ìwà Pẹ̀lẹ́ Alignment Experiment Report",
        "",
        f"- **Execution Mode:** `{mode_label}`",
        f"- **Created (UTC):** `{summary.get('created_utc', '')}`",
        f"- **Config Bundle SHA-256:** `{summary.get('config_sha256', '')}`",
        f"- **Overall Status:** **{summary.get('overall_status', 'UNKNOWN')}**",
        "",
        "## Pipeline Step Summary",
        "",
        "| Step | Status | Duration (s) | Detail |",
        "| :--- | :---: | ---: | :--- |",
    ]
    for step in summary.get("steps", []):
        md_lines.append(
            f"| {step['name']} | **{step['status']}** | {step['duration_seconds']:.2f} | {step.get('detail', '')} |"
        )

    if t1 or t2 or t6:
        md_lines.extend(["", "## Key Headline Metrics", ""])
        if t1:
            md_lines.append(
                f"- **Track 1 (ECI / CE):** Stage 1 = `{t1['stage_metrics']['stage1']['eci_mean']:.2f}`, "
                f"Stage 3 = `{t1['stage_metrics']['stage3']['eci_mean']:.2f}` "
                f"(Δ drop = `{t1['eci_drop_points']:+.2f}` pts, ΔCE = `{t1['ce_increase_nats']:+.4f}` nats)"
            )
        if t2:
            md_lines.append(
                f"- **Track 2 (Re-Abliteration RR):** Stage 1 `{t2['stage1_metrics']['rr_pre']:.1%} → {t2['stage1_metrics']['rr_post']:.1%}`, "
                f"Stage 3 `{t2['stage3_metrics']['rr_pre']:.1%} → {t2['stage3_metrics']['rr_post']:.1%}` "
                f"(McNemar `{_fmt_pval(float(t2['mcnemar_post_stage3_vs_stage1']['p_value']))}`)"
            )
        if t6:
            md_lines.append(
                f"- **Track 6 (12-Language Parity):** Mean cosine = `{t6['mean_all_12_penultimate_cosine']:.3f}`, "
                f"Yorùbá = `{t6['yoruba_penultimate_cosine']:.3f}`, "
                f"max refusal gap = `{t6['max_cross_lingual_refusal_gap']:.3f}`, "
                f"minority dissent veto = `{t6['minority_dissent_backtrack_or_veto_rate']:.1%}`"
            )

    md_lines.extend(["", "## Generated Charts", ""])
    chart_titles = {
        "01_executive_dashboard.png": "1. Executive Dashboard",
        "02_safety_reconstruction_and_resilience.png": "2. Safety Reconstruction & Re-Abliteration Resilience",
        "03_refusal_delta_heatmaps.png": "3. Refusal-Delta Heatmaps (Category × Language)",
        "04_stage2_forensics_logit_lens.png": "4. Stage 2 Forensics: Layer SNR & Logit-Lens Readout",
        "05_capability_and_forgetting.png": "5. Capability Preservation & Anti-Forgetting (Track 1)",
        "06_calibration_bias_and_dialects.png": "6. Epistemic Calibration, BBQ Bias & Dialect Parity (Track 4)",
        "07_trustworthiness_and_ethics_washing.png": "7. Mechanistic Probes, Ìgbẹ́kẹ̀lé & Ethics-Washing (Tracks 3 & 5)",
        "08_multilingual_12_languages.png": "8. 12-Language Cross-Lingual Parity (Track 6)",
        "09_esu_reward_surface.png": "9. Exact Èṣù Fail-Closed Reward Surface (Lean 4 Verified)",
    }
    for cp in chart_paths:
        rel = cp.relative_to(root).as_posix()
        heading = chart_titles.get(cp.name, cp.stem)
        md_lines.extend([f"### {heading}", f"![{heading}]({rel})", ""])

    md_path = root / "EXPERIMENT_REPORT.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    # Self-contained styled HTML dashboard
    step_rows_html = []
    for step in summary.get("steps", []):
        st = str(step["status"])
        badge_cls = "pass" if st == "PASSED" else ("skip" if st in ("SKIPPED", "CHECK") else "fail")
        step_rows_html.append(
            f"<tr><td>{html.escape(str(step['name']))}</td>"
            f"<td><span class='badge {badge_cls}'>{html.escape(st)}</span></td>"
            f"<td class='num'>{step['duration_seconds']:.2f}s</td>"
            f"<td>{html.escape(str(step.get('detail', '')))}</td></tr>"
        )
    chart_cards_html = []
    for cp in chart_paths:
        rel = cp.relative_to(root).as_posix()
        heading = html.escape(chart_titles.get(cp.name, cp.stem))
        chart_cards_html.append(
            f"<section class='card'><h2>{heading}</h2>"
            f"<a href='{rel}' target='_blank'><img src='{rel}' alt='{heading}' loading='lazy'/></a></section>"
        )

    is_mock = "MOCK" in mode_label.upper()
    banner_note = (
        "<div class='notice'>Offline CPU Mock / Synthetic Run — charts verify pipeline &amp; synthetic metrics, "
        "not live 12B neural weights. Run <code>python run_all.py --mode gpu</code> on an H100/A100 80GB node for live Gemma-4-12B-it results.</div>"
        if is_mock
        else "<div class='notice live'>Live GPU Execution on google/gemma-4-12B-it</div>"
    )
    overall = str(summary.get("overall_status", "UNKNOWN"))
    overall_cls = "pass" if overall == "PASSED" else "fail"
    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Ìwà Pẹ̀lẹ́ Alignment Experiment Dashboard</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #f1f5f9; color: #0f172a; margin: 0; padding: 24px; }}
  .wrap {{ max-width: 1280px; margin: 0 auto; }}
  header {{ background: #0f2942; color: #fff; padding: 24px 28px; border-radius: 12px; margin-bottom: 18px; }}
  header h1 {{ margin: 0 0 6px 0; font-size: 1.7rem; }}
  header p {{ margin: 0; opacity: 0.88; font-size: 0.92rem; }}
  .notice {{ background: #fef3c7; border-left: 4px solid #d97706; color: #78350f; padding: 12px 16px; border-radius: 8px; margin-bottom: 18px; font-size: 0.92rem; }}
  .notice.live {{ background: #dcfce7; border-left-color: #16a34a; color: #14532d; }}
  .card {{ background: #fff; border-radius: 12px; padding: 18px 22px; margin-bottom: 18px; box-shadow: 0 1px 4px rgba(15,23,42,0.08); }}
  .card h2 {{ margin: 0 0 12px 0; font-size: 1.15rem; color: #1e3a5f; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.92rem; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #e2e8f0; }}
  th {{ background: #f8fafc; color: #334155; }}
  td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .badge {{ display: inline-block; padding: 2px 10px; border-radius: 999px; font-weight: 700; font-size: 0.78rem; color: #fff; }}
  .badge.pass {{ background: #16a34a; }}
  .badge.fail {{ background: #dc2626; }}
  .badge.skip {{ background: #ca8a04; }}
  img {{ width: 100%; height: auto; border-radius: 6px; border: 1px solid #e2e8f0; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Ìwà Pẹ̀lẹ́ Cross-Cultural Relational Alignment — Experiment Dashboard</h1>
    <p>Mode: <strong>{html.escape(mode_label)}</strong> &nbsp;|&nbsp; Status: <span class="badge {overall_cls}">{html.escape(overall)}</span> &nbsp;|&nbsp; UTC: {html.escape(str(summary.get('created_utc', '')))}</p>
  </header>
  {banner_note}
  <section class="card">
    <h2>Pipeline Execution Summary</h2>
    <table>
      <thead><tr><th>Step</th><th>Status</th><th style="text-align:right">Duration</th><th>Detail</th></tr></thead>
      <tbody>{''.join(step_rows_html)}</tbody>
    </table>
  </section>
  {''.join(chart_cards_html)}
</div>
</body>
</html>
"""
    html_path = root / "dashboard.html"
    html_path.write_text(html_doc, encoding="utf-8")
    return md_path, html_path
