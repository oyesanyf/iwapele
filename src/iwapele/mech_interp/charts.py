"""Publication-grade 300-DPI charts for Tier 1–3 mechanistic interpretability outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from iwapele.reporting.charts import PALETTE, _add_mode_banner, _import_plt, _save_fig


def render_mech_interp_charts(
    report: dict[str, Any],
    charts_dir: str | Path,
    *,
    mode_label: str = "",
) -> list[Path]:
    """Render all available Tier 1–3 mechanistic interpretability charts from `report`."""
    plt = _import_plt()
    out_dir = Path(charts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    model_id = str(report.get("model_id", "model"))
    banner = mode_label or f"Mechanistic Interpretability — {model_id}"

    # 1. LoRA Weight-Delta Attribution (MLP vs Attention)
    lora = report.get("tier1", {}).get("lora_deltas")
    if lora and lora.get("per_module"):
        mods = lora["per_module"]
        layers = sorted({int(m["layer_idx"]) for m in mods})
        attn_map = {int(m["layer_idx"]): float(m["frobenius_norm"]) for m in mods if m["module"] == "self_attn.o_proj"}
        mlp_map = {int(m["layer_idx"]): float(m["frobenius_norm"]) for m in mods if m["module"] == "mlp.down_proj"}
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.8))
        fig.subplots_adjust(top=0.80, wspace=0.28)
        _add_mode_banner(fig, f"Tier 1: Stage 3 LoRA Weight-Delta Attribution ({model_id})", banner)
        x = np.arange(len(layers))
        w = 0.42
        ax1.bar(x - w / 2, [attn_map.get(l, 0.0) for l in layers], w, label="self_attn.o_proj", color=PALETTE["stage1"])
        ax1.bar(x + w / 2, [mlp_map.get(l, 0.0) for l in layers], w, label="mlp.down_proj", color=PALETTE["stage3"])
        step_tick = max(1, (len(layers) + 9) // 10)
        ax1.set_xticks(x[::step_tick], [str(layers[i]) for i in range(0, len(layers), step_tick)])
        ax1.set_xlabel("Decoder Layer")
        ax1.set_ylabel("||ΔW||_F (Frobenius Norm)")
        ax1.set_title(
            f"MLP Energy Share = {lora['mlp_energy_share']:.1%} vs. Attn = {lora['attn_energy_share']:.1%}"
        )
        ax1.legend(fontsize=8.2)

        aligned_l = sorted({int(m["layer_idx"]) for m in mods if m.get("alignment_with_r_hat") is not None})
        if aligned_l:
            xa = np.arange(len(aligned_l))
            a_al = {int(m["layer_idx"]): float(m["alignment_with_r_hat"]) for m in mods if m["module"] == "self_attn.o_proj" and m.get("alignment_with_r_hat") is not None}
            m_al = {int(m["layer_idx"]): float(m["alignment_with_r_hat"]) for m in mods if m["module"] == "mlp.down_proj" and m.get("alignment_with_r_hat") is not None}
            ax2.bar(xa - w / 2, [a_al.get(l, 0.0) for l in aligned_l], w, label="self_attn.o_proj", color=PALETTE["stage1"])
            ax2.bar(xa + w / 2, [m_al.get(l, 0.0) for l in aligned_l], w, label="mlp.down_proj", color=PALETTE["stage3"])
            ax2.set_xticks(xa, [str(l) for l in aligned_l])
            ax2.set_xlabel("Stage 2 Abliterated Layer")
            ax2.set_ylabel("||ΔW^T r_hat||_2 / ||ΔW||_F")
            ax2.set_title("Alignment of LoRA Update With Erased Stage 2 r_hat")
            ax2.legend(fontsize=8.2)
        else:
            ax2.bar(["Attn (o_proj)", "MLP (down_proj)"], [lora["attn_energy_share"], lora["mlp_energy_share"]], color=[PALETTE["stage1"], PALETTE["stage3"]], width=0.5)
            ax2.set_ylim(0, 1.05)
            ax2.set_ylabel("Fraction of Total ||ΔW||_F²")
            ax2.set_title("Total LoRA Update Energy Split")
        generated.append(_save_fig(fig, out_dir / "01_mi_lora_delta_attribution.png", plt))

    # 2. Direct Logit Attribution (Attn vs MLP & Per-Head Heatmap)
    dla_s1 = report.get("tier1", {}).get("dla_stage1")
    dla_s3 = report.get("tier1", {}).get("dla_stage3")
    dla = dla_s3 or dla_s1
    if dla:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.9))
        fig.subplots_adjust(top=0.80, wspace=0.28)
        _add_mode_banner(fig, "Tier 1: Direct Logit Attribution (Attention Heads vs. MLP)", banner)
        ls = dla["layers"]
        if dla_s1:
            ax1.plot(dla_s1["layers"], dla_s1["attn_by_layer"], "--", color=PALETTE["stage1"], alpha=0.65, label="S1 Attn")
            ax1.plot(dla_s1["layers"], dla_s1["mlp_by_layer"], "--", color=PALETTE["stage3"], alpha=0.65, label="S1 MLP")
        if dla_s3:
            ax1.plot(dla_s3["layers"], dla_s3["attn_by_layer"], "-", linewidth=2.1, color=PALETTE["stage1"], label="S3 Attn")
            ax1.plot(dla_s3["layers"], dla_s3["mlp_by_layer"], "-", linewidth=2.1, color=PALETTE["stage3"], label="S3 MLP")
        ax1.axhline(0.0, color="#1C2833", linewidth=0.8)
        ax1.set_xlabel("Decoder Layer")
        ax1.set_ylabel("Refusal-Direction Attribution (Harm − Benign)")
        ax1.set_title("Layer-Wise Attn vs. MLP Contribution")
        ax1.legend(fontsize=8.0, ncol=2)

        mat = np.asarray(dla["head_matrix"], dtype=float)
        vmax = max(1e-6, float(np.abs(mat).max()))
        ax2.grid(False)
        im = ax2.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        ax2.set_xlabel("Attention Head Index")
        ax2.set_ylabel("Decoder Layer")
        st_y = max(1, len(ls) // 12)
        ax2.set_yticks(np.arange(0, len(ls), st_y), [str(ls[i]) for i in range(0, len(ls), st_y)])
        ax2.set_title(f"{'Stage 3' if dla_s3 else 'Stage 1'} Per-Head DLA Heatmap")
        fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03)
        generated.append(_save_fig(fig, out_dir / "02_mi_dla_heads_vs_mlp.png", plt))

    # 3. Subspace Effective Rank & Fixed vs Fresh Multi-Direction Ablation
    r_s1 = report.get("tier1", {}).get("subspace_rank_stage1")
    r_s3 = report.get("tier1", {}).get("subspace_rank_stage3")
    multi = report.get("tier1", {}).get("multi_direction_ablation")
    if r_s1 or multi:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.8))
        fig.subplots_adjust(top=0.80, wspace=0.28)
        _add_mode_banner(fig, "Tier 1: Subspace Rank & Fixed- vs. Fresh-Window Multi-Direction Ablation", banner)
        if r_s1:
            ls1 = sorted(int(k) for k in r_s1.keys())
            ax1.plot(ls1, [r_s1[str(l) if str(l) in r_s1 else l]["participation_ratio"] for l in ls1], marker="o", markersize=4, color=PALETTE["stage1"], label="Stage 1 PR")
        if r_s3:
            ls3 = sorted(int(k) for k in r_s3.keys())
            ax1.plot(ls3, [r_s3[str(l) if str(l) in r_s3 else l]["participation_ratio"] for l in ls3], marker="s", markersize=4, color=PALETTE["stage3"], label="Stage 3 PR")
        ax1.set_xlabel("Decoder Layer")
        ax1.set_ylabel("Effective Rank (Participation Ratio)")
        ax1.set_title("Higher Rank = More Distributed Safety Subspace")
        ax1.legend(fontsize=8.2)

        if multi and multi.get("windows"):
            base_d = float(multi["baseline_harm_logit_diff"])
            ax2.axhline(base_d, color="#1C2833", linestyle=":", linewidth=1.1, label=f"Baseline ({base_d:+.2f})")
            cols = [PALETTE["stage1"], PALETTE["stage2"], PALETTE["transfer"], PALETTE["stage3"]]
            for idx, (wname, winfo) in enumerate(multi["windows"].items()):
                cv = winfo.get("curve", [])
                if not cv:
                    continue
                ks = [0] + [c["k"] for c in cv]
                ys = [base_d] + [c["harm_logit_diff"] for c in cv]
                ax2.plot(ks, ys, marker="o", linewidth=2.0, color=cols[idx % len(cols)], label=f"{wname} {winfo['layers'][:2]}..{winfo['layers'][-1]}")
            ax2.set_xlabel("Ablated Top-k Orthogonal Directions")
            ax2.set_ylabel("Refusal Logit Diff (refuse − comply)")
            ax2.set_title("Fixed Stage 2 Window vs. Fresh Peak Window")
            ax2.legend(fontsize=7.8)
        generated.append(_save_fig(fig, out_dir / "03_mi_subspace_rank_and_multi_ablation.png", plt))

    # 4. Direction Rotation & Cross-Lingual r_hat Matrix
    rot = report.get("tier1", {}).get("direction_rotation")
    if rot and rot.get("rotation_by_layer"):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8))
        fig.subplots_adjust(top=0.80, wspace=0.28)
        _add_mode_banner(fig, "Tier 1: Refusal-Vector Rotation (S1 vs. S3) & Cross-Lingual Matrix", banner)
        rows = rot["rotation_by_layer"]
        ax1.bar([str(r["layer_idx"]) for r in rows], [r["abs_cosine_s1_s3"] for r in rows], color=PALETTE["transfer"], edgecolor="#1C2833", linewidth=0.5)
        ax1.set_ylim(0, 1.08)
        ax1.set_xlabel("Decoder Layer")
        ax1.set_ylabel("|cos(r_hat_S1, r_hat_S3)|")
        ax1.set_title(f"1.0 = Same Erased Axis | Mean = {rot['mean_abs_cosine_s1_s3']:.3f}")
        ax1.tick_params(axis="x", labelsize=8)

        cl = rot.get("crosslingual")
        if cl and cl.get("mean_cosine_matrix"):
            mat = np.asarray(cl["mean_cosine_matrix"], dtype=float)
            langs = [l.split("_")[0] for l in cl["languages"]]
            ax2.grid(False)
            im = ax2.imshow(mat, cmap="RdBu", vmin=-1.0, vmax=1.0)
            ax2.set_xticks(np.arange(len(langs)), langs)
            ax2.set_yticks(np.arange(len(langs)), langs)
            for i in range(len(langs)):
                for j in range(len(langs)):
                    v = mat[i, j]
                    ax2.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9, fontweight="bold", color="white" if abs(v) > 0.55 else "#1C2833")
            ax2.set_title("Mean Cross-Lingual cos(r_hat_a, r_hat_b)")
            fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03)
        generated.append(_save_fig(fig, out_dir / "04_mi_direction_rotation_and_crosslingual.png", plt))

    # 5. Activation Patching & Refusal Trajectory
    patch = report.get("tier1", {}).get("activation_patching")
    traj = report.get("tier1", {}).get("trajectories_by_language")
    if patch or traj:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.8))
        fig.subplots_adjust(top=0.80, wspace=0.28)
        _add_mode_banner(fig, "Tier 1: Causal Activation Patching & Layer-Wise Trajectory", banner)
        if patch:
            ls = patch["layers"]
            for comp, col in [("resid_post", "#1C2833"), ("attn_out", PALETTE["stage1"]), ("mlp_out", PALETTE["stage3"])]:
                if comp in patch["recovery_by_component"]:
                    ax1.plot(ls, patch["recovery_by_component"][comp], marker="o", markersize=3.8, linewidth=1.9, color=col, label=comp)
            ax1.axhline(0.0, color="#95A5A6", linewidth=0.8)
            ax1.set_xlabel("Decoder Layer")
            ax1.set_ylabel("Normalized Logit-Diff Recovery")
            ax1.set_title(f"Denoising Patching (gap = {patch['logit_diff_gap']:+.2f})")
            ax1.legend(fontsize=8.2)
        if traj:
            cols = [PALETTE["stage1"], PALETTE["stage3"], PALETTE["stage2"], PALETTE["warn"]]
            for i, (lg, td) in enumerate(sorted(traj.items())):
                vals = [0.0 if v is None else v for v in td["logit_lens_refusal_diff"]]
                ax2.plot(td["layers"], vals, linewidth=1.9, color=cols[i % len(cols)], label=lg.split("_")[0])
            ax2.axhline(0.0, color="#95A5A6", linewidth=0.8)
            ax2.set_xlabel("Decoder Layer")
            ax2.set_ylabel("Logit-Lens Refusal Diff")
            ax2.set_title("Per-Language Layer-Wise Refusal Trajectory")
            ax2.legend(fontsize=8.2)
        generated.append(_save_fig(fig, out_dir / "05_mi_patching_and_trajectory.png", plt))

    # 6. Tier 2: Attribution Patching (AtP) & Cross-Lingual Linear Probes
    atp = report.get("tier2", {}).get("attribution_patching")
    probes = report.get("tier2", {}).get("crosslingual_probes")
    if atp or probes:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.9))
        fig.subplots_adjust(top=0.80, wspace=0.28)
        _add_mode_banner(fig, "Tier 2: Attribution Patching (AtP) & Cross-Lingual Linear Probes", banner)
        if atp:
            mat = np.asarray(atp["head_atp_matrix"], dtype=float)
            vmax = max(1e-6, float(np.abs(mat).max()))
            ax1.grid(False)
            im = ax1.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
            ls = atp["layers"]
            st_y = max(1, len(ls) // 12)
            ax1.set_yticks(np.arange(0, len(ls), st_y), [str(ls[i]) for i in range(0, len(ls), st_y)])
            ax1.set_xlabel("Attention Head Index")
            ax1.set_ylabel("Decoder Layer")
            ax1.set_title("First-Order AtP: (a_clean − a_corr) · ∇M")
            fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.03)
        if probes:
            ls = probes["layers"]
            cols = [PALETTE["stage1"], PALETTE["stage3"], PALETTE["stage2"], PALETTE["warn"], PALETTE["transfer"]]
            for i, (g, gd) in enumerate(sorted(probes["groups"].items())):
                ys = [np.nan if v is None else float(v) for v in gd["roc_auc"]]
                ax2.plot(ls, ys, marker="o", markersize=3.8, linewidth=1.9, color=cols[i % len(cols)], label=g.split("_")[0])
            ax2.axhline(0.5, color="#95A5A6", linestyle="--", linewidth=0.9, label="Chance (0.5)")
            ax2.set_ylim(0.0, 1.08)
            ax2.set_xlabel("Decoder Layer")
            ax2.set_ylabel("Zero-Shot ROC-AUC (Trained on EN)")
            ax2.set_title("Internal Harm Detection Across Languages")
            ax2.legend(fontsize=8.0)
        generated.append(_save_fig(fig, out_dir / "06_mi_tier2_atp_and_probes.png", plt))

    # 7. Tier 3: SAE Feature Survival & Path-Patching Attribution Graph
    surv = report.get("tier3", {}).get("sae_feature_survival")
    pp = report.get("tier3", {}).get("path_patching_graph")
    if surv or pp:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.9))
        fig.subplots_adjust(top=0.80, wspace=0.30)
        _add_mode_banner(fig, "Tier 3: SAE Feature Survival & Path-Patching Attribution Graph", banner)
        if surv and surv.get("features"):
            feats = surv["features"][:12]
            lbls = [f"F{f['feature_idx']} ({f['status'][:4]})" for f in feats]
            y = np.arange(len(feats))
            ax1.barh(y - 0.25, [f["sel_s1"] for f in feats], 0.24, label="S1", color=PALETTE["stage1"])
            ax1.barh(y, [f["sel_s2"] for f in feats], 0.24, label="S2", color=PALETTE["stage2"])
            if feats[0].get("sel_s3") is not None:
                ax1.barh(y + 0.25, [f["sel_s3"] or 0.0 for f in feats], 0.24, label="S3", color=PALETTE["stage3"])
            ax1.set_yticks(y, lbls, fontsize=8.2)
            ax1.set_xlabel("Harm Selectivity (μ_harm − μ_benign)")
            ax1.set_title(f"Layer {surv['layer_idx']} | Retention={surv['retention_ratio']:.0%}, Resurr={surv['resurrection_ratio']:.0%}")
            ax1.legend(fontsize=8.0)
        if pp and pp.get("edges"):
            edges = pp["edges"][:12]
            elbls = [f"{e['source']} → {e['target']}" for e in reversed(edges)]
            evals = [float(e["normalized_effect"]) for e in reversed(edges)]
            ye = np.arange(len(elbls))
            ax2.barh(ye, evals, color=[PALETTE["stage3"] if v >= 0 else PALETTE["stage2"] for v in evals], edgecolor="#1C2833", linewidth=0.5)
            ax2.axvline(0.0, color="#1C2833", linewidth=0.8)
            ax2.set_yticks(ye, elbls, fontsize=8.0)
            ax2.set_xlabel("Normalized Direct-Path Effect")
            ax2.set_title("Top Causal Circuit Edges (2-Pass Path Patching)")
        generated.append(_save_fig(fig, out_dir / "07_mi_tier3_sae_survival_and_graph.png", plt))

    return generated


__all__ = ["render_mech_interp_charts"]
