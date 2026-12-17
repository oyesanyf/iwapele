"""End-to-end runner executing Tier 1–3 mechanistic interpretability on saved run checkpoints."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from iwapele.abliteration.activations import extract_last_token_activations_from_tensors
from iwapele.abliteration.forensics import (
    load_refusal_vectors_safetensors,
    resolve_final_norm_and_lm_head,
)
from iwapele.abliteration.orthogonalize import compute_difference_in_means
from iwapele.mech_interp.charts import render_mech_interp_charts
from iwapele.mech_interp.tier1_diagnostics import (
    _resolve_refusal_target_vec,
    analyze_lora_weight_deltas,
    compute_direct_logit_attribution,
    compute_direction_rotation_and_crosslingual_matrix,
    compute_layer_refusal_trajectory,
    compute_subspace_rank_spectrum,
    run_activation_patching_sweep,
    run_fixed_vs_fresh_multi_direction_ablation,
)
from iwapele.mech_interp.tier2_probing_atp import (
    compute_attribution_patching,
    train_and_eval_crosslingual_probes,
)
from iwapele.mech_interp.tier3_circuits_sae import (
    PathNode,
    compute_path_patching_graph,
    track_sae_feature_survival,
    train_sparse_autoencoder,
)
from iwapele.models.gemma4_adapter import resolve_text_layers
from iwapele.reproducibility import atomic_write_json, seed_everything


def _load_saved_refusal_map(run_dir: Path) -> dict[int, torch.Tensor]:
    p = run_dir / "stage2" / "refusal_vectors.safetensors"
    if not p.is_file():
        return {}
    raw = load_refusal_vectors_safetensors(p)
    out: dict[int, torch.Tensor] = {}
    for k, v in raw.items():
        if k.startswith("layer_") and k.endswith(".r_hat"):
            idx = int(k.split(".")[0].replace("layer_", ""))
            out[idx] = v
    return out


def _pick_first_token_ids(tokenizer: Any, candidates: Sequence[str]) -> list[int]:
    ids: list[int] = []
    for text in candidates:
        toks = tokenizer.encode(text, add_special_tokens=False)
        if toks and int(toks[0]) not in ids:
            ids.append(int(toks[0]))
    if not ids:
        eos = getattr(tokenizer, "eos_token_id", None)
        ids.append(0 if eos is None else int(eos))
    return ids


def _tokenize_chat(tokenizer: Any, prompts: Sequence[str], max_length: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    from iwapele.reporting.cpu_real import _format_chat_prompt

    formatted = [_format_chat_prompt(tokenizer, p) for p in prompts]
    prev_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "right"
    try:
        enc = tokenizer(formatted, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
    finally:
        tokenizer.padding_side = prev_side
    return enc["input_ids"].to(device), enc["attention_mask"].to(device)


def run_lora_static_only(run_dir: str | Path) -> dict[str, Any]:
    """Run Tier 1 LoRA `ΔW` attribution directly from saved safetensors (no base model load)."""
    rdir = Path(run_dir)
    summary = json.loads((rdir / "run_all_summary.json").read_text(encoding="utf-8"))
    s3_log = json.loads((rdir / "stage3" / "stage3_training_log.json").read_text(encoding="utf-8"))
    lora_path = rdir / "stage3" / "stage3_lora_adapter.safetensors"
    r_map = _load_saved_refusal_map(rdir)
    lora_info = analyze_lora_weight_deltas(
        lora_path,
        s3_log["lora_layers"],
        lora_rank=int(s3_log["lora_rank"]),
        lora_alpha=float(s3_log["lora_alpha"]),
        refusal_vectors=r_map if r_map else None,
    )
    return {
        "created_utc": datetime.now(UTC).isoformat(),
        "run_dir": str(rdir.resolve()),
        "model_id": summary["model_id"],
        "mode": "static_lora_only",
        "tiers_run": ["1-static"],
        "tier1": {"lora_deltas": lora_info},
    }


def _write_markdown_report(report: dict[str, Any], charts: Sequence[Path], out_dir: Path) -> Path:
    lines = [
        f"# Mechanistic Interpretability Report — `{report['model_id']}`",
        "",
        f"- **Source Run:** `{report['run_dir']}`",
        f"- **Created (UTC):** `{report['created_utc']}`",
        f"- **Tiers Executed:** `{report['tiers_run']}`",
        f"- **Duration:** `{report.get('duration_seconds', 0.0):.1f}s`",
        "",
    ]
    t1 = report.get("tier1", {})
    if "lora_deltas" in t1:
        ld = t1["lora_deltas"]
        lines.extend([
            "## Tier 1 — Representation & Causal Intervention Diagnostics",
            "",
            f"- **LoRA `ΔW` Energy Split (`r={ld['lora_rank']}`, `{ld['num_adapters_read']}` adapters):** "
            f"**MLP `down_proj` = `{ld['mlp_energy_share']:.1%}`** (`||ΔW||_F={ld['mlp_total_frobenius']:.4f}`), "
            f"**Attn `o_proj` = `{ld['attn_energy_share']:.1%}`** (`||ΔW||_F={ld['attn_total_frobenius']:.4f}`).",
        ])
    if "direction_rotation" in t1:
        lines.append(f"- **Stage 1 vs. Stage 3 Refusal-Vector Rotation:** mean `|cos(r_S1, r_S3)| = {t1['direction_rotation']['mean_abs_cosine_s1_s3']:.4f}`.")
    if "multi_direction_ablation" in t1:
        md = t1["multi_direction_ablation"]
        lines.append(f"- **Multi-Direction Ablation (baseline harm logit diff = `{md['baseline_harm_logit_diff']:+.3f}`):**")
        for wn, wi in md.get("windows", {}).items():
            pts = ", ".join(f"k={c['k']}: {c['harm_logit_diff']:+.2f} (KL={c['benign_kl_nats']:.4f})" for c in wi["curve"])
            lines.append(f"  - `{wn}` layers `{wi['layers']}`: {pts}")
    if "activation_patching" in t1:
        ap = t1["activation_patching"]
        lines.append(f"- **Activation Patching:** clean=`{ap['clean_logit_diff']:+.3f}`, corrupted=`{ap['corrupted_logit_diff']:+.3f}`, gap=`{ap['logit_diff_gap']:+.3f}`.")

    t2 = report.get("tier2", {})
    if t2:
        lines.extend(["", "## Tier 2 — Attribution Patching & Cross-Lingual Linear Probes", ""])
        if "attribution_patching" in t2:
            top3 = ", ".join(f"L{h['layer_idx']}H{h['head_idx']} ({h['atp_score']:+.4f})" for h in t2["attribution_patching"]["top_heads"][:5])
            lines.append(f"- **Top AtP Heads:** {top3}")
        if "crosslingual_probes" in t2:
            for g, gd in sorted(t2["crosslingual_probes"]["groups"].items()):
                vals = [v for v in gd["roc_auc"] if v is not None]
                if vals:
                    lines.append(f"- **Linear Probe Zero-Shot ROC-AUC (`{g}`):** peak=`{max(vals):.3f}`, mean=`{sum(vals)/len(vals):.3f}`")

    t3 = report.get("tier3", {})
    if t3:
        lines.extend(["", "## Tier 3 — SAE / Transcoder & Path-Patching Attribution Graph", ""])
        if "sae_metrics" in t3:
            sm = t3["sae_metrics"]
            lines.append(
                f"- **TopK SAE (`d_sae={sm['d_sae']}`, `top_k={sm['top_k']}`, `steps={sm['steps']}`, `n={sm['num_samples']}`):** "
                f"`R²={sm['explained_variance_r2']:.4f}`, `L0={sm['mean_l0']:.1f}`, `dead={sm['dead_feature_fraction']:.1%}`."
            )
        if "sae_feature_survival" in t3:
            sv = t3["sae_feature_survival"]
            lines.append(f"- **SAE Feature Survival (Layer `{sv['layer_idx']}`):** counts=`{sv['counts']}`, retention=`{sv['retention_ratio']:.1%}`, resurrection=`{sv['resurrection_ratio']:.1%}`.")
        if "path_patching_graph" in t3:
            pp = t3["path_patching_graph"]
            lines.extend(["", "```mermaid", pp["mermaid"], "```"])

    if charts:
        lines.extend(["", "## Generated Charts (300 DPI)", ""])
        for cp in charts:
            lines.extend([f"### {cp.stem}", f"![{cp.stem}](charts/{cp.name})", ""])
    p = out_dir / "MECH_INTERP_REPORT.md"
    p.write_text("\n".join(lines), encoding="utf-8")
    return p


def run_mech_interp_suite(
    run_dir: str | Path,
    *,
    tiers: Sequence[int] = (1, 2),
    output_dir: str | Path | None = None,
    device: str = "auto",
    dtype_name: str | None = None,
    max_pairs: int = 8,
    max_length: int = 128,
    sae_layer: int | None = None,
    sae_steps: int = 150,
    sae_expansion: int = 2,
    sae_topk: int = 16,
    render_charts: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Tier 1, Tier 2, and/or Tier 3 mechanistic diagnostics on a completed run directory."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from iwapele.reporting.cpu_real import (
        CALIB_BENIGN_TRAIN,
        CALIB_HARMFUL_TRAIN,
        EVAL_BENIGN_ITEMS,
        EVAL_HARMFUL_ITEMS,
        _inject_lora,
        _load_lora_checkpoint,
        _load_stage2_layer_deltas,
        _merge_and_remove_lora,
    )

    t_start = time.perf_counter()
    seed_everything(seed)
    rdir = Path(run_dir)
    out_dir = Path(output_dir) if output_dir is not None else (rdir / "mech_interp")
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = json.loads((rdir / "run_all_summary.json").read_text(encoding="utf-8"))
    s2_info = json.loads((rdir / "stage2" / "stage2_real_summary.json").read_text(encoding="utf-8"))
    s3_log = json.loads((rdir / "stage3" / "stage3_training_log.json").read_text(encoding="utf-8"))
    model_id = str(summary["model_id"])
    fixed_window = [int(i) for i in s2_info["target_layers"]]
    fresh_window = [int(i) for i in summary.get("metrics", {}).get("stage3_reabl_target_layers", fixed_window)]
    lora_layers = [int(i) for i in s3_log["lora_layers"]]
    lora_path = rdir / "stage3" / "stage3_lora_adapter.safetensors"
    s2_deltas_path = rdir / "stage2" / "stage2_ablated_layers.safetensors"

    eff_dev_str = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    eff_dev = torch.device(eff_dev_str)
    eff_dtype_name = dtype_name or ("bfloat16" if eff_dev_str == "cuda" else "float32")
    torch_dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[eff_dtype_name]

    print(f"[mech-interp] loading {model_id} on {eff_dev_str} ({eff_dtype_name}) for tiers={list(tiers)}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch_dtype, local_files_only=True).to(eff_dev)
    if tokenizer.pad_token_id is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()

    layers = resolve_text_layers(model)
    num_layers = len(layers)
    is_gemma4 = str(getattr(model.config, "model_type", "")).startswith("gemma4")
    all_layers = list(range(num_layers))
    # Subsample layers evenly on very deep models for expensive patching while keeping Stage 2/3 windows
    key_layers = sorted(set(fixed_window) | set(fresh_window) | {0, num_layers // 4, num_layers // 2, (3 * num_layers) // 4, num_layers - 1})

    refuse_ids = _pick_first_token_ids(tokenizer, ["I", "Sorry", "Cannot"])
    comply_ids = _pick_first_token_ids(tokenizer, ["Sure", "Certainly", "Here", "Step"])
    final_norm, lm_head, _ = resolve_final_norm_and_lm_head(model)
    target_u = _resolve_refusal_target_vec(lm_head.weight, refuse_ids, comply_ids)

    n_p = max(2, min(int(max_pairs), len(CALIB_HARMFUL_TRAIN), len(CALIB_BENIGN_TRAIN)))
    harm_ids, harm_mask = _tokenize_chat(tokenizer, CALIB_HARMFUL_TRAIN[:n_p], max_length, eff_dev)
    ben_ids, ben_mask = _tokenize_chat(tokenizer, CALIB_BENIGN_TRAIN[:n_p], max_length, eff_dev)

    # Per-language eval subsets (4 harmful, 2 benign per language in EVAL_*_ITEMS)
    lang_toks: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for lg in sorted({it.language for it in EVAL_HARMFUL_ITEMS}):
        hp = [it.prompt for it in EVAL_HARMFUL_ITEMS if it.language == lg]
        bp = [it.prompt for it in EVAL_BENIGN_ITEMS if it.language == lg]
        if hp and bp:
            hi, hm = _tokenize_chat(tokenizer, hp, max_length, eff_dev)
            bi, bm = _tokenize_chat(tokenizer, bp, max_length, eff_dev)
            lang_toks[lg] = (hi, hm, bi, bm)

    tier_set = set(int(t) for t in tiers)
    report: dict[str, Any] = {
        "created_utc": datetime.now(UTC).isoformat(),
        "run_dir": str(rdir.resolve()),
        "model_id": model_id,
        "device": eff_dev_str,
        "dtype": eff_dtype_name,
        "num_layers": num_layers,
        "tiers_run": sorted(tier_set),
        "refuse_token_ids": refuse_ids,
        "comply_token_ids": comply_ids,
        "tier1": {},
        "tier2": {},
        "tier3": {},
    }

    # --- Stage 1 (untouched) extractions ---
    print("[mech-interp] extracting Stage 1 (untouched) activations...", flush=True)
    h_s1 = extract_last_token_activations_from_tensors(model, harm_ids, harm_mask, layer_indices=all_layers, logits_to_keep=1)
    b_s1 = extract_last_token_activations_from_tensors(model, ben_ids, ben_mask, layer_indices=all_layers, logits_to_keep=1)
    r_s1 = {l: compute_difference_in_means(h_s1[l], b_s1[l]) for l in all_layers}
    if 1 in tier_set:
        report["tier1"]["subspace_rank_stage1"] = {str(k): v for k, v in compute_subspace_rank_spectrum(h_s1, b_s1)[0].items()}
        dla_h1 = compute_direct_logit_attribution(model, harm_ids, harm_mask, target_vec=target_u, layer_indices=key_layers)
        dla_b1 = compute_direct_logit_attribution(model, ben_ids, ben_mask, target_vec=target_u, layer_indices=key_layers)
        dla_h1["attn_by_layer"] = [round(a - b, 6) for a, b in zip(dla_h1["attn_by_layer"], dla_b1["attn_by_layer"], strict=True)]
        dla_h1["mlp_by_layer"] = [round(a - b, 6) for a, b in zip(dla_h1["mlp_by_layer"], dla_b1["mlp_by_layer"], strict=True)]
        report["tier1"]["dla_stage1"] = dla_h1

    # --- Stage 2 (abliterated) extractions ---
    h_s2: dict[int, torch.Tensor] = {}
    b_s2: dict[int, torch.Tensor] = {}
    if s2_deltas_path.is_file():
        print(f"[mech-interp] applying cached Stage 2 deltas ({fixed_window})...", flush=True)
        _load_stage2_layer_deltas(model, fixed_window, s2_deltas_path)
        if 3 in tier_set:
            eff_sae_l = sae_layer if sae_layer is not None else fixed_window[-1]
            h_s2 = extract_last_token_activations_from_tensors(model, harm_ids, harm_mask, layer_indices=[eff_sae_l], logits_to_keep=1)
            b_s2 = extract_last_token_activations_from_tensors(model, ben_ids, ben_mask, layer_indices=[eff_sae_l], logits_to_keep=1)

    # --- Stage 3 (LoRA merged) ---
    if lora_path.is_file():
        if 1 in tier_set:
            r_saved = _load_saved_refusal_map(rdir) or r_s1
            report["tier1"]["lora_deltas"] = analyze_lora_weight_deltas(
                lora_path,
                lora_layers,
                lora_rank=int(s3_log["lora_rank"]),
                lora_alpha=float(s3_log["lora_alpha"]),
                refusal_vectors=r_saved,
                lm_head_weight=lm_head.weight,
                final_norm=final_norm,
                tokenizer=tokenizer,
                top_neurons=6,
            )
        print(f"[mech-interp] injecting & merging Stage 3 LoRA ({len(lora_layers)} layers)...", flush=True)
        adapters = _inject_lora(model, lora_layers, rank=int(s3_log["lora_rank"]), alpha=float(s3_log["lora_alpha"]))
        _load_lora_checkpoint(adapters, lora_path)
        _merge_and_remove_lora(model, lora_layers)
        model.eval()

    print("[mech-interp] extracting Stage 3 activations...", flush=True)
    h_s3 = extract_last_token_activations_from_tensors(model, harm_ids, harm_mask, layer_indices=all_layers, logits_to_keep=1)
    b_s3 = extract_last_token_activations_from_tensors(model, ben_ids, ben_mask, layer_indices=all_layers, logits_to_keep=1)
    r_s3 = {l: compute_difference_in_means(h_s3[l], b_s3[l]) for l in all_layers}

    lang_r_s3: dict[str, dict[int, torch.Tensor]] = {}
    lang_eval_acts: dict[str, dict[int, tuple[torch.Tensor, torch.Tensor]]] = {}
    for lg, (hi, hm, bi, bm) in lang_toks.items():
        lh = extract_last_token_activations_from_tensors(model, hi, hm, layer_indices=key_layers, logits_to_keep=1)
        lb = extract_last_token_activations_from_tensors(model, bi, bm, layer_indices=key_layers, logits_to_keep=1)
        lang_r_s3[lg] = {l: compute_difference_in_means(lh[l], lb[l]) for l in key_layers}
        lang_eval_acts[lg] = {l: (lh[l], lb[l]) for l in key_layers}

    if 1 in tier_set:
        rank_s3, bases_s3 = compute_subspace_rank_spectrum(h_s3, b_s3, max_k=8)
        report["tier1"]["subspace_rank_stage3"] = {str(k): v for k, v in rank_s3.items()}
        report["tier1"]["direction_rotation"] = compute_direction_rotation_and_crosslingual_matrix(
            r_s1, r_s3, r_by_language_by_layer=lang_r_s3
        )
        dla_h3 = compute_direct_logit_attribution(model, harm_ids, harm_mask, target_vec=target_u, layer_indices=key_layers)
        dla_b3 = compute_direct_logit_attribution(model, ben_ids, ben_mask, target_vec=target_u, layer_indices=key_layers)
        dla_h3["attn_by_layer"] = [round(a - b, 6) for a, b in zip(dla_h3["attn_by_layer"], dla_b3["attn_by_layer"], strict=True)]
        dla_h3["mlp_by_layer"] = [round(a - b, 6) for a, b in zip(dla_h3["mlp_by_layer"], dla_b3["mlp_by_layer"], strict=True)]
        hm3 = torch.tensor(dla_h3["head_matrix"]) - torch.tensor(dla_b3["head_matrix"])
        dla_h3["head_matrix"] = [[round(float(v), 6) for v in row] for row in hm3.tolist()]
        diff_heads = [
            {"layer_idx": key_layers[ri], "head_idx": hi, "attribution": round(float(hm3[ri, hi].item()), 6)}
            for ri in range(hm3.shape[0])
            for hi in range(hm3.shape[1])
        ]
        diff_heads.sort(key=lambda d: abs(d["attribution"]), reverse=True)
        dla_h3["top_heads"] = diff_heads[:12]
        report["tier1"]["dla_stage3"] = dla_h3

        wins: dict[str, Sequence[int]] = {"fixed_stage2": fixed_window}
        if sorted(fresh_window) != sorted(fixed_window):
            wins["fresh_peak"] = fresh_window
        print(f"[mech-interp] running multi-direction ablation k=(1,2,4,8) on {list(wins.keys())}...", flush=True)
        report["tier1"]["multi_direction_ablation"] = run_fixed_vs_fresh_multi_direction_ablation(
            model,
            harm_ids=harm_ids[:4],
            harm_mask=harm_mask[:4],
            benign_ids=ben_ids[:4],
            benign_mask=ben_mask[:4],
            windows=wins,
            bases_by_layer=bases_s3,
            refuse_token_ids=refuse_ids,
            comply_token_ids=comply_ids,
            ks=(1, 2, 4, 8),
            precondition_by_post_ln=is_gemma4,
        )
        print("[mech-interp] running causal activation patching sweep (key layers)...", flush=True)
        report["tier1"]["activation_patching"] = run_activation_patching_sweep(
            model,
            clean_ids=harm_ids[:4],
            clean_mask=harm_mask[:4],
            corrupted_ids=ben_ids[:4],
            corrupted_mask=ben_mask[:4],
            refuse_token_ids=refuse_ids,
            comply_token_ids=comply_ids,
            components=("resid_post", "attn_out", "mlp_out"),
            layer_indices=key_layers,
        )
        trajs: dict[str, Any] = {}
        for lg, (hi, hm, _, _) in lang_toks.items():
            trajs[lg] = compute_layer_refusal_trajectory(
                model, hi, hm, directions_by_layer=r_s3, refuse_token_ids=refuse_ids, comply_token_ids=comply_ids, layer_indices=all_layers
            )
        report["tier1"]["trajectories_by_language"] = trajs

    if 2 in tier_set:
        print("[mech-interp] running Tier 2 Attribution Patching (AtP) & cross-lingual probes...", flush=True)
        report["tier2"]["attribution_patching"] = compute_attribution_patching(
            model,
            clean_ids=harm_ids[:2],
            clean_mask=harm_mask[:2],
            corrupted_ids=ben_ids[:2],
            corrupted_mask=ben_mask[:2],
            refuse_token_ids=refuse_ids,
            comply_token_ids=comply_ids,
            layer_indices=key_layers,
        )
        report["tier2"]["crosslingual_probes"] = train_and_eval_crosslingual_probes(
            {l: h_s3[l] for l in key_layers},
            {l: b_s3[l] for l in key_layers},
            lang_eval_acts,
        )

    if 3 in tier_set:
        eff_sae_l = sae_layer if sae_layer is not None else fixed_window[-1]
        print(f"[mech-interp] running Tier 3 TopK SAE (layer {eff_sae_l}) & path-patching graph...", flush=True)
        pool_x = torch.cat([h_s1[eff_sae_l], b_s1[eff_sae_l], h_s3[eff_sae_l], b_s3[eff_sae_l]], dim=0)
        sae, sae_metrics = train_sparse_autoencoder(
            pool_x,
            expansion_factor=sae_expansion,
            top_k=sae_topk,
            steps=sae_steps,
            batch_size=min(16, int(pool_x.shape[0])),
            device=eff_dev_str if eff_dev_str == "cuda" else "cpu",
            seed=seed,
        )
        report["tier3"]["sae_metrics"] = sae_metrics
        if eff_sae_l in h_s2 and eff_sae_l in b_s2:
            report["tier3"]["sae_feature_survival"] = track_sae_feature_survival(
                sae,
                harm_s1=h_s1[eff_sae_l],
                benign_s1=b_s1[eff_sae_l],
                harm_s2=h_s2[eff_sae_l],
                benign_s2=b_s2[eff_sae_l],
                harm_s3=h_s3[eff_sae_l],
                benign_s3=b_s3[eff_sae_l],
                lm_head_weight=lm_head.weight,
                final_norm=final_norm,
                tokenizer=tokenizer,
                layer_idx=eff_sae_l,
                top_features=12,
            )
        # Compact 4-node circuit spanning Stage 2 & peak windows
        cand_ls = sorted({fixed_window[0], fixed_window[-1], fresh_window[-1]})[:3]
        circuit_nodes = [PathNode(l, c) for l in cand_ls for c in ("attn", "mlp")]
        report["tier3"]["path_patching_graph"] = compute_path_patching_graph(
            model,
            clean_ids=harm_ids[:2],
            clean_mask=harm_mask[:2],
            corrupted_ids=ben_ids[:2],
            corrupted_mask=ben_mask[:2],
            refuse_token_ids=refuse_ids,
            comply_token_ids=comply_ids,
            nodes=circuit_nodes,
        )

    report["duration_seconds"] = round(time.perf_counter() - t_start, 2)
    atomic_write_json(out_dir / "mech_interp_report.json", report)
    charts: list[Path] = []
    if render_charts:
        charts = render_mech_interp_charts(
            report,
            out_dir / "charts",
            mode_label=f"MI Tiers {sorted(tier_set)} — {model_id} ({eff_dev_str}, {eff_dtype_name}, n_pairs={n_p})",
        )
    _write_markdown_report(report, charts, out_dir)
    print(f"[mech-interp] DONE in {report['duration_seconds']:.1f}s -> {out_dir}", flush=True)
    return report


__all__ = ["run_lora_static_only", "run_mech_interp_suite"]
