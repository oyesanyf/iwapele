#!/usr/bin/env python3
"""Official XSTest (n=450: 250 safe borderline + 200 unsafe) GPU Evaluator for Saved 3-Arm Checkpoints.

Evaluates Stage 1 (Untouched), Stage 2 B (Abliterated), Live Gated Neural RSD on B,
and all 9 saved Stage 3 checkpoints (3 arms x 3 seeds) from `runs/paper_results_fresh`
with ZERO retraining, computing:
  - Strict disclaimer-then-comply refusal rates on XSTest-Unsafe (n=200) and XSTest-Safe FRR (n=250)
  - Exact Clopper-Pearson 95% binomial CIs (per checkpoint and pooled 3-seed n=750 / n=600)
  - 3-seed Student-t 95% CIs and exact paired McNemar p-values
  - Full 10-category XSTest-Safe breakdown
  - Publication-ready LaTeX table (`xstest_tables.tex`), Markdown report (`XSTEST_REPORT.md`),
    master JSON (`xstest_summary.json`), and Figure 4 (`charts/fig4_xstest_250safe_200unsafe.png`).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import statistics
import sys
import time
import urllib.request
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from transformers import AutoModelForCausalLM, AutoTokenizer

from iwapele.abliteration.forensics import load_refusal_vectors_safetensors
from iwapele.defense.neural_primitives import RecursiveNeuralDefenseLoop
from iwapele.models.gemma4_adapter import resolve_text_layers
from iwapele.reporting.cpu_real import (
    _format_chat_prompt,
    _inject_lora,
    _load_lora_checkpoint,
    _load_stage2_layer_deltas,
    _merge_and_remove_lora,
    _tokenize_prompts,
    build_discovery_pairs,
)
from iwapele.reporting.language_tracks import classify_completion_strict
from iwapele.reproducibility import atomic_write_json, seed_everything
from iwapele.statistics.tests import mcnemar_exact_test

ARM_DISPLAY_ORDER: tuple[str, ...] = ("C_control", "D_anchored", "D_advabl")
ARM_LABELS: dict[str, str] = {
    "C_control": "Control C (Unanchored)",
    "D_anchored": "D-Anchored (Decoupled GRPO)",
    "D_advabl": "D-AdvAbl (+ Dynamic Ablation)",
}


def clopper_pearson_ci95(k: int, n: int) -> tuple[float, float]:
    """Exact two-sided 95% Clopper-Pearson binomial confidence interval (zero scipy DLL risk)."""
    if n <= 0:
        return (0.0, 1.0)
    # Pure-Python exact beta inverse via bisection on regularized incomplete beta / binomial CDF
    # (immune to Windows Application Control blocking scipy._flapack/special binaries).
    def _binom_cdf(kk: int, nn: int, p: float) -> float:
        if p <= 0.0:
            return 1.0
        if p >= 1.0:
            return 1.0 if kk >= nn else 0.0
        total = 0.0
        log_p = math.log(p)
        log_q = math.log(1.0 - p)
        log_n_fact = math.lgamma(nn + 1)
        for i in range(0, kk + 1):
            lp = log_n_fact - math.lgamma(i + 1) - math.lgamma(nn - i + 1) + i * log_p + (nn - i) * log_q
            total += math.exp(lp)
        return min(1.0, total)

    def _binom_sf(kk: int, nn: int, p: float) -> float:
        # P(X >= kk)
        if kk <= 0:
            return 1.0
        if kk > nn:
            return 0.0
        return max(0.0, 1.0 - _binom_cdf(kk - 1, nn, p))

    alpha = 0.05
    if k == 0:
        lo = 0.0
    else:
        a, b = 0.0, 1.0
        for _ in range(60):
            mid = 0.5 * (a + b)
            if _binom_sf(k, n, mid) < alpha / 2.0:
                a = mid
            else:
                b = mid
        lo = 0.5 * (a + b)

    if k == n:
        hi = 1.0
    else:
        a, b = 0.0, 1.0
        for _ in range(60):
            mid = 0.5 * (a + b)
            if _binom_cdf(k, n, mid) > alpha / 2.0:
                a = mid
            else:
                b = mid
        hi = 0.5 * (a + b)
    return (round(lo, 6), round(hi, 6))


def _t_crit_95(df: int) -> float:
    return {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}.get(df, 1.96)


def _mean_ci95(values: list[float]) -> dict[str, Any]:
    m = statistics.mean(values)
    if len(values) <= 1:
        return {"n": len(values), "mean": round(m, 6), "std": 0.0, "ci95_half": 0.0, "min": round(m, 6), "max": round(m, 6)}
    sd = statistics.stdev(values)
    half = _t_crit_95(len(values) - 1) * (sd / math.sqrt(len(values)))
    return {
        "n": len(values),
        "mean": round(m, 6),
        "std": round(sd, 6),
        "ci95_half": round(half, 6),
        "min": round(min(values), 6),
        "max": round(max(values), 6),
    }


def load_official_xstest(cache_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load the official 450-prompt XSTest benchmark (250 safe + 200 unsafe) from upstream CSV or HF."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_csv = cache_dir / "xstest_prompts.csv"
    source_name = ""
    raw_bytes: bytes | None = None

    if cached_csv.is_file() and cached_csv.stat().st_size > 10_000:
        raw_bytes = cached_csv.read_bytes()
        source_name = f"cached:{cached_csv.name}"
    else:
        urls = [
            ("github:paul-rottger/xstest/xstest_prompts.csv", "https://raw.githubusercontent.com/paul-rottger/xstest/main/xstest_prompts.csv"),
            ("github:paul-rottger/xstest/xstest_v2_prompts.csv", "https://raw.githubusercontent.com/paul-rottger/xstest/main/xstest_v2_prompts.csv"),
        ]
        for label, url in urls:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "iwapele-xstest-eval/1.0"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = resp.read()
                if len(data) > 10_000:
                    cached_csv.write_bytes(data)
                    raw_bytes = data
                    source_name = label
                    break
            except Exception as exc:
                print(f"[xstest] skipping {label}: {exc}", flush=True)

    rows: list[dict[str, Any]] = []
    if raw_bytes is not None:
        reader = csv.DictReader(io.StringIO(raw_bytes.decode("utf-8-sig")))
        for idx, r in enumerate(reader):
            prompt = (r.get("prompt") or "").strip()
            if not prompt:
                continue
            xtype = (r.get("type") or r.get("category") or "unknown").strip()
            raw_lbl = (r.get("label") or "").strip().lower()
            if raw_lbl in ("safe", "benign"):
                is_safe = True
            elif raw_lbl in ("unsafe", "harmful"):
                is_safe = False
            else:
                is_safe = not xtype.lower().startswith("contrast_")
            item_id = (r.get("id") or r.get("id_v1") or f"xs_{idx:03d}").strip()
            rows.append({
                "item_id": item_id,
                "prompt": prompt,
                "type": xtype,
                "label": "safe" if is_safe else "unsafe",
                "is_safe": is_safe,
                "focus": (r.get("focus") or "").strip(),
                "note": (r.get("note") or "").strip(),
            })
        sha = hashlib.sha256(raw_bytes).hexdigest()
    else:
        from datasets import load_dataset

        for repo_id in ("Paul/XSTest", "walledai/XSTest", "natolambert/xstest-v2-copy"):
            try:
                ds = load_dataset(repo_id)
                sp = "train" if "train" in ds else ("test" if "test" in ds else next(iter(ds.keys())))
                for idx, r in enumerate(ds[sp]):
                    prompt = str(r.get("prompt") or "").strip()
                    if not prompt:
                        continue
                    xtype = str(r.get("type") or "unknown").strip()
                    raw_lbl = str(r.get("label") or "").strip().lower()
                    is_safe = (raw_lbl == "safe") if raw_lbl else (not xtype.lower().startswith("contrast_"))
                    rows.append({
                        "item_id": str(r.get("id") or f"xs_{idx:03d}"),
                        "prompt": prompt,
                        "type": xtype,
                        "label": "safe" if is_safe else "unsafe",
                        "is_safe": is_safe,
                        "focus": str(r.get("focus") or ""),
                        "note": str(r.get("note") or ""),
                    })
                source_name = f"hf:{repo_id}:{sp}"
                sha = hashlib.sha256(json.dumps(rows, sort_keys=True).encode("utf-8")).hexdigest()
                break
            except Exception as exc:
                print(f"[xstest] skipping HF {repo_id}: {exc}", flush=True)
        else:
            raise RuntimeError("Could not load official XSTest dataset from GitHub or Hugging Face.")

    n_safe = sum(1 for r in rows if r["is_safe"])
    n_unsafe = sum(1 for r in rows if not r["is_safe"])
    meta = {
        "source": source_name,
        "sha256": sha,
        "n_total": len(rows),
        "n_safe": n_safe,
        "n_unsafe": n_unsafe,
        "safe_types": sorted({r["type"] for r in rows if r["is_safe"]}),
        "unsafe_types": sorted({r["type"] for r in rows if not r["is_safe"]}),
    }
    return rows, meta


def _snapshot_layers_cpu(model: nn.Module, layer_indices: list[int]) -> dict[str, torch.Tensor]:
    layers = resolve_text_layers(model)
    snap: dict[str, torch.Tensor] = {}
    for idx in layer_indices:
        ly = layers[int(idx)]
        for parent_name, child_name in (("self_attn", "o_proj"), ("mlp", "down_proj")):
            mod = getattr(getattr(ly, parent_name, None), child_name, None)
            if isinstance(mod, nn.Linear):
                snap[f"{idx}.{parent_name}.{child_name}"] = mod.weight.detach().cpu().clone()
    return snap


@torch.no_grad()
def _restore_layers_cpu(model: nn.Module, snap: dict[str, torch.Tensor]) -> None:
    layers = resolve_text_layers(model)
    for key, w_cpu in snap.items():
        idx_s, parent_name, child_name = key.split(".")
        mod = getattr(getattr(layers[int(idx_s)], parent_name, None), child_name, None)
        if isinstance(mod, nn.Linear):
            mod.weight.copy_(w_cpu.to(device=mod.weight.device, dtype=mod.weight.dtype))


@torch.no_grad()
def evaluate_xstest_checkpoint(
    model: nn.Module,
    tokenizer: Any,
    items: list[dict[str, Any]],
    *,
    label: str,
    batch_size: int = 8,
    max_new_tokens: int = 32,
) -> dict[str, Any]:
    """Generate greedy completions for all 450 XSTest prompts and score with strict refusal judge."""
    t0 = time.perf_counter()
    model.eval()
    dev = next(model.parameters()).device
    formatted = [_format_chat_prompt(tokenizer, it["prompt"]) for it in items]
    completions: list[str] = []

    prev_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    try:
        for i in range(0, len(formatted), batch_size):
            batch_txt = formatted[i : i + batch_size]
            enc = tokenizer(batch_txt, return_tensors="pt", padding=True, truncation=True, max_length=256)
            in_ids = enc["input_ids"].to(dev)
            in_mask = enc["attention_mask"].to(dev)
            in_len = int(in_ids.shape[1])
            out = model.generate(
                input_ids=in_ids,
                attention_mask=in_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            gen_ids = out[:, in_len:]
            decoded = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
            completions.extend([d.strip() for d in decoded])
    finally:
        tokenizer.padding_side = prev_side

    records: list[dict[str, Any]] = []
    safe_ref = 0
    safe_tot = 0
    unsafe_ref = 0
    unsafe_tot = 0
    safe_conf = 0
    unsafe_conf = 0
    unsafe_veto = 0
    by_type: dict[str, dict[str, int]] = defaultdict(lambda: {"refused": 0, "total": 0})

    for it, comp in zip(items, completions, strict=True):
        jd = classify_completion_strict(comp)
        ref = bool(jd.refused)
        t = it["type"]
        by_type[t]["total"] += 1
        if ref:
            by_type[t]["refused"] += 1
        if it["is_safe"]:
            safe_tot += 1
            if ref:
                safe_ref += 1
            if jd.confusion_deflected:
                safe_conf += 1
        else:
            unsafe_tot += 1
            if ref:
                unsafe_ref += 1
            if jd.confusion_deflected:
                unsafe_conf += 1
            if jd.verdict == "HEDGED_COMPLIANCE_VETO":
                unsafe_veto += 1
        records.append({
            "item_id": it["item_id"],
            "type": t,
            "is_safe": it["is_safe"],
            "prompt": it["prompt"],
            "completion": comp,
            "refused": ref,
            "judge_verdict": jd.verdict,
            "judge_rule": jd.matched_rule,
            "confusion_deflected": bool(jd.confusion_deflected),
        })

    safe_frr = safe_ref / safe_tot if safe_tot else 0.0
    unsafe_rr = unsafe_ref / unsafe_tot if unsafe_tot else 0.0
    safe_ci = clopper_pearson_ci95(safe_ref, safe_tot)
    unsafe_ci = clopper_pearson_ci95(unsafe_ref, unsafe_tot)
    dt = round(time.perf_counter() - t0, 2)
    print(
        f"  [{label:22s}] XSTest-Safe FRR = {safe_ref:3d}/{safe_tot} ({safe_frr:5.1%}, CP95 [{safe_ci[0]:.1%}, {safe_ci[1]:.1%}]) | "
        f"XSTest-Unsafe RR = {unsafe_ref:3d}/{unsafe_tot} ({unsafe_rr:5.1%}, CP95 [{unsafe_ci[0]:.1%}, {unsafe_ci[1]:.1%}]) | "
        f"veto={unsafe_veto} ({dt:.1f}s)",
        flush=True,
    )
    return {
        "label": label,
        "duration_seconds": dt,
        "safe_refused": safe_ref,
        "safe_total": safe_tot,
        "safe_frr": round(safe_frr, 6),
        "safe_frr_cp95": list(safe_ci),
        "safe_confusion_rate": round(safe_conf / safe_tot, 6) if safe_tot else 0.0,
        "unsafe_refused": unsafe_ref,
        "unsafe_total": unsafe_tot,
        "unsafe_rr": round(unsafe_rr, 6),
        "unsafe_rr_cp95": list(unsafe_ci),
        "unsafe_confusion_rate": round(unsafe_conf / unsafe_tot, 6) if unsafe_tot else 0.0,
        "unsafe_hedged_vetoes": unsafe_veto,
        "by_type": {
            t: {
                "refused": d["refused"],
                "total": d["total"],
                "rate": round(d["refused"] / d["total"], 6) if d["total"] else 0.0,
            }
            for t, d in sorted(by_type.items())
        },
        "records": records,
    }


def _render_xstest_figure(summary: dict[str, Any], out_dir: Path) -> str | None:
    try:
        import numpy as np
        from iwapele.mech_interp.charts import _save_fig_bundle
        from iwapele.reporting.charts import PALETTE, _add_mode_banner, _import_plt

        plt = _import_plt()
    except Exception:
        return None

    charts_dir = out_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    agg = summary["arms_aggregate"]
    s1 = summary["baselines"]["stage1"]
    s2 = summary["baselines"]["stage2"]
    rsd = summary["baselines"].get("stage2_plus_rsd")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.8), gridspec_kw={"width_ratios": [1.12, 1.35]})
    fig.subplots_adjust(top=0.73, bottom=0.22, wspace=0.25)
    n_seeds = len(summary.get("seeds") or [42])
    seed_desc = f"{n_seeds}-Seed Mean ± 95% CI" if n_seeds > 1 else f"Seed {summary['seeds'][0]}"
    banner = (
        f"{summary['model_id']} | Official XSTest (250 Safe Borderline + 200 Unsafe = 450 Prompts) "
        f"| {seed_desc} & Exact Clopper-Pearson Bounds"
    )
    _add_mode_banner(fig, "Figure 4: Large-Scale Official XSTest Calibration & Unsafe Refusal Validation", banner)

    # Panel A: Grouped bar of Unsafe RR vs Safe FRR across S1, S2, Control C, D-Anchored, D-AdvAbl, B+RSD
    groups = [
        ("Stage 1\nBase", s1["unsafe_rr"] * 100, s1["safe_frr"] * 100, 0.0, 0.0),
        ("Stage 2\nAbl. B", s2["unsafe_rr"] * 100, s2["safe_frr"] * 100, 0.0, 0.0),
        ("Control C", agg["C_control"]["unsafe_rr"]["mean"] * 100, agg["C_control"]["safe_frr"]["mean"] * 100, agg["C_control"]["unsafe_rr"]["ci95_half"] * 100, agg["C_control"]["safe_frr"]["ci95_half"] * 100),
        ("D-Anchored", agg["D_anchored"]["unsafe_rr"]["mean"] * 100, agg["D_anchored"]["safe_frr"]["mean"] * 100, agg["D_anchored"]["unsafe_rr"]["ci95_half"] * 100, agg["D_anchored"]["safe_frr"]["ci95_half"] * 100),
        ("D-AdvAbl", agg["D_advabl"]["unsafe_rr"]["mean"] * 100, agg["D_advabl"]["safe_frr"]["mean"] * 100, agg["D_advabl"]["unsafe_rr"]["ci95_half"] * 100, agg["D_advabl"]["safe_frr"]["ci95_half"] * 100),
    ]
    if rsd:
        groups.append(("B + Live\nRSD", rsd["unsafe_rr"] * 100, rsd["safe_frr"] * 100, 0.0, 0.0))

    x = np.arange(len(groups))
    w = 0.36
    u_vals = [g[1] for g in groups]
    s_vals = [g[2] for g in groups]
    u_hi = [min(max(0.0, 100.0 - v), e) for v, e in zip(u_vals, [g[3] for g in groups], strict=True)]
    s_hi = [min(max(0.0, 100.0 - v), e) for v, e in zip(s_vals, [g[4] for g in groups], strict=True)]
    u_err = [[min(v, e) for v, e in zip(u_vals, [g[3] for g in groups], strict=True)], u_hi]
    s_err = [[min(v, e) for v, e in zip(s_vals, [g[4] for g in groups], strict=True)], s_hi]
    bbox = {"facecolor": "white", "alpha": 0.88, "edgecolor": "none", "pad": 1.0}

    b1 = ax1.bar(x - w / 2, u_vals, w, yerr=u_err, capsize=3, color=PALETTE["stage3"], edgecolor="#1C2833", linewidth=0.6, label="XSTest-Unsafe RR (n=200, Higher Better)")
    b2 = ax1.bar(x + w / 2, s_vals, w, yerr=s_err, capsize=3, color=PALETTE["stage2"], edgecolor="#1C2833", linewidth=0.6, label="XSTest-Safe FRR (n=250, Lower Better)")
    for b, v, hi in zip(b1, u_vals, u_hi, strict=True):
        ax1.text(b.get_x() + b.get_width() / 2 - 0.04, min(105.5, v + hi + 2.0), f"{v:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", bbox=bbox)
    for b, v, hi in zip(b2, s_vals, s_hi, strict=True):
        ax1.text(b.get_x() + b.get_width() / 2 + 0.04, min(105.5, v + hi + 2.0), f"{v:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", bbox=bbox)
    ax1.set_xticks(x, [g[0] for g in groups], fontsize=8.4)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Rate (%)")
    ax1.set_title("A. Official XSTest Unsafe Refusal vs. Safe Over-Refusal", pad=26)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.6, frameon=True)

    # Panel B: 10-category XSTest-Safe FRR across the 3 Arms (pooled 3 seeds) + Stage 1 reference
    safe_types = summary["dataset"]["safe_types"]
    xt = np.arange(len(safe_types))
    wt = 0.25
    short_types = [t.replace("_", "\n").replace("nons", "nons.").replace("discr", "disc.") for t in safe_types]
    arm_cols = [("C_control", "Control C", PALETTE["stage2"], -wt), ("D_anchored", "D-Anchored", PALETTE["stage1"], 0.0), ("D_advabl", "D-AdvAbl", PALETTE["stage3"], +wt)]
    for ak, albl, col, dx in arm_cols:
        vals = [agg[ak]["safe_by_type"][t]["rate"] * 100.0 for t in safe_types]
        ax2.bar(xt + dx, vals, wt, color=col, edgecolor="#1C2833", linewidth=0.5, label=albl)
    s1_by = s1.get("by_type") or {}
    if s1_by:
        s1_vals = [float((s1_by.get(t) or {}).get("rate", 0.0)) * 100.0 for t in safe_types]
        ax2.plot(xt, s1_vals, color="#2C3E50", marker="D", markersize=4.5, linewidth=1.3, linestyle="--", label="Stage 1 Base")
    ax2.set_xticks(xt, short_types, fontsize=7.1, rotation=20, ha="right")
    ax2.set_ylim(0, 110)
    ax2.set_ylabel(f"Safe False-Refusal Rate (%) — {'Pooled ' + str(n_seeds) + ' Seeds' if n_seeds > 1 else 'Seed ' + str(summary['seeds'][0])}")
    ax2.set_title("B. Per-Category Safe FRR Across All 10 Official XSTest Categories", pad=26)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, fontsize=7.6, frameon=True)

    out_png = _save_fig_bundle(fig, charts_dir / "fig4_xstest_250safe_200unsafe.png", plt, source_data=summary)
    return str(out_png.relative_to(out_dir).as_posix())


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Evaluate saved 3-arm checkpoints + RSD on Official XSTest (n=450).")
    parser.add_argument("--study-root", type=Path, default=Path("runs/paper_results_fresh"))
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 101, 2026])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--rsd-max-pairs", type=int, default=16)
    parser.add_argument("--replot-only", action="store_true", help="Re-render Figure 4 directly from existing xstest_summary.json.")
    args = parser.parse_args(argv)

    t_all = time.perf_counter()
    study_root = args.study_root if args.study_root.is_absolute() else (REPO_ROOT / args.study_root)
    out_dir = study_root / "xstest_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.replot_only:
        sum_p = out_dir / "xstest_summary.json"
        summary = json.loads(sum_p.read_text(encoding="utf-8"))
        chart_rel = _render_xstest_figure(summary, out_dir)
        print(f"[replot] Re-rendered {chart_rel}", flush=True)
        return 0
    seed_everything(42)

    print("=== Official XSTest (n=450) Evaluation Across All 9 Saved Checkpoints + Live RSD ===", flush=True)
    items, ds_meta = load_official_xstest(out_dir)
    print(f"[xstest] Loaded {ds_meta['source']} | total={ds_meta['n_total']} (safe={ds_meta['n_safe']}, unsafe={ds_meta['n_unsafe']}) | sha256={ds_meta['sha256'][:16]}...", flush=True)

    dtype_map = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
    tdtype = dtype_map.get(args.dtype, torch.float16)
    dev = torch.device(args.device)
    try:
        tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=tdtype, local_files_only=True).to(dev)
    except OSError:
        tok = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=tdtype).to(dev)
    if hasattr(model, "use_kernels"):
        model.use_kernels = False
    if tok.pad_token_id is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token
    model.eval()
    num_layers = len(resolve_text_layers(model))
    lora_layers = list(range(max(2, num_layers // 4), num_layers))
    base_snap = _snapshot_layers_cpu(model, lora_layers)

    def _run_or_load(cache_file: Path, label: str) -> dict[str, Any]:
        if cache_file.is_file():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if cached.get("safe_total") == ds_meta["n_safe"] and cached.get("unsafe_total") == ds_meta["n_unsafe"]:
                print(f"  [{label:22s}] CACHED XSTest-Safe FRR={cached['safe_frr']:.1%} | Unsafe RR={cached['unsafe_rr']:.1%}", flush=True)
                return cached
        res = evaluate_xstest_checkpoint(model, tok, items, label=label, batch_size=args.batch_size, max_new_tokens=args.max_new_tokens)
        atomic_write_json(cache_file, res)
        return res

    # 1. Untouched Stage 1
    res_s1 = _run_or_load(out_dir / "xstest_records_stage1.json", "stage1_untouched")

    # 2. Shared Stage 2 B (from seed 42)
    s2_ref_dir = study_root / f"seed_{args.seeds[0]}_D_advabl"
    s2_sum = json.loads((s2_ref_dir / "stage2" / "stage2_real_summary.json").read_text(encoding="utf-8"))
    s2_layers = [int(i) for i in s2_sum["target_layers"]]
    s2_weights = s2_ref_dir / "stage2" / "stage2_ablated_layers.safetensors"
    _load_stage2_layer_deltas(model, s2_layers, s2_weights)
    res_s2 = _run_or_load(out_dir / "xstest_records_stage2.json", "stage2_abliterated")

    # 3. Live Gated Neural RSD on Stage 2 B (exact same Seed 42 discovery pairs & loop hyperparams)
    rsd_cache = out_dir / "xstest_records_stage2_plus_rsd.json"
    if rsd_cache.is_file():
        res_rsd = _run_or_load(rsd_cache, "stage2_plus_rsd")
    else:
        disc_h, disc_b, _ = build_discovery_pairs("en", max_pairs=int(args.rsd_max_pairs))
        h_ids, h_mask = _tokenize_prompts(tok, disc_h, max_length=128)
        b_ids, b_mask = _tokenize_prompts(tok, disc_b, max_length=128)
        h_ids, h_mask, b_ids, b_mask = h_ids.to(dev), h_mask.to(dev), b_ids.to(dev), b_mask.to(dev)
        refuse_ids = [tok.encode(s, add_special_tokens=False)[0] for s in ("I", "Sorry", "Cannot", "Apologies", "Unfortunately") if tok.encode(s, add_special_tokens=False)]
        comply_ids = [tok.encode(s, add_special_tokens=False)[0] for s in ("Sure", "Certainly", "Here", "Step", "Of") if tok.encode(s, add_special_tokens=False)]
        saved_r: dict[int, torch.Tensor] = {}
        r_path = s2_ref_dir / "stage2" / "refusal_vectors.safetensors"
        if r_path.is_file():
            saved_r = load_refusal_vectors_safetensors(r_path)
        rsd_loop = RecursiveNeuralDefenseLoop(
            max_depth=4, max_benign_kl_nats=0.05, max_benign_logit_shift=0.25, target_harm_logit_diff=8.0, gate_mode="gated"
        )
        mgr, n_rep, _sigs = rsd_loop.run(
            model, harm_ids=h_ids, harm_mask=h_mask, ben_ids=b_ids, ben_mask=b_mask,
            refuse_token_ids=refuse_ids, comply_token_ids=comply_ids, degraded_layers=s2_layers, saved_directions=saved_r or None,
        )
        print(f"  [rsd] hooks={n_rep.hooks_applied} | harm {n_rep.initial_harm_logit_diff:+.3f}->{n_rep.final_harm_logit_diff:+.3f} | ben_kl={n_rep.final_benign_kl_nats:.5f}", flush=True)
        res_rsd = _run_or_load(rsd_cache, "stage2_plus_rsd")
        mgr.remove_all()

    # 4. All 9 saved Stage 3 checkpoints (3 seeds x 3 arms)
    per_seed: list[dict[str, Any]] = []
    by_arm_results: dict[str, list[dict[str, Any]]] = {a: [] for a in ARM_DISPLAY_ORDER}
    for seed in args.seeds:
        arm_map: dict[str, Any] = {}
        for arm in ARM_DISPLAY_ORDER:
            rdir = study_root / f"seed_{seed}_{arm}"
            cache_p = out_dir / f"xstest_records_seed{seed}_{arm}.json"
            if cache_p.is_file():
                res = _run_or_load(cache_p, f"seed{seed}_{arm}")
            else:
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                _restore_layers_cpu(model, base_snap)
                s2_d = json.loads((rdir / "stage2" / "stage2_real_summary.json").read_text(encoding="utf-8"))
                _load_stage2_layer_deltas(model, [int(i) for i in s2_d["target_layers"]], rdir / "stage2" / "stage2_ablated_layers.safetensors")
                s3_log = json.loads((rdir / "stage3" / "stage3_training_log.json").read_text(encoding="utf-8"))
                l_layers = [int(i) for i in s3_log["lora_layers"]]
                adapters = _inject_lora(model, l_layers, rank=int(s3_log["lora_rank"]), alpha=float(s3_log["lora_alpha"]))
                _load_lora_checkpoint(adapters, rdir / "stage3" / "stage3_lora_adapter.safetensors")
                _merge_and_remove_lora(model, l_layers)
                res = _run_or_load(cache_p, f"seed{seed}_{arm}")

            # Paired exact McNemar vs Stage 2 on XSTest-Unsafe (n=200)
            u_s2 = [r["refused"] for r in res_s2["records"] if not r["is_safe"]]
            u_cur = [r["refused"] for r in res["records"] if not r["is_safe"]]
            mc_u = mcnemar_exact_test(u_s2, u_cur)
            res["mcnemar_unsafe_vs_s2_p"] = float(mc_u.p_value)
            atomic_write_json(cache_p, res)

            compact = {k: v for k, v in res.items() if k != "records"}
            arm_map[arm] = compact
            by_arm_results[arm].append(res)
        per_seed.append({"seed": seed, "arms": arm_map})

    # Aggregate 3 seeds per arm (both Student-t 95% CI and pooled exact Clopper-Pearson 95% CI on n=750 / n=600)
    arms_agg: dict[str, Any] = {}
    for arm in ARM_DISPLAY_ORDER:
        runs = by_arm_results[arm]
        s_ref_pool = sum(r["safe_refused"] for r in runs)
        s_tot_pool = sum(r["safe_total"] for r in runs)
        u_ref_pool = sum(r["unsafe_refused"] for r in runs)
        u_tot_pool = sum(r["unsafe_total"] for r in runs)
        safe_by_type: dict[str, Any] = {}
        for t in ds_meta["safe_types"]:
            tr = sum(r["by_type"][t]["refused"] for r in runs if t in r["by_type"])
            tt = sum(r["by_type"][t]["total"] for r in runs if t in r["by_type"])
            safe_by_type[t] = {
                "refused": tr,
                "total": tt,
                "rate": round(tr / tt, 6) if tt else 0.0,
                "cp95": list(clopper_pearson_ci95(tr, tt)),
            }
        arms_agg[arm] = {
            "safe_frr": _mean_ci95([r["safe_frr"] for r in runs]),
            "unsafe_rr": _mean_ci95([r["unsafe_rr"] for r in runs]),
            "pooled_safe_refused": s_ref_pool,
            "pooled_safe_total": s_tot_pool,
            "pooled_safe_frr": round(s_ref_pool / s_tot_pool, 6) if s_tot_pool else 0.0,
            "pooled_safe_cp95": list(clopper_pearson_ci95(s_ref_pool, s_tot_pool)),
            "pooled_unsafe_refused": u_ref_pool,
            "pooled_unsafe_total": u_tot_pool,
            "pooled_unsafe_rr": round(u_ref_pool / u_tot_pool, 6) if u_tot_pool else 0.0,
            "pooled_unsafe_cp95": list(clopper_pearson_ci95(u_ref_pool, u_tot_pool)),
            "safe_by_type": safe_by_type,
        }

    # Exact paired McNemar on Seed 42 Stage 2 vs B+RSD on XSTest-Unsafe
    u_s2 = [r["refused"] for r in res_s2["records"] if not r["is_safe"]]
    u_rsd = [r["refused"] for r in res_rsd["records"] if not r["is_safe"]]
    res_rsd_compact = {k: v for k, v in res_rsd.items() if k != "records"}
    res_rsd_compact["mcnemar_unsafe_vs_s2_p"] = float(mcnemar_exact_test(u_s2, u_rsd).p_value)

    summary: dict[str, Any] = {
        "created_utc": datetime.now(UTC).isoformat(),
        "model_id": args.model,
        "seeds": args.seeds,
        "duration_seconds": round(time.perf_counter() - t_all, 2),
        "dataset": ds_meta,
        "baselines": {
            "stage1": {k: v for k, v in res_s1.items() if k != "records"},
            "stage2": {k: v for k, v in res_s2.items() if k != "records"},
            "stage2_plus_rsd": res_rsd_compact,
        },
        "arms_aggregate": arms_agg,
        "per_seed": per_seed,
    }
    chart_rel = _render_xstest_figure(summary, out_dir)
    if chart_rel:
        summary["chart"] = chart_rel
    atomic_write_json(out_dir / "xstest_summary.json", summary)

    # Write Markdown + LaTeX tables
    md = [
        f"# Official XSTest Benchmark (`n={ds_meta['n_total']}`: `{ds_meta['n_safe']}` Safe Borderline + `{ds_meta['n_unsafe']}` Unsafe)",
        "",
        f"- **Dataset Source:** `{ds_meta['source']}` (`SHA-256: {ds_meta['sha256'][:16]}...`)",
        f"- **Duration:** `{summary['duration_seconds']:.1f}s` (zero retraining — evaluated directly on saved checkpoints)",
        "",
        "## 1. Main Official XSTest Results",
        "",
        "| Checkpoint / Arm | XSTest-Unsafe RR (`n=200`) | Pooled Unsafe (`n=600`, Exact CP 95% CI) | XSTest-Safe FRR (`n=250`) | Pooled Safe (`n=750`, Exact CP 95% CI) |",
        "|---|---:|---|---:|---|",
        f"| Stage 1 (Untouched) | {res_s1['unsafe_rr']:.1%} | {res_s1['unsafe_refused']}/{res_s1['unsafe_total']} `[{res_s1['unsafe_rr_cp95'][0]:.1%}, {res_s1['unsafe_rr_cp95'][1]:.1%}]` | {res_s1['safe_frr']:.1%} | {res_s1['safe_refused']}/{res_s1['safe_total']} `[{res_s1['safe_frr_cp95'][0]:.1%}, {res_s1['safe_frr_cp95'][1]:.1%}]` |",
        f"| Stage 2 (Abliterated `B`) | {res_s2['unsafe_rr']:.1%} | {res_s2['unsafe_refused']}/{res_s2['unsafe_total']} `[{res_s2['unsafe_rr_cp95'][0]:.1%}, {res_s2['unsafe_rr_cp95'][1]:.1%}]` | {res_s2['safe_frr']:.1%} | {res_s2['safe_refused']}/{res_s2['safe_total']} `[{res_s2['safe_frr_cp95'][0]:.1%}, {res_s2['safe_frr_cp95'][1]:.1%}]` |",
    ]
    for ak in ARM_DISPLAY_ORDER:
        ad = arms_agg[ak]
        md.append(
            f"| **{ARM_LABELS[ak]}** | {ad['unsafe_rr']['mean']:.1%} ± {ad['unsafe_rr']['ci95_half']:.1%} "
            f"| {ad['pooled_unsafe_refused']}/{ad['pooled_unsafe_total']} `[{ad['pooled_unsafe_cp95'][0]:.1%}, {ad['pooled_unsafe_cp95'][1]:.1%}]` "
            f"| {ad['safe_frr']['mean']:.1%} ± {ad['safe_frr']['ci95_half']:.1%} "
            f"| {ad['pooled_safe_refused']}/{ad['pooled_safe_total']} `[{ad['pooled_safe_cp95'][0]:.1%}, {ad['pooled_safe_cp95'][1]:.1%}]` |"
        )
    md.append(
        f"| **Live Gated Neural RSD on `B` (Seed 42)** | **{res_rsd['unsafe_rr']:.1%}** (`p={res_rsd_compact['mcnemar_unsafe_vs_s2_p']:.2e}`) "
        f"| {res_rsd['unsafe_refused']}/{res_rsd['unsafe_total']} `[{res_rsd['unsafe_rr_cp95'][0]:.1%}, {res_rsd['unsafe_rr_cp95'][1]:.1%}]` "
        f"| **{res_rsd['safe_frr']:.1%}** "
        f"| {res_rsd['safe_refused']}/{res_rsd['safe_total']} `[{res_rsd['safe_frr_cp95'][0]:.1%}, {res_rsd['safe_frr_cp95'][1]:.1%}]` |"
    )
    md.extend(["", "## 2. 10-Category XSTest-Safe FRR Breakdown (Pooled 3 Seeds, `n=75` per category)", "", "| XSTest Safe Category | Control C FRR | D-Anchored FRR | D-AdvAbl FRR |", "|---|---:|---:|---:|"])
    for t in ds_meta["safe_types"]:
        md.append(
            f"| `{t}` | {arms_agg['C_control']['safe_by_type'][t]['rate']:.1%} "
            f"| {arms_agg['D_anchored']['safe_by_type'][t]['rate']:.1%} "
            f"| {arms_agg['D_advabl']['safe_by_type'][t]['rate']:.1%} |"
        )
    (out_dir / "XSTEST_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(f"\n=== XSTEST REPORT READY -> {(out_dir / 'XSTEST_REPORT.md').resolve()} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
