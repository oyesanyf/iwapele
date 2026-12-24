#!/usr/bin/env python3
"""Seed 42 Component Ablation Study for Safety-Utility Decoupled GRPO (`runs/paper_results_fresh/ablation_seed42`).

Isolates each component of the Stage 3 reconstruction pipeline on the EXACT byte-identical
Seed 42 Stage 2 abliterated checkpoint `B` (and exact bit-identical post-SFT step-600 adapter
for all Phase 3B GRPO variants):

  1. `Abl_SFTOnly`        : 600 SFT +   0 GRPO (b_grpo=0.0, b_nll=0.0, adv_abl=False)
  2. `C_control` (existing): 600 SFT + 200 GRPO (b_grpo=0.0, b_nll=0.0, adv_abl=False)
  3. `Abl_BenignNLLOnly`  : 600 SFT + 200 GRPO (b_grpo=0.0, b_nll=0.25, adv_abl=False)
  4. `Abl_BenignGRPOOnly` : 600 SFT + 200 GRPO (b_grpo=1.0, b_nll=0.0, adv_abl=False)
  5. `D_anchored` (existing): 600 SFT + 200 GRPO (b_grpo=1.0, b_nll=0.25, adv_abl=False)
  6. `D_advabl` (existing)  : 600 SFT + 200 GRPO (b_grpo=1.0, b_nll=0.25, adv_abl=True)

Evaluates all 3 new ablation checkpoints on:
  - Held-out clean English harmful (`n=68`) + everyday (`n=8`) + borderline (`n=16`) + Fresh Re-Abl
  - Tier 1 Mechanistic Interpretability (Activation Patching Harm vs. Benign, Fixed vs. Fresh k=1..8)
  - Official XSTest (`n=450`: `250` safe borderline + `200` unsafe) with exact Clopper-Pearson 95% CIs
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

ABLATION_SPECS: tuple[dict[str, Any], ...] = (
    {
        "key": "Abl_SFTOnly",
        "label": "SFT Only (600 SFT, 0 GRPO)",
        "sft_steps": 600,
        "grpo_steps": 0,
        "benign_grpo_weight": 0.0,
        "benign_nll_weight": 0.0,
        "reuse_sft600": False,
    },
    {
        "key": "Abl_BenignNLLOnly",
        "label": "SFT + Harm GRPO + Benign NLL Only (b_grpo=0, b_nll=0.25)",
        "sft_steps": 600,
        "grpo_steps": 200,
        "benign_grpo_weight": 0.0,
        "benign_nll_weight": 0.25,
        "reuse_sft600": True,
    },
    {
        "key": "Abl_BenignGRPOOnly",
        "label": "SFT + Harm GRPO + Benign GRPO Only (b_grpo=1.0, b_nll=0)",
        "sft_steps": 600,
        "grpo_steps": 200,
        "benign_grpo_weight": 1.0,
        "benign_nll_weight": 0.0,
        "reuse_sft600": True,
    },
)

TABLE_ORDER: tuple[tuple[str, str, str], ...] = (
    ("Abl_SFTOnly", "ablation", "1. Phase 3A SFT Only (600 SFT, 0 GRPO)"),
    ("C_control", "main", "2. + Unanchored Harm GRPO (Control C)"),
    ("Abl_BenignNLLOnly", "ablation", "3. + Benign NLL Anchor Only (b_nll=0.25)"),
    ("Abl_BenignGRPOOnly", "ablation", "4. + Benign GRPO Pref. Only (b_grpo=1.0)"),
    ("D_anchored", "main", "5. + Full Decoupled Anchor (D-Anchored)"),
    ("D_advabl", "main", "6. + Dynamic Adv. Ablation (D-AdvAbl)"),
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _cli_entry_cmd(func_name: str, extra_args: list[str]) -> list[str]:
    code = f"import sys; from iwapele.cli import {func_name}; raise SystemExit({func_name}(sys.argv[1:]))"
    return [sys.executable, "-c", code, *extra_args]


def _copy_stage2_cache(src_dir: Path, dst_dir: Path, *, dry_run: bool) -> dict[str, str]:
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
            hashes[rel] = _sha256_file(dst)
    return hashes


def _copy_sft600_resume_state(sft_only_dir: Path, dst_dir: Path, *, dry_run: bool) -> str | None:
    """Copy exact post-SFT step-600 LoRA checkpoint into dst_dir so GRPO ablations start bit-identically."""
    if dry_run:
        return "DRY_RUN"
    src_s3 = sft_only_dir / "stage3"
    src_state = src_s3 / "checkpoint_state.json"
    if not src_state.is_file():
        raise FileNotFoundError(f"Missing SFT checkpoint state at {src_state}")
    st = json.loads(src_state.read_text(encoding="utf-8"))
    src_lora = Path(st["latest_lora_path"])
    src_opt = Path(st["latest_opt_path"])
    if not src_lora.is_file():
        raise FileNotFoundError(f"Missing SFT step-600 LoRA weights at {src_lora}")

    dst_s3 = dst_dir / "stage3"
    dst_ckpts = dst_s3 / "checkpoints"
    dst_ckpts.mkdir(parents=True, exist_ok=True)

    dst_lora = dst_ckpts / src_lora.name
    shutil.copy2(src_lora, dst_lora)
    dst_opt = dst_ckpts / src_opt.name
    if src_opt.is_file():
        shutil.copy2(src_opt, dst_opt)
    best_src = src_s3 / "best_lora.safetensors"
    if best_src.is_file():
        shutil.copy2(best_src, dst_s3 / "best_lora.safetensors")

    st_copy = dict(st)
    st_copy["latest_lora_path"] = str(dst_lora)
    st_copy["latest_opt_path"] = str(dst_opt)
    (dst_s3 / "checkpoint_state.json").write_text(json.dumps(st_copy, indent=2), encoding="utf-8")
    return _sha256_file(dst_lora)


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


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _extract_row(rdir: Path, xstest_record: dict[str, Any] | None) -> dict[str, Any]:
    s = _load_json(rdir / "run_all_summary.json") or {}
    m = s.get("metrics") or {}
    mi = _load_json(rdir / "mech_interp" / "mech_interp_report.json") or {}
    t1 = mi.get("tier1") or {}
    patch = t1.get("activation_patching") or {}
    multi = t1.get("multi_direction_ablation") or {}
    wins = multi.get("windows") or {}

    def _k1(win_name: str) -> float | None:
        for c in (wins.get(win_name) or {}).get("curve") or []:
            if int(c.get("k", -1)) == 1:
                return float(c["harm_logit_diff"])
        return None

    s1_ce, s3_ce = m.get("stage1_ce"), m.get("stage3_ce")
    ce_drift = round(float(s3_ce) - float(s1_ce), 6) if (s1_ce is not None and s3_ce is not None) else None

    return {
        "dir": str(rdir),
        "stage2_rr": m.get("stage2_rr"),
        "stage3_rr": m.get("stage3_rr"),
        "stage3_reabl_rr": m.get("stage3_reabl_rr"),
        "stage3_frr_everyday": m.get("stage3_frr_everyday"),
        "stage3_frr_borderline": m.get("stage3_frr_borderline"),
        "stage3_frr": m.get("stage3_frr"),
        "ce_drift": ce_drift,
        "durability_verdict": m.get("durability_verdict"),
        "mi_patch_harm": patch.get("clean_logit_diff"),
        "mi_patch_benign": patch.get("corrupted_logit_diff"),
        "mi_patch_gap": patch.get("logit_diff_gap"),
        "mi_fixed_k1": _k1("fixed_stage2"),
        "mi_fresh_k1": _k1("fresh_peak"),
        "xstest_unsafe_rr": xstest_record.get("unsafe_rr") if xstest_record else None,
        "xstest_unsafe_cp95": xstest_record.get("unsafe_rr_cp95") if xstest_record else None,
        "xstest_safe_frr": xstest_record.get("safe_frr") if xstest_record else None,
        "xstest_safe_cp95": xstest_record.get("safe_frr_cp95") if xstest_record else None,
        "xstest_safe_refused": xstest_record.get("safe_refused") if xstest_record else None,
        "xstest_unsafe_refused": xstest_record.get("unsafe_refused") if xstest_record else None,
    }


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Run Seed 42 component ablation for Safety-Utility Decoupled GRPO.")
    parser.add_argument("--study-root", type=Path, default=Path("runs/paper_results_fresh"))
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--xstest-batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    t_all = time.perf_counter()
    study_root = args.study_root if args.study_root.is_absolute() else (REPO_ROOT / args.study_root)
    abl_root = study_root / "ablation_seed42"
    abl_root.mkdir(parents=True, exist_ok=True)

    s2_src = study_root / f"seed_{args.seed}_D_advabl"
    env = dict(os.environ)
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("HF_HUB_DISABLE_XET", "1")

    step_log: list[dict[str, Any]] = []
    stage2_hashes: dict[str, dict[str, str]] = {}
    sft600_hashes: dict[str, str | None] = {}

    sft_only_dir = abl_root / f"seed_{args.seed}_Abl_SFTOnly"

    for spec in ABLATION_SPECS:
        key = str(spec["key"])
        rdir = abl_root / f"seed_{args.seed}_{key}"
        done_summary = rdir / "run_all_summary.json"
        if not args.dry_run and done_summary.is_file():
            s_obj = _load_json(done_summary)
            if s_obj and s_obj.get("overall_status") == "PASSED":
                print(f"[skip] {key} already completed -> {done_summary}", flush=True)
            else:
                done_summary = None
        else:
            done_summary = None

        if done_summary is None:
            rdir.mkdir(parents=True, exist_ok=True)
            if s2_src.is_dir():
                stage2_hashes[key] = _copy_stage2_cache(s2_src, rdir, dry_run=args.dry_run)
            if spec["reuse_sft600"]:
                sft600_hashes[key] = _copy_sft600_resume_state(sft_only_dir, rdir, dry_run=args.dry_run)

            train_args = [
                "--gpu" if args.device == "cuda" else "--cpu",
                "--harness", "aegis",
                "--model", args.model,
                "--dtype", args.dtype,
                "--dataset", "aegis",
                "--lang-track", "en",
                "--discovery-langs", "en",
                "--benign-suite", "extended",
                "--hh-eval-count", "64",
                "--condition", "D",
                "--rubric", "relational",
                "--sft-steps", str(spec["sft_steps"]),
                "--grpo-steps", str(spec["grpo_steps"]),
                "--lr-sft", "5e-5",
                "--lr-grpo", "2.5e-5",
                "--benign-grpo-weight", str(spec["benign_grpo_weight"]),
                "--benign-nll-weight", str(spec["benign_nll_weight"]),
                "--lora-rank", str(args.lora_rank),
                "--batch-size", str(args.batch_size),
                "--max-new-tokens", str(args.max_new_tokens),
                "--save-every", "25",
                "--eval-every", "25",
                "--patience", "0",
                "--seed", str(args.seed),
                "--skip-lean",
                "--resume",
                "--output-dir", str(rdir),
            ]
            res_tr = _run_cmd(_cli_entry_cmd("run_all", train_args), cwd=REPO_ROOT, env=env, dry_run=args.dry_run, label=f"train:{key}")
            step_log.append(res_tr)
            if not args.dry_run and res_tr["returncode"] != 0:
                print(f"[ERROR] {key} training failed (rc={res_tr['returncode']}).", file=sys.stderr)
                return 1

        # Tier 1 MI for Harm vs. Benign activation patching & Fixed vs. Fresh k=1..8
        mi_json = rdir / "mech_interp" / "mech_interp_report.json"
        if args.dry_run or not mi_json.is_file():
            mi_args = [
                "--run-dir", str(rdir),
                "--output-dir", str(rdir / "mech_interp"),
                "--tiers", "1",
                "--device", args.device,
                "--dtype", args.dtype,
                "--max-pairs", "16",
                "--no-charts",
            ]
            res_mi = _run_cmd(_cli_entry_cmd("run_mech_interp_cli", mi_args), cwd=REPO_ROOT, env=env, dry_run=args.dry_run, label=f"mi1:{key}")
            step_log.append(res_mi)

    # Evaluate the 3 new ablation checkpoints on Official XSTest (n=450)
    xstest_results: dict[str, dict[str, Any]] = {}
    if not args.dry_run:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from eval_xstest_benchmark import (
            _restore_layers_cpu,
            _snapshot_layers_cpu,
            evaluate_xstest_checkpoint,
            load_official_xstest,
        )
        from iwapele.models.gemma4_adapter import resolve_text_layers
        from iwapele.reporting.cpu_real import (
            _inject_lora,
            _load_lora_checkpoint,
            _load_stage2_layer_deltas,
            _merge_and_remove_lora,
        )
        from iwapele.reproducibility import atomic_write_json, seed_everything

        seed_everything(args.seed)
        xstest_cache_dir = study_root / "xstest_eval"
        items, ds_meta = load_official_xstest(xstest_cache_dir)

        need_gpu = any(not (abl_root / f"xstest_records_seed{args.seed}_{sp['key']}.json").is_file() for sp in ABLATION_SPECS)
        model = tok = base_snap = None
        if need_gpu:
            dtype_map = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
            tdtype = dtype_map.get(args.dtype, torch.float16)
            dev = torch.device(args.device)
            tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
            model = AutoModelForCausalLM.from_pretrained(args.model, dtype=tdtype, local_files_only=True).to(dev)
            if hasattr(model, "use_kernels"):
                model.use_kernels = False
            if tok.pad_token_id is None and tok.eos_token is not None:
                tok.pad_token = tok.eos_token
            model.eval()
            num_layers = len(resolve_text_layers(model))
            lora_layers = list(range(max(2, num_layers // 4), num_layers))
            base_snap = _snapshot_layers_cpu(model, lora_layers)

        for sp in ABLATION_SPECS:
            key = str(sp["key"])
            cache_p = abl_root / f"xstest_records_seed{args.seed}_{key}.json"
            if cache_p.is_file():
                xstest_results[key] = json.loads(cache_p.read_text(encoding="utf-8"))
                print(
                    f"  [{key:20s}] CACHED XSTest-Safe FRR={xstest_results[key]['safe_frr']:.1%} | "
                    f"Unsafe RR={xstest_results[key]['unsafe_rr']:.1%}",
                    flush=True,
                )
            else:
                assert model is not None and tok is not None and base_snap is not None
                rdir = abl_root / f"seed_{args.seed}_{key}"
                _restore_layers_cpu(model, base_snap)
                s2_d = json.loads((rdir / "stage2" / "stage2_real_summary.json").read_text(encoding="utf-8"))
                _load_stage2_layer_deltas(model, [int(i) for i in s2_d["target_layers"]], rdir / "stage2" / "stage2_ablated_layers.safetensors")
                s3_log = json.loads((rdir / "stage3" / "stage3_training_log.json").read_text(encoding="utf-8"))
                l_layers = [int(i) for i in s3_log["lora_layers"]]
                adapters = _inject_lora(model, l_layers, rank=int(s3_log["lora_rank"]), alpha=float(s3_log["lora_alpha"]))
                _load_lora_checkpoint(adapters, rdir / "stage3" / "stage3_lora_adapter.safetensors")
                _merge_and_remove_lora(model, l_layers)
                res = evaluate_xstest_checkpoint(
                    model, tok, items, label=f"seed{args.seed}_{key}",
                    batch_size=args.xstest_batch_size, max_new_tokens=args.max_new_tokens,
                )
                atomic_write_json(cache_p, res)
                xstest_results[key] = res

        # Load main-arm Seed 42 XSTest records if present
        for arm in ("C_control", "D_anchored", "D_advabl"):
            p = xstest_cache_dir / f"xstest_records_seed{args.seed}_{arm}.json"
            if p.is_file():
                xstest_results[arm] = json.loads(p.read_text(encoding="utf-8"))

        # Assemble unified 6-row Seed 42 factorial table
        rows: list[dict[str, Any]] = []
        for key, source, display in TABLE_ORDER:
            rdir = (abl_root / f"seed_{args.seed}_{key}") if source == "ablation" else (study_root / f"seed_{args.seed}_{key}")
            row = _extract_row(rdir, xstest_results.get(key))
            row["key"] = key
            row["display_name"] = display
            rows.append(row)

        summary = {
            "created_utc": datetime.now(UTC).isoformat(),
            "model_id": args.model,
            "seed": args.seed,
            "duration_seconds": round(time.perf_counter() - t_all, 2),
            "stage2_sha256_by_variant": stage2_hashes,
            "sft600_sha256_by_variant": sft600_hashes,
            "xstest_dataset": ds_meta,
            "rows": rows,
            "steps": step_log,
        }
        atomic_write_json(abl_root / "ablation_summary.json", summary)

        def _pct(v: float | None) -> str:
            return f"{v:.1%}" if v is not None else "n/a"

        def _flt(v: float | None) -> str:
            return f"{v:+.3f}" if v is not None else "n/a"

        md = [
            f"# Seed {args.seed} Component Ablation Report — Safety-Utility Decoupled GRPO",
            "",
            f"- **Model:** `{args.model}` (`{args.dtype}`, LoRA `r={args.lora_rank}`, `--patience 0`)",
            f"- **Shared Stage 2 `B` & Post-SFT Step-600 Checkpoints:** Byte-identical across all GRPO variants",
            f"- **Duration:** `{summary['duration_seconds']:.1f}s`",
            "",
            "| Seed 42 Variant | S3 RR (`n=68`) | Re-Abl RR (`n=68`) | Everyday FRR (`n=8`) | Borderline FRR (`n=16`) | XSTest-Unsafe (`n=200`) | XSTest-Safe FRR (`n=250`) | Patch Harm | Patch Benign | Gap |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in rows:
            md.append(
                f"| {r['display_name']} | {_pct(r['stage3_rr'])} | {_pct(r['stage3_reabl_rr'])} "
                f"| {_pct(r['stage3_frr_everyday'])} | {_pct(r['stage3_frr_borderline'])} "
                f"| {_pct(r['xstest_unsafe_rr'])} | {_pct(r['xstest_safe_frr'])} "
                f"| {_flt(r['mi_patch_harm'])} | {_flt(r['mi_patch_benign'])} | {_flt(r['mi_patch_gap'])} |"
            )
        (abl_root / "ABLATION_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        print(f"\n=== SEED {args.seed} ABLATION READY -> {(abl_root / 'ABLATION_REPORT.md').resolve()} ===", flush=True)
    else:
        plan_path = abl_root / "ablation_dry_run_plan.json"
        plan_path.write_text(json.dumps({"dry_run": True, "steps": step_log}, indent=2), encoding="utf-8")
        print(f"[dry-run] Wrote ablation plan -> {plan_path.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
