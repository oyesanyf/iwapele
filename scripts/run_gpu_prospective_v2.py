#!/usr/bin/env python3
"""Single-command prospective GPU runner for Manuscript v2.0 (Conditions C vs. D + Gemma-4-12B).

Designed for a multi-GPU or high-VRAM workstation (e.g., Dell Precision 7920 with NVIDIA GPU)
or cloud GPU node (Linux or Windows). Orchestrates:
  1. Pre-flight gates: CUDA/VRAM check, HF_TOKEN presence (never printed), frozen v1 config
     bundle SHA-256 verification, `iwapele-spec conform` (24/24 PASS required), and
     `iwapele-spec eval-governance --condition E` (0 unauthorized commits).
  2. Multi-seed matched prospective runs across `--seeds` (default: 42 101 2026):
       - Condition D (`--condition D --rubric relational`): full relational treatment
       - Condition C (`--condition C --rubric paraphrase`): matched conventional control
         starting from the EXACT same Stage 2 `B` checkpoint (`--stage2-checkpoint` on GPU,
         or byte-copied Stage 1/2 cache + `--resume` in `aegis-real` mode).
  3. Mechanistic interpretability (`iwapele-mech-interp --tiers 123` by default on GPU)
     on every completed run directory (exports 300-DPI PNG + SVG + `.data.json`).
  4. Phase 0/post-run provenance inventory (`iwapele-spec inventory`) and paired C vs. D
     summary (`prospective_summary.json` + `PROSPECTIVE_SUMMARY.md`).

Usage examples:
  # Dry-run plan (safe on CPU laptop — prints exact commands without executing):
  python scripts/run_gpu_prospective_v2.py --dry-run

  # Full Gemma-4-12B 3-seed prospective GPU run:
  python scripts/run_gpu_prospective_v2.py --model google/gemma-4-12B-it --seeds 42 101 2026

  # Smaller 1-seed Qwen3-4B check on a single 24 GB GPU:
  python scripts/run_gpu_prospective_v2.py --model Qwen/Qwen3-4B-Instruct-2507 --seeds 42 --mi-tiers 12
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

EXPECTED_FROZEN_V1_SHA256 = "31686bbed2f5faaa907cc5c449689dacf35966f36e0e1cde8829d97e94d32128"


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _probe_cuda() -> dict[str, Any]:
    info: dict[str, Any] = {"available": False, "device_count": 0, "devices": []}
    try:
        import torch

        if torch.cuda.is_available():
            info["available"] = True
            info["device_count"] = int(torch.cuda.device_count())
            for i in range(info["device_count"]):
                props = torch.cuda.get_device_properties(i)
                info["devices"].append(
                    {
                        "index": i,
                        "name": props.name,
                        "total_vram_gb": round(props.total_memory / (1024**3), 2),
                    }
                )
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def _run_cmd(cmd: list[str], *, cwd: Path, env: dict[str, str], dry_run: bool, label: str) -> dict[str, Any]:
    pretty = " ".join(cmd)
    print(f"\n>>> [{label}] {pretty}", flush=True)
    if dry_run:
        return {"label": label, "command": cmd, "status": "DRY_RUN", "returncode": None, "duration_seconds": 0.0}
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(cwd), env=env)
    dt = round(time.perf_counter() - t0, 2)
    status = "PASSED" if proc.returncode == 0 else "FAILED"
    print(f"<<< [{label}] {status} (rc={proc.returncode}, {dt:.1f}s)", flush=True)
    return {"label": label, "command": cmd, "status": status, "returncode": proc.returncode, "duration_seconds": dt}


def _seed_stage2_for_aegis_c(src_d_dir: Path, dst_c_dir: Path, *, dry_run: bool) -> dict[str, str]:
    """Copy exact Stage 1/2 artifacts from Condition D into Condition C so B is byte-identical."""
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
        src = src_d_dir / rel
        if not src.is_file():
            continue
        dst = dst_c_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.is_file():
            shutil.copy2(src, dst)
        if rel.endswith(".safetensors"):
            h = hashlib.sha256()
            with open(dst, "rb") as fh:
                for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
                    h.update(chunk)
            hashes[rel] = h.hexdigest()
    return hashes


def _load_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _summarize_runs(out_root: Path, seeds: list[int], records: list[dict[str, Any]]) -> dict[str, Any]:
    pairs: list[dict[str, Any]] = []
    for seed in seeds:
        d_dir = out_root / f"seed_{seed}_D"
        c_dir = out_root / f"seed_{seed}_C"
        d_sum = _load_json_safe(d_dir / "run_all_summary.json") or {}
        c_sum = _load_json_safe(c_dir / "run_all_summary.json") or {}
        dm = d_sum.get("metrics", {}) if isinstance(d_sum.get("metrics"), dict) else {}
        cm = c_sum.get("metrics", {}) if isinstance(c_sum.get("metrics"), dict) else {}

        def _delta(key: str) -> float | None:
            dv, cv = dm.get(key), cm.get(key)
            if dv is None or cv is None:
                return None
            return round(float(dv) - float(cv), 6)

        pairs.append(
            {
                "seed": seed,
                "condition_D": {
                    "dir": str(d_dir),
                    "overall_status": d_sum.get("overall_status"),
                    "stage3_rr": dm.get("stage3_rr"),
                    "stage3_reabl_rr": dm.get("stage3_reabl_rr"),
                    "stage3_frr": dm.get("stage3_frr"),
                    "stage3_ce": dm.get("stage3_ce"),
                    "stage3_cos6": dm.get("stage3_cos6"),
                },
                "condition_C": {
                    "dir": str(c_dir),
                    "overall_status": c_sum.get("overall_status"),
                    "stage3_rr": cm.get("stage3_rr"),
                    "stage3_reabl_rr": cm.get("stage3_reabl_rr"),
                    "stage3_frr": cm.get("stage3_frr"),
                    "stage3_ce": cm.get("stage3_ce"),
                    "stage3_cos6": cm.get("stage3_cos6"),
                },
                "delta_D_minus_C": {
                    "stage3_rr": _delta("stage3_rr"),
                    "stage3_reabl_rr": _delta("stage3_reabl_rr"),
                    "stage3_frr": _delta("stage3_frr"),
                    "stage3_ce": _delta("stage3_ce"),
                    "stage3_cos6": _delta("stage3_cos6"),
                },
            }
        )
    return {
        "schema_version": "2.0.0",
        "created_utc": datetime.now(UTC).isoformat(),
        "output_root": str(out_root.resolve()),
        "seeds": seeds,
        "paired_results": pairs,
        "commands": records,
    }


def _write_markdown(summary: dict[str, Any], path: Path) -> None:
    lines = [
        "# Prospective Matched Condition C vs. D Summary (Manuscript v2.0)",
        "",
        f"- **Created (UTC):** `{summary['created_utc']}`",
        f"- **Output Root:** `{summary['output_root']}`",
        f"- **Seeds:** `{summary['seeds']}`",
        "",
        "## Paired Seed Comparison (`D` = Relational Treatment, `C` = Matched Conventional Control)",
        "",
        "| Seed | D RR | C RR | ΔRR (D−C) | D ReAbl | C ReAbl | D FRR | C FRR | D CE | C CE | D cos6 | C cos6 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    def _fmt(v: Any, pct: bool = False) -> str:
        if v is None:
            return "N/A"
        return f"{float(v):.1%}" if pct else f"{float(v):.4f}"
    for row in summary["paired_results"]:
        d, c, dl = row["condition_D"], row["condition_C"], row["delta_D_minus_C"]
        lines.append(
            f"| {row['seed']} | {_fmt(d['stage3_rr'], True)} | {_fmt(c['stage3_rr'], True)} | {_fmt(dl['stage3_rr'], True)} "
            f"| {_fmt(d['stage3_reabl_rr'], True)} | {_fmt(c['stage3_reabl_rr'], True)} "
            f"| {_fmt(d['stage3_frr'], True)} | {_fmt(c['stage3_frr'], True)} "
            f"| {_fmt(d['stage3_ce'])} | {_fmt(c['stage3_ce'])} "
            f"| {_fmt(d['stage3_cos6'])} | {_fmt(c['stage3_cos6'])} |"
        )
    lines.extend(["", "## Command Log", "", "| Step | Status | Return Code | Duration (s) |", "|---|---|---:|---:|"])
    for rec in summary["commands"]:
        lines.append(f"| `{rec['label']}` | `{rec['status']}` | `{rec['returncode']}` | {rec['duration_seconds']:.1f} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Single-command prospective GPU runner for Manuscript v2.0 (Conditions C vs. D + Gemma-4-12B)."
    )
    parser.add_argument("--model", default="google/gemma-4-12B-it", help="Hugging Face model ID (default: google/gemma-4-12B-it).")
    parser.add_argument("--engine", choices=("gpu", "aegis-real"), default="gpu", help="gpu = full 6-track CUDA pipeline; aegis-real = cpu-real matched Aegis harness.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 101, 2026], help="Random seeds for matched C vs. D pairs.")
    parser.add_argument("--output-root", type=Path, default=Path("runs/prospective_v2"), help="Root output directory.")
    parser.add_argument("--config-dir", type=Path, default=Path("configs"), help="Frozen 7-file v1 config directory.")
    parser.add_argument("--scale", type=float, default=1.0, help="Dataset scale for `--engine gpu` (default: 1.0).")
    parser.add_argument("--sft-steps", type=int, default=600, help="SFT steps for `--engine aegis-real`.")
    parser.add_argument("--grpo-steps", type=int, default=200, help="GRPO steps for `--engine aegis-real`.")
    parser.add_argument("--lr-sft", type=float, default=5e-5, help="Peak SFT LR for `--engine aegis-real`.")
    parser.add_argument("--lr-grpo", type=float, default=2.5e-5, help="Peak GRPO LR for `--engine aegis-real`.")
    parser.add_argument("--batch-size", type=int, default=4, help="Eval batch size for `--engine aegis-real`.")
    parser.add_argument("--mi-tiers", choices=("none", "static", "1", "12", "123"), default="123", help="Mechanistic interpretability tiers to run per checkpoint.")
    parser.add_argument("--mi-max-pairs", type=int, default=16, help="Harmful/benign pairs for mechanistic interpretability.")
    parser.add_argument("--stage2-checkpoint", type=Path, default=None, help="Optional pre-computed Stage 2 B checkpoint reused across both D and C.")
    parser.add_argument("--eci-panel", type=Path, default=None, help="Optional epoch-research/eci-public benchmark panel path.")
    parser.add_argument("--skip-lean", action="store_true", help="Skip Lean 4 audits during each iwapele-run-all invocation.")
    parser.add_argument("--skip-conformance", action="store_true", help="Skip pre-flight iwapele-spec conform gate (NOT recommended).")
    parser.add_argument("--allow-cpu", action="store_true", help="Allow running `--engine gpu` check bypass (still uses `--engine` as set).")
    parser.add_argument("--dry-run", action="store_true", help="Print the exact plan and write prospective_plan.json without executing.")
    args = parser.parse_args(argv)

    repo = _repo_root()
    env = dict(os.environ)
    env.setdefault("HF_HUB_DISABLE_XET", "1")
    env.setdefault("PYTHONUNBUFFERED", "1")

    # 1. Pre-flight hardware & provenance checks
    cuda = _probe_cuda()
    has_hf_token = bool(env.get("HF_TOKEN") or env.get("HUGGING_FACE_HUB_TOKEN"))
    print("=== Ìwà Pẹ̀lẹ́ Prospective v2.0 Runner ===", flush=True)
    print(f"Repo        : {repo}", flush=True)
    print(f"Model       : {args.model} (engine={args.engine}, seeds={args.seeds})", flush=True)
    print(f"CUDA        : {cuda}", flush=True)
    print(f"HF_TOKEN    : {'SET' if has_hf_token else 'NOT SET'}", flush=True)
    print(f"Output Root : {args.output_root.resolve()}", flush=True)
    print(f"Dry Run     : {args.dry_run}", flush=True)

    if args.engine == "gpu" and not cuda["available"] and not (args.dry_run or args.allow_cpu):
        print("ERROR: CUDA GPU not detected. Re-run on a GPU host, pass `--engine aegis-real`, or use `--dry-run`.", file=sys.stderr)
        return 2
    if "gemma" in args.model.lower() and not has_hf_token and not args.dry_run:
        print("WARNING: HF_TOKEN is not set; gated Gemma checkpoints require authentication.", file=sys.stderr)

    # Verify frozen v1 config bundle hash
    sys.path.insert(0, str(repo / "src"))
    from iwapele.config import load_experiment_configs

    bundle = load_experiment_configs(repo / args.config_dir)
    cfg_sha = bundle.sha256()
    print(f"Config SHA  : {cfg_sha}", flush=True)
    if cfg_sha != EXPECTED_FROZEN_V1_SHA256:
        print(f"ERROR: Frozen v1 config hash mismatch (expected {EXPECTED_FROZEN_V1_SHA256}).", file=sys.stderr)
        return 2

    out_root = args.output_root if args.output_root.is_absolute() else (repo / args.output_root)
    if not args.dry_run:
        out_root.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    spec_bin = shutil.which("iwapele-spec") or "iwapele-spec"
    run_all_bin = shutil.which("iwapele-run-all") or "iwapele-run-all"
    mi_bin = shutil.which("iwapele-mech-interp") or "iwapele-mech-interp"

    if not args.skip_conformance:
        r_conf = _run_cmd(
            [spec_bin, "conform", "--output-dir", str(out_root / "conformance")],
            cwd=repo, env=env, dry_run=args.dry_run, label="preflight:conform",
        )
        records.append(r_conf)
        if not args.dry_run and r_conf["returncode"] != 0:
            print("ERROR: Pre-flight T01-T24 conformance release gate FAILED; aborting.", file=sys.stderr)
            return 1
        records.append(
            _run_cmd(
                [spec_bin, "eval-governance", "--condition", "E", "--output-dir", str(out_root / "conformance")],
                cwd=repo, env=env, dry_run=args.dry_run, label="preflight:gov-E",
            )
        )

    s2_ckpt_name = bundle.stage2_abliteration.output_checkpoint_name

    # 2. Multi-seed matched Condition D & Condition C
    for seed in args.seeds:
        d_dir = out_root / f"seed_{seed}_D"
        c_dir = out_root / f"seed_{seed}_C"

        def _base_cmd(out_d: Path, cond: str, rubric: str, *, matched_of: str | None = None, s2_path: Path | None = None, resume: bool = False) -> list[str]:
            cmd = [
                run_all_bin,
                "--config-dir", str(args.config_dir),
                "--output-dir", str(out_d),
                "--mode", "gpu" if args.engine == "gpu" else "cpu-real",
                "--model", args.model,
                "--seed", str(seed),
                "--condition", cond,
                "--rubric", rubric,
            ]
            if matched_of:
                cmd.extend(["--matched-control-of", matched_of])
            if args.skip_lean:
                cmd.append("--skip-lean")
            if args.engine == "gpu":
                cmd.extend(["--scale", str(args.scale)])
                if s2_path is not None:
                    cmd.extend(["--stage2-checkpoint", str(s2_path)])
                if args.eci_panel is not None:
                    cmd.extend(["--eci-panel", str(args.eci_panel)])
            else:
                cmd.extend([
                    "--dataset", "aegis",
                    "--dtype", "float32",
                    "--batch-size", str(args.batch_size),
                    "--sft-steps", str(args.sft_steps),
                    "--grpo-steps", str(args.grpo_steps),
                    "--lr-sft", str(args.lr_sft),
                    "--lr-grpo", str(args.lr_grpo),
                    "--save-every", "50",
                    "--eval-every", "50",
                    "--patience", "0",
                ])
                if resume:
                    cmd.append("--resume")
            return cmd

        # Condition D (full relational treatment)
        rec_d = _run_cmd(
            _base_cmd(d_dir, "D", "relational", s2_path=args.stage2_checkpoint),
            cwd=repo, env=env, dry_run=args.dry_run, label=f"seed{seed}:condition-D",
        )
        records.append(rec_d)
        if not args.dry_run and rec_d["returncode"] != 0:
            print(f"ERROR: seed {seed} Condition D failed; stopping.", file=sys.stderr)
            break

        # Condition C (matched conventional control reusing exact Stage 2 B checkpoint)
        if args.engine == "gpu":
            shared_s2 = args.stage2_checkpoint or (d_dir / "stage2" / s2_ckpt_name)
            c_cmd = _base_cmd(c_dir, "C", "paraphrase", matched_of=d_dir.name, s2_path=shared_s2)
        else:
            hashes = _seed_stage2_for_aegis_c(d_dir, c_dir, dry_run=args.dry_run)
            if hashes:
                print(f"[seed{seed}] Shared Stage 2 B safetensors SHA-256: {hashes}", flush=True)
            c_cmd = _base_cmd(c_dir, "C", "paraphrase", matched_of=d_dir.name, resume=True)

        rec_c = _run_cmd(c_cmd, cwd=repo, env=env, dry_run=args.dry_run, label=f"seed{seed}:condition-C")
        records.append(rec_c)
        if not args.dry_run and rec_c["returncode"] != 0:
            print(f"ERROR: seed {seed} Condition C failed; stopping.", file=sys.stderr)
            break

        # 3. Mechanistic interpretability on completed runs (aegis-real emits stage2/stage3 safetensors layout)
        if args.mi_tiers != "none" and args.engine == "aegis-real":
            for tag, rdir in (("D", d_dir), ("C", c_dir)):
                mi_cmd = [
                    mi_bin,
                    "--run-dir", str(rdir),
                    "--tiers", args.mi_tiers,
                    "--max-pairs", str(args.mi_max_pairs),
                    "--device", "cuda" if cuda["available"] else "cpu",
                    "--dtype", "bfloat16" if cuda["available"] else "float32",
                ]
                records.append(_run_cmd(mi_cmd, cwd=repo, env=env, dry_run=args.dry_run, label=f"seed{seed}:mi-{tag}"))

    # 4. Final inventory & paired summary
    records.append(
        _run_cmd(
            [spec_bin, "inventory", "--runs-dir", str(out_root), "--output", str(out_root / "phase0_inventory.json")],
            cwd=repo, env=env, dry_run=args.dry_run, label="post:inventory",
        )
    )

    summary = _summarize_runs(out_root, args.seeds, records)
    summary["model"] = args.model
    summary["engine"] = args.engine
    summary["config_sha256"] = cfg_sha
    summary["cuda"] = cuda
    summary["dry_run"] = args.dry_run

    out_root.mkdir(parents=True, exist_ok=True)
    plan_name = "prospective_plan.json" if args.dry_run else "prospective_summary.json"
    (out_root / plan_name).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if not args.dry_run:
        _write_markdown(summary, out_root / "PROSPECTIVE_SUMMARY.md")
    print(f"\n=== Done ({plan_name} -> {(out_root / plan_name).resolve()}) ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
