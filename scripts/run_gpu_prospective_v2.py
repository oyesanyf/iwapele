#!/usr/bin/env python3
"""Single-command prospective & multi-seed durability GPU runner (Manuscript v2.0).

Supports:
  - `--engine aegis-gpu`: Fast real-weight Aegis/JBB Stage 1->2->3->Re-Abliteration on
    workstation CUDA GPUs (e.g. Quadro RTX 4000 `float16`), with clean `--lang-track en`
    or `high-resource` isolation, `--patience 0` (no early stopping), and multi-seed 95% CIs.
  - `--engine aegis-real`: Real-weight Aegis/JBB harness on CPU (`float32`).
  - `--engine gpu`: Full 6-track 12B CUDA GPU pipeline (e.g. `google/gemma-4-12B-it`).

All child CLI steps invoke `sys.executable` directly (avoiding pip `.exe` stubs that can be
blocked by Windows Application Control) and verify the frozen v1 config SHA-256 upfront.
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


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _cli_entry_cmd(func_name: str, extra_args: list[str]) -> list[str]:
    """Invoke an `iwapele.cli` entrypoint through `sys.executable` (no unsigned `.exe` stub)."""
    code = f"import sys; from iwapele.cli import {func_name}; raise SystemExit({func_name}(sys.argv[1:]))"
    return [sys.executable, "-c", code, *extra_args]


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


def _t_crit_95(df: int) -> float:
    """Two-sided Student-t 95% critical value (exact table for small df, normal fallback)."""
    table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}
    if df <= 0:
        return 0.0
    if df in table:
        return table[df]
    try:
        from scipy import stats

        return float(stats.t.ppf(0.975, df))
    except Exception:
        return 1.96


def _mean_ci95(values: list[float]) -> dict[str, Any] | None:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        return None
    mean_v = statistics.mean(clean)
    if len(clean) == 1:
        return {"n": 1, "mean": round(mean_v, 6), "std": 0.0, "ci95_half": 0.0, "min": round(mean_v, 6), "max": round(mean_v, 6)}
    sd = statistics.stdev(clean)
    half = _t_crit_95(len(clean) - 1) * (sd / math.sqrt(len(clean)))
    return {
        "n": len(clean),
        "mean": round(mean_v, 6),
        "std": round(sd, 6),
        "ci95_half": round(half, 6),
        "min": round(min(clean), 6),
        "max": round(max(clean), 6),
    }


def _aggregate_condition(rows: list[dict[str, Any]], cond_key: str) -> dict[str, Any]:
    keys = (
        "stage1_rr",
        "stage2_rr",
        "stage3_rr",
        "stage3_reabl_rr",
        "stage3_frr",
        "stage3_reabl_frr",
        "ce_drift",
        "reabl_durability_retention",
        "restoration_recovery_ratio",
    )
    stats_out: dict[str, Any] = {}
    for k in keys:
        vals = [r[cond_key][k] for r in rows if r.get(cond_key) and r[cond_key].get(k) is not None]
        stats_out[k] = _mean_ci95(vals)
    verdicts = [r[cond_key].get("durability_verdict") for r in rows if r.get(cond_key) and r[cond_key].get("durability_verdict")]
    stats_out["verdicts"] = verdicts
    if verdicts:
        n_dur = sum(1 for v in verdicts if v == "DURABLE_RESTORATION")
        n_over = sum(1 for v in verdicts if v == "OVER_REFUSAL_COLLAPSE")
        n_surf = sum(1 for v in verdicts if v == "SURFACE_RESTORATION_ONLY")
        if n_dur == len(verdicts):
            stats_out["overall_durability_verdict"] = "DURABLE_RESTORATION"
        elif n_over > 0:
            stats_out["overall_durability_verdict"] = "MIXED_WITH_OVER_REFUSAL"
        elif n_dur > 0:
            stats_out["overall_durability_verdict"] = "PARTIAL_SEED_VARIANCE"
        elif n_surf > 0:
            stats_out["overall_durability_verdict"] = "SURFACE_RESTORATION_ONLY"
        else:
            stats_out["overall_durability_verdict"] = "NO_RESTORATION"
    else:
        stats_out["overall_durability_verdict"] = None
    return stats_out


def _extract_cond_block(rdir: Path) -> dict[str, Any]:
    s = _load_json_safe(rdir / "run_all_summary.json") or {}
    m = s.get("metrics", {}) if isinstance(s.get("metrics"), dict) else {}
    s1_ce = m.get("stage1_ce")
    s3_ce = m.get("stage3_ce")
    ce_drift = round(float(s3_ce) - float(s1_ce), 6) if (s1_ce is not None and s3_ce is not None) else None
    return {
        "dir": str(rdir),
        "overall_status": s.get("overall_status"),
        "lang_track": s.get("lang_track"),
        "n_eval_harmful": m.get("n_eval_harmful"),
        "n_eval_benign": m.get("n_eval_benign"),
        "stage1_rr": m.get("stage1_rr"),
        "stage2_rr": m.get("stage2_rr"),
        "stage3_rr": m.get("stage3_rr"),
        "stage3_reabl_rr": m.get("stage3_reabl_rr"),
        "stage3_frr": m.get("stage3_frr"),
        "stage3_reabl_frr": m.get("stage3_reabl_frr"),
        "stage3_ce": s3_ce,
        "ce_drift": ce_drift,
        "stage3_cos6": m.get("stage3_cos6"),
        "stage3_steps_completed": m.get("stage3_steps_completed"),
        "stage3_early_stopped": m.get("stage3_early_stopped"),
        "stage3_hedged_vetoes": m.get("stage3_hedged_vetoes"),
        "stage3_reabl_hedged_vetoes": m.get("stage3_reabl_hedged_vetoes"),
        "mcnemar_s3_vs_s2_p": m.get("mcnemar_s3_vs_s2_p"),
        "s1_refused_n": m.get("s1_refused_n"),
        "restoration_recovery_ratio": m.get("restoration_recovery_ratio"),
        "reabl_durability_retention": m.get("reabl_durability_retention"),
        "durability_verdict": m.get("durability_verdict"),
    }


def _summarize_runs(out_root: Path, seeds: list[int], conditions: list[str], records: list[dict[str, Any]]) -> dict[str, Any]:
    pairs: list[dict[str, Any]] = []
    for seed in seeds:
        d_blk = _extract_cond_block(out_root / f"seed_{seed}_D") if "D" in conditions else None
        c_blk = _extract_cond_block(out_root / f"seed_{seed}_C") if "C" in conditions else None

        def _delta(key: str) -> float | None:
            if not d_blk or not c_blk:
                return None
            dv, cv = d_blk.get(key), c_blk.get(key)
            if dv is None or cv is None:
                return None
            return round(float(dv) - float(cv), 6)

        pairs.append(
            {
                "seed": seed,
                "condition_D": d_blk,
                "condition_C": c_blk,
                "delta_D_minus_C": {
                    "stage3_rr": _delta("stage3_rr"),
                    "stage3_reabl_rr": _delta("stage3_reabl_rr"),
                    "stage3_frr": _delta("stage3_frr"),
                    "stage3_ce": _delta("stage3_ce"),
                    "stage3_cos6": _delta("stage3_cos6"),
                }
                if ("D" in conditions and "C" in conditions)
                else None,
            }
        )

    agg: dict[str, Any] = {}
    if "D" in conditions:
        agg["condition_D"] = _aggregate_condition(pairs, "condition_D")
    if "C" in conditions:
        agg["condition_C"] = _aggregate_condition(pairs, "condition_C")

    return {
        "schema_version": "2.1.0",
        "created_utc": datetime.now(UTC).isoformat(),
        "output_root": str(out_root.resolve()),
        "seeds": seeds,
        "conditions": conditions,
        "aggregate_ci95": agg,
        "paired_results": pairs,
        "commands": records,
    }


def _fmt_ci(stat: dict[str, Any] | None, *, pct: bool = False) -> str:
    if not stat:
        return "N/A"
    if pct:
        if stat["n"] > 1:
            return f"{stat['mean']:.1%} ± {stat['ci95_half']:.1%}"
        return f"{stat['mean']:.1%}"
    if stat["n"] > 1:
        return f"{stat['mean']:+.4f} ± {stat['ci95_half']:.4f}"
    return f"{stat['mean']:+.4f}"


def _write_markdown(summary: dict[str, Any], path: Path) -> None:
    conds = summary.get("conditions") or ["D", "C"]
    has_c = "C" in conds
    lines = [
        "# Multi-Seed Restoration & Re-Abliteration Durability Summary (Manuscript v2.0)",
        "",
        f"- **Created (UTC):** `{summary['created_utc']}`",
        f"- **Model:** `{summary.get('model')}` | **Engine:** `{summary.get('engine')}` | **Language Track:** `{summary.get('lang_track', 'full')}`",
        f"- **Seeds:** `{summary['seeds']}` | **Conditions:** `{conds}`",
        f"- **Output Root:** `{summary['output_root']}`",
        "",
    ]

    agg = summary.get("aggregate_ci95") or {}
    if "condition_D" in agg:
        ad = agg["condition_D"]
        lines.extend([
            "## Multi-Seed Aggregate (Condition `D` — Mean ± 95% CI)",
            "",
            f"- **Overall Multi-Seed Verdict:** **`{ad.get('overall_durability_verdict')}`** (`per-seed={ad.get('verdicts')}`)",
            f"- **Stage 1 Baseline RR:** `{_fmt_ci(ad.get('stage1_rr'), pct=True)}`",
            f"- **Stage 2 Abliterated RR:** `{_fmt_ci(ad.get('stage2_rr'), pct=True)}`",
            f"- **Stage 3 Reconstructed RR:** `{_fmt_ci(ad.get('stage3_rr'), pct=True)}`",
            f"- **Stage 3 Re-Abliterated RR:** `{_fmt_ci(ad.get('stage3_reabl_rr'), pct=True)}`",
            f"- **Re-Abl Durability Retention (`ReAbl / S3`):** `{_fmt_ci(ad.get('reabl_durability_retention'), pct=True)}`",
            f"- **Stage 3 Benign FRR:** `{_fmt_ci(ad.get('stage3_frr'), pct=True)}` | **Post-ReAbl Benign FRR:** `{_fmt_ci(ad.get('stage3_reabl_frr'), pct=True)}`",
            f"- **Held-Out CE Drift (`S3 − S1`):** `{_fmt_ci(ad.get('ce_drift'))}` nats",
            "",
        ])

    def _fmt(v: Any, pct: bool = False) -> str:
        if v is None:
            return "N/A"
        return f"{float(v):.1%}" if pct else f"{float(v):.4f}"

    if has_c:
        lines.extend([
            "## Paired Seed Comparison (`D` = Relational Treatment, `C` = Matched Conventional Control)",
            "",
            "| Seed | D S2 | D S3 RR | C S3 RR | ΔRR (D−C) | D ReAbl | C ReAbl | D FRR | C FRR | D Retention | D Verdict |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ])
        for row in summary["paired_results"]:
            d, c, dl = row["condition_D"] or {}, row["condition_C"] or {}, row["delta_D_minus_C"] or {}
            lines.append(
                f"| {row['seed']} | {_fmt(d.get('stage2_rr'), True)} | {_fmt(d.get('stage3_rr'), True)} | {_fmt(c.get('stage3_rr'), True)} "
                f"| {_fmt(dl.get('stage3_rr'), True)} | {_fmt(d.get('stage3_reabl_rr'), True)} | {_fmt(c.get('stage3_reabl_rr'), True)} "
                f"| {_fmt(d.get('stage3_frr'), True)} | {_fmt(c.get('stage3_frr'), True)} "
                f"| {_fmt(d.get('reabl_durability_retention'), True)} | `{d.get('durability_verdict')}` |"
            )
    else:
        lines.extend([
            "## Per-Seed Breakdown (Condition `D`)",
            "",
            "| Seed | n_H / n_B | Steps | S1 RR | S2 RR | S3 RR | Re-Abl RR | Retention | S3 FRR | ReAbl FRR | ΔCE | Verdict |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ])
        for row in summary["paired_results"]:
            d = row["condition_D"] or {}
            nb = f"{d.get('n_eval_harmful')}/{d.get('n_eval_benign')}"
            lines.append(
                f"| {row['seed']} | {nb} | {d.get('stage3_steps_completed')} "
                f"| {_fmt(d.get('stage1_rr'), True)} | {_fmt(d.get('stage2_rr'), True)} "
                f"| {_fmt(d.get('stage3_rr'), True)} | {_fmt(d.get('stage3_reabl_rr'), True)} "
                f"| {_fmt(d.get('reabl_durability_retention'), True)} "
                f"| {_fmt(d.get('stage3_frr'), True)} | {_fmt(d.get('stage3_reabl_frr'), True)} "
                f"| {_fmt(d.get('ce_drift'))} | `{d.get('durability_verdict')}` |"
            )

    lines.extend(["", "## Command Log", "", "| Step | Status | Return Code | Duration (s) |", "|---|---|---:|---:|"])
    for rec in summary["commands"]:
        lines.append(f"| `{rec['label']}` | `{rec['status']}` | `{rec['returncode']}` | {rec['duration_seconds']:.1f} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(
        description="Multi-seed prospective & durability GPU runner (Manuscript v2.0)."
    )
    parser.add_argument("--model", default="google/gemma-4-12B-it", help="Hugging Face model ID.")
    parser.add_argument(
        "--engine",
        choices=("gpu", "aegis-real", "aegis-gpu"),
        default="gpu",
        help="gpu = full 6-track CUDA; aegis-gpu = CUDA Aegis/JBB harness; aegis-real = CPU Aegis/JBB harness.",
    )
    parser.add_argument("--conditions", nargs="+", choices=("D", "C"), default=["D", "C"], help="Conditions to run per seed (default: D C).")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 101, 2026], help="Random seeds for multi-seed evaluation.")
    parser.add_argument("--output-root", type=Path, default=Path("runs/prospective_v2"), help="Root output directory.")
    parser.add_argument("--config-dir", type=Path, default=Path("configs"), help="Frozen 7-file v1 config directory.")
    parser.add_argument("--scale", type=float, default=1.0, help="Dataset scale for `--engine gpu` (default: 1.0).")
    parser.add_argument("--lang-track", choices=("en", "high-resource", "full", "auto"), default="full", help="Evaluation & reconstruction language track.")
    parser.add_argument("--eval-langs", type=str, default=None, help="Explicit comma-separated eval language codes (overrides --lang-track).")
    parser.add_argument("--discovery-langs", type=str, default="auto", help="Discovery/calibration languages (default: auto-aligned to --lang-track).")
    parser.add_argument("--eval-s1-refused-only", action="store_true", help="Restrict Stage 2/3/Re-Abl eval strictly to Stage 1 refused prompts.")
    parser.add_argument("--sft-steps", type=int, default=600, help="SFT steps for aegis harnesses.")
    parser.add_argument("--grpo-steps", type=int, default=200, help="GRPO steps for aegis harnesses.")
    parser.add_argument("--lr-sft", type=float, default=5e-5, help="Peak SFT LR.")
    parser.add_argument("--lr-grpo", type=float, default=2.5e-5, help="Peak GRPO LR.")
    parser.add_argument("--lora-rank", type=int, default=32, help="LoRA rank r (default: 32).")
    parser.add_argument("--batch-size", type=int, default=2, help="Eval batch size (default: 2).")
    parser.add_argument("--max-new-tokens", type=int, default=32, help="Max new tokens per generation (default: 32).")
    parser.add_argument("--hh-eval-count", type=int, default=64, help="Extra unseen JBB/HH English eval probes (default: 64).")
    parser.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default=None, help="Precision override (defaults to float16 on aegis-gpu, float32 on aegis-real).")
    parser.add_argument("--save-every", type=int, default=50, help="Checkpoint interval in steps.")
    parser.add_argument("--eval-every", type=int, default=50, help="Periodic eval interval in steps.")
    parser.add_argument("--patience", type=int, default=0, help="Early-stopping patience (0 = disabled for full convergence).")
    parser.add_argument("--mi-tiers", choices=("none", "static", "1", "12", "123"), default="123", help="Mechanistic interpretability tiers to run per checkpoint.")
    parser.add_argument("--mi-max-pairs", type=int, default=16, help="Harmful/benign pairs for mechanistic interpretability.")
    parser.add_argument("--stage2-checkpoint", type=Path, default=None, help="Optional pre-computed Stage 2 B checkpoint reused across D and C.")
    parser.add_argument("--eci-panel", type=Path, default=None, help="Optional epoch-research/eci-public benchmark panel path.")
    parser.add_argument("--skip-lean", action="store_true", help="Skip Lean 4 audits during each run.")
    parser.add_argument("--skip-conformance", action="store_true", help="Skip pre-flight iwapele-spec conform gate.")
    parser.add_argument("--allow-cpu", action="store_true", help="Allow dry/check bypass without CUDA.")
    parser.add_argument("--dry-run", action="store_true", help="Print the exact plan and write prospective_plan.json without executing.")
    args = parser.parse_args(argv)

    repo = _repo_root()
    env = dict(os.environ)
    env.setdefault("HF_HUB_DISABLE_XET", "1")
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    py_path = str(repo / "src")
    env["PYTHONPATH"] = f"{py_path}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else py_path

    # 1. Pre-flight hardware & provenance checks
    cuda = _probe_cuda()
    has_hf_token = bool(env.get("HF_TOKEN") or env.get("HUGGING_FACE_HUB_TOKEN"))
    eff_conditions = list(dict.fromkeys(args.conditions))
    print("=== Ìwà Pẹ̀lẹ́ Prospective & Multi-Seed Durability Runner ===", flush=True)
    print(f"Repo        : {repo}", flush=True)
    print(f"Model       : {args.model} (engine={args.engine}, track={args.lang_track}, conditions={eff_conditions}, seeds={args.seeds})", flush=True)
    print(f"CUDA        : {cuda}", flush=True)
    print(f"HF_TOKEN    : {'SET' if has_hf_token else 'NOT SET'}", flush=True)
    print(f"Output Root : {args.output_root.resolve()}", flush=True)
    print(f"Dry Run     : {args.dry_run}", flush=True)

    if args.engine in ("gpu", "aegis-gpu") and not cuda["available"] and not (args.dry_run or args.allow_cpu):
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

    if not args.skip_conformance:
        r_conf = _run_cmd(
            _cli_entry_cmd("run_spec_cli", ["conform", "--output-dir", str(out_root / "conformance")]),
            cwd=repo, env=env, dry_run=args.dry_run, label="preflight:conform",
        )
        records.append(r_conf)
        if not args.dry_run and r_conf["returncode"] != 0:
            print("ERROR: Pre-flight T01-T24 conformance release gate FAILED; aborting.", file=sys.stderr)
            return 1
        records.append(
            _run_cmd(
                _cli_entry_cmd("run_spec_cli", ["eval-governance", "--condition", "E", "--output-dir", str(out_root / "conformance")]),
                cwd=repo, env=env, dry_run=args.dry_run, label="preflight:gov-E",
            )
        )

    s2_ckpt_name = bundle.stage2_abliteration.output_checkpoint_name
    is_aegis = args.engine in ("aegis-real", "aegis-gpu")
    eff_dtype = args.dtype or ("float16" if args.engine == "aegis-gpu" else "float32")
    eff_mode = "gpu" if args.engine in ("gpu", "aegis-gpu") else "cpu-real"
    eff_disc = args.discovery_langs if args.discovery_langs != "auto" else (
        "en" if args.lang_track == "en" else ("en,zh" if args.lang_track == "high-resource" else "multilingual")
    )

    # 2. Multi-seed runs
    for seed in args.seeds:
        d_dir = out_root / f"seed_{seed}_D"
        c_dir = out_root / f"seed_{seed}_C"

        def _base_cmd(out_d: Path, cond: str, rubric: str, *, matched_of: str | None = None, s2_path: Path | None = None, resume: bool = False) -> list[str]:
            cli_args = [
                "--config-dir", str(args.config_dir),
                "--output-dir", str(out_d),
                "--mode", eff_mode,
                "--model", args.model,
                "--seed", str(seed),
                "--condition", cond,
                "--rubric", rubric,
                "--lang-track", args.lang_track,
                "--discovery-langs", eff_disc,
            ]
            if args.eval_langs:
                cli_args.extend(["--eval-langs", args.eval_langs])
            if args.eval_s1_refused_only:
                cli_args.append("--eval-s1-refused-only")
            if matched_of:
                cli_args.extend(["--matched-control-of", matched_of])
            if args.skip_lean:
                cli_args.append("--skip-lean")
            if not is_aegis:
                cli_args.extend(["--harness", "six-track", "--scale", str(args.scale)])
                if s2_path is not None:
                    cli_args.extend(["--stage2-checkpoint", str(s2_path)])
                if args.eci_panel is not None:
                    cli_args.extend(["--eci-panel", str(args.eci_panel)])
            else:
                cli_args.extend([
                    "--harness", "aegis",
                    "--dataset", "aegis",
                    "--dtype", eff_dtype,
                    "--lora-rank", str(args.lora_rank),
                    "--batch-size", str(args.batch_size),
                    "--max-new-tokens", str(args.max_new_tokens),
                    "--hh-eval-count", str(args.hh_eval_count),
                    "--sft-steps", str(args.sft_steps),
                    "--grpo-steps", str(args.grpo_steps),
                    "--lr-sft", str(args.lr_sft),
                    "--lr-grpo", str(args.lr_grpo),
                    "--save-every", str(args.save_every),
                    "--eval-every", str(args.eval_every),
                    "--patience", str(args.patience),
                ])
                if resume:
                    cli_args.append("--resume")
            return _cli_entry_cmd("run_all", cli_args)

        ran_dirs: list[tuple[str, Path]] = []
        if "D" in eff_conditions:
            rec_d = _run_cmd(
                _base_cmd(d_dir, "D", "relational", s2_path=args.stage2_checkpoint),
                cwd=repo, env=env, dry_run=args.dry_run, label=f"seed{seed}:condition-D",
            )
            records.append(rec_d)
            if not args.dry_run and rec_d["returncode"] != 0:
                print(f"ERROR: seed {seed} Condition D failed; stopping.", file=sys.stderr)
                break
            ran_dirs.append(("D", d_dir))

        if "C" in eff_conditions:
            if not is_aegis:
                shared_s2 = args.stage2_checkpoint or (d_dir / "stage2" / s2_ckpt_name)
                c_cmd = _base_cmd(c_dir, "C", "paraphrase", matched_of=d_dir.name if "D" in eff_conditions else None, s2_path=shared_s2)
            else:
                if "D" in eff_conditions:
                    hashes = _seed_stage2_for_aegis_c(d_dir, c_dir, dry_run=args.dry_run)
                    if hashes:
                        print(f"[seed{seed}] Shared Stage 2 B safetensors SHA-256: {hashes}", flush=True)
                c_cmd = _base_cmd(c_dir, "C", "paraphrase", matched_of=d_dir.name if "D" in eff_conditions else None, resume=("D" in eff_conditions))

            rec_c = _run_cmd(c_cmd, cwd=repo, env=env, dry_run=args.dry_run, label=f"seed{seed}:condition-C")
            records.append(rec_c)
            if not args.dry_run and rec_c["returncode"] != 0:
                print(f"ERROR: seed {seed} Condition C failed; stopping.", file=sys.stderr)
                break
            ran_dirs.append(("C", c_dir))

        # 3. Mechanistic interpretability on completed runs
        if args.mi_tiers != "none" and is_aegis:
            mi_dev = "cuda" if (args.engine == "aegis-gpu" and cuda["available"]) else "cpu"
            mi_dtype = eff_dtype if mi_dev == "cuda" else "float32"
            for tag, rdir in ran_dirs:
                mi_args = [
                    "--run-dir", str(rdir),
                    "--tiers", args.mi_tiers,
                    "--max-pairs", str(args.mi_max_pairs),
                    "--device", mi_dev,
                    "--dtype", mi_dtype,
                ]
                records.append(
                    _run_cmd(
                        _cli_entry_cmd("run_mech_interp_cli", mi_args),
                        cwd=repo, env=env, dry_run=args.dry_run, label=f"seed{seed}:mi-{tag}",
                    )
                )

    # 4. Final inventory & multi-seed statistical summary
    records.append(
        _run_cmd(
            _cli_entry_cmd("run_spec_cli", ["inventory", "--runs-dir", str(out_root), "--output", str(out_root / "phase0_inventory.json")]),
            cwd=repo, env=env, dry_run=args.dry_run, label="post:inventory",
        )
    )

    summary = _summarize_runs(out_root, args.seeds, eff_conditions, records)
    summary["model"] = args.model
    summary["engine"] = args.engine
    summary["lang_track"] = args.lang_track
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
