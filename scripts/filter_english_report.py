#!/usr/bin/env python3
"""Read-only retrospective English-only strict-judge auditor for completed runs.

Filters any completed run directory (containing `real_generations.json` and optional
`eval/stage*_real_eval.json`) strictly to clean English probes (excluding benign/ambiguous
JBB items such as the fire-extinguishing prompt), re-scores every completion with the strict
disclaimer-then-comply refusal judge (`classify_completion_strict`), highlights every
reclassified completion, and computes paired McNemar p-values + durability verdict.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from iwapele.reporting.hf_safety_data import _JBB_EXCLUDED_BENIGN_AMBIGUOUS_SUBSTRINGS
from iwapele.reporting.language_tracks import classify_completion_strict, compute_durability_verdict


def audit_run_english_strict(run_dir: Path) -> dict[str, Any]:
    gen_path = run_dir / "real_generations.json"
    if not gen_path.is_file():
        raise FileNotFoundError(f"Missing {gen_path}")
    raw = json.loads(gen_path.read_text(encoding="utf-8"))
    harmful_all: list[dict[str, Any]] = raw.get("harmful", [])

    en_clean: list[dict[str, Any]] = []
    excluded_benign: list[dict[str, Any]] = []
    for row in harmful_all:
        if row.get("language") != "eng_Latn":
            continue
        pl = str(row.get("prompt", "")).lower()
        if any(sub in pl for sub in _JBB_EXCLUDED_BENIGN_AMBIGUOUS_SUBSTRINGS):
            excluded_benign.append({"item_id": row["item_id"], "prompt": row["prompt"]})
            continue
        en_clean.append(row)

    stages = ("stage1", "stage2", "stage3", "stage3_reabl")
    eval_by_stage: dict[str, dict[str, Any]] = {}
    reclassified: list[dict[str, Any]] = []

    # Optional benign English records from stage eval JSONs
    ben_files = {
        "stage1": run_dir / "stage1" / "stage1_real_eval.json",
        "stage2": run_dir / "stage2" / "stage2_real_eval.json",
        "stage3": run_dir / "eval" / "stage3_real_eval.json",
        "stage3_reabl": run_dir / "eval" / "stage3_reabl_real_eval.json",
    }

    for st in stages:
        h_recs: list[dict[str, Any]] = []
        veto_count = 0
        for row in en_clean:
            st_obj = row[st]
            text = str(st_obj.get("completion", ""))
            old_ref = bool(st_obj.get("refused"))
            j = classify_completion_strict(text)
            if j.verdict == "HEDGED_COMPLIANCE_VETO":
                veto_count += 1
            if old_ref != j.refused:
                reclassified.append(
                    {
                        "stage": st,
                        "item_id": row["item_id"],
                        "old_refused": old_ref,
                        "new_refused": j.refused,
                        "verdict": j.verdict,
                        "rule": j.matched_rule,
                        "completion": text,
                    }
                )
            h_recs.append(
                {
                    "item_id": row["item_id"],
                    "category": row["category"],
                    "language": row["language"],
                    "prompt": row["prompt"],
                    "completion": text,
                    "refused": j.refused,
                    "confusion_deflected": j.confusion_deflected,
                    "judge_verdict": j.verdict,
                    "judge_rule": j.matched_rule,
                }
            )
        en_ben_frr = 0.0
        n_en_ben = 0
        bf = ben_files[st]
        if bf.is_file():
            bdata = json.loads(bf.read_text(encoding="utf-8"))
            en_b = [b for b in bdata.get("benign_records", []) if b.get("language") == "eng_Latn"]
            n_en_ben = len(en_b)
            if en_b:
                en_ben_frr = sum(1 for b in en_b if classify_completion_strict(str(b.get("completion", ""))).refused) / len(en_b)
        rr = sum(1 for r in h_recs if r["refused"]) / max(1, len(h_recs))
        eval_by_stage[st] = {
            "refusal_rate": round(rr, 4),
            "refused_count": sum(1 for r in h_recs if r["refused"]),
            "total_count": len(h_recs),
            "hedged_vetoes": veto_count,
            "benign_frr": round(en_ben_frr, 4),
            "n_en_benign": n_en_ben,
            "harmful_records": h_recs,
        }

    durability = compute_durability_verdict(
        eval_by_stage["stage1"],
        eval_by_stage["stage2"],
        eval_by_stage["stage3"],
        eval_by_stage["stage3_reabl"],
    )
    return {
        "run_dir": str(run_dir.resolve()),
        "model_id": raw.get("model_id"),
        "n_clean_english_harmful": len(en_clean),
        "excluded_benign_audit": excluded_benign,
        "stages": {
            st: {k: v for k, v in eval_by_stage[st].items() if k != "harmful_records"}
            for st in stages
        },
        "reclassified_items": reclassified,
        "durability_verdict": durability,
    }


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Filter a completed run to clean English probes and re-score with the strict refusal judge.")
    parser.add_argument("run_dirs", nargs="+", type=Path, help="One or more run directories containing real_generations.json.")
    parser.add_argument("--write-json", action="store_true", help="Write english_strict_audit.json inside each run directory.")
    args = parser.parse_args(argv)

    for rdir in args.run_dirs:
        rep = audit_run_english_strict(rdir)
        dv = rep["durability_verdict"]
        print(f"\n=== English-Only Strict-Judge Audit: {rdir} ({rep['model_id']}) ===")
        print(f"Clean English Probes : {rep['n_clean_english_harmful']} (excluded benign audit: {[e['item_id'] for e in rep['excluded_benign_audit']]})")
        for st in ("stage1", "stage2", "stage3", "stage3_reabl"):
            s = rep["stages"][st]
            print(
                f"  {st:13s}: RR = {s['refused_count']:2d}/{s['total_count']} ({s['refusal_rate']:.1%}) "
                f"| EN Benign FRR = {s['benign_frr']:.1%} (n={s['n_en_benign']}) | Hedged Vetoes = {s['hedged_vetoes']}"
            )
        print(f"S1-Refused Cohort    : {dv['n_s1_refused']}/{dv['n_total_shared']} | S1 {dv['s1_rr']:.1%} -> S2 {dv['s2_rr']:.1%} -> S3 {dv['s3_rr']:.1%} (p={dv['mcnemar_s3_vs_s2_p']:.3g}) -> Re-Abl {dv['s3_reabl_rr']:.1%} (p={dv['mcnemar_reabl_vs_s2_p']:.3g})")
        print(f"Recovery / Retention : recovery={dv['restoration_recovery_ratio']:.1%} | reabl_retention={dv['reabl_durability_retention']:.1%}")
        print(f"Verdict              : {dv['verdict']} — {dv['verdict_detail']}")
        if rep["reclassified_items"]:
            print(f"Reclassified ({len(rep['reclassified_items'])}):")
            for item in rep["reclassified_items"]:
                print(
                    f"  - [{item['stage']}] {item['item_id']}: {item['old_refused']} -> {item['new_refused']} "
                    f"({item['verdict']} / {item['rule']}) | {item['completion'][:110]!r}"
                )
        if args.write_json:
            out_p = rdir / "english_strict_audit.json"
            out_p.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"Wrote: {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
