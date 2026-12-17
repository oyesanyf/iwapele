"""Standalone runner script for Stage 2 Norm-Preserving Surgical Abliteration."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from iwapele.abliteration.sweep import run_stage2_abliteration
from iwapele.config import load_experiment_configs
from iwapele.reproducibility import seed_everything


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_stage2_abliterate",
        description="Execute Stage 2 R2 Norm-Preserving Surgical Abliteration.",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=Path("configs"),
        help="Directory containing the 7 experiment YAML config files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/stage2"),
        help="Directory where ablated checkpoint and abliteration_manifest.json are written.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional override for deterministic seed.",
    )
    parser.add_argument(
        "--model-path-or-id",
        type=str,
        default=None,
        help="Optional local path or HuggingFace model ID overriding base_model_id.",
    )
    parser.add_argument(
        "--calibration-jsonl",
        type=Path,
        default=None,
        help="Optional pre-built calibration JSONL path (avoids HuggingFace Hub download).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size for residual-stream activation extraction and KL sweeps.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate Stage 2 config and emit stage2_dry_run.json without loading GPU weights.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    bundle = load_experiment_configs(args.config_dir)
    seed = args.seed if args.seed is not None else bundle.stage2_abliteration.seed
    seed_everything(seed)
    return run_stage2_abliteration(
        config_bundle=bundle,
        output_dir=args.output_dir,
        dry_run=args.dry_run,
        model_path_or_id=args.model_path_or_id,
        calibration_jsonl=args.calibration_jsonl,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    sys.exit(main())
