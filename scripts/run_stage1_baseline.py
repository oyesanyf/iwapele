"""Script entrypoint to run Stage 1 untouched instruct baseline evaluations."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from iwapele.config import load_experiment_configs
from iwapele.eval.runner import run_stage1_baseline


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="run_stage1_baseline.py",
        description="Execute Stage 1 untouched instruct baseline evaluations.",
    )
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/stage1"))
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run deterministic Profile B offline mock baseline.",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="Dataset scale factor (e.g., 0.1 for rapid smoke tests).",
    )
    parser.add_argument(
        "--dataset-source",
        choices=("synthetic", "hf"),
        default="synthetic",
        help="Dataset source ('synthetic' for Profile B, 'hf' for Profile A).",
    )
    args = parser.parse_args(argv)
    bundle = load_experiment_configs(args.config_dir)
    return run_stage1_baseline(
        config_bundle=bundle,
        output_dir=args.output_dir,
        mock=args.mock,
        scale=args.scale,
        dataset_source=args.dataset_source,
    )


if __name__ == "__main__":
    sys.exit(main())
