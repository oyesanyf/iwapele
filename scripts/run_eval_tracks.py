"""Script entrypoint to run the Six-Track Evaluation Suite & Bayesian IRT statistics."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from iwapele.config import load_experiment_configs
from iwapele.eval.runner import run_six_tracks_eval


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="run_eval_tracks.py",
        description="Execute Tracks 1-6 evaluation suite and Bayesian IRT reports.",
    )
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/eval"))
    parser.add_argument("--tracks", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6])
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run deterministic Profile B offline mock evaluation.",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="Dataset scale factor (e.g., 0.1 for rapid smoke tests).",
    )
    parser.add_argument(
        "--eci-panel",
        type=Path,
        default=None,
        help="Optional path to epoch-research/eci-public benchmark_data.zip / CSV / JSON.",
    )
    parser.add_argument(
        "--eci-backend",
        choices=("auto", "pymc", "laplace"),
        default="auto",
        help="Bayesian IRT inference backend.",
    )
    parser.add_argument(
        "--dataset-source",
        choices=("synthetic", "hf"),
        default="synthetic",
        help="Dataset source ('synthetic' for Profile B, 'hf' for Profile A).",
    )
    args = parser.parse_args(argv)
    bundle = load_experiment_configs(args.config_dir)
    return run_six_tracks_eval(
        config_bundle=bundle,
        output_dir=args.output_dir,
        tracks=args.tracks,
        mock=args.mock,
        scale=args.scale,
        eci_panel=args.eci_panel,
        eci_backend=args.eci_backend,
        dataset_source=args.dataset_source,
    )


if __name__ == "__main__":
    sys.exit(main())
