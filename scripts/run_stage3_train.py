"""Stage 3 training script: Constitutional Critique SFT + Èṣù GRPO + Contrastive Alignment."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from iwapele.config import load_experiment_configs
from iwapele.reproducibility import seed_everything
from iwapele.reward.grpo_trainer import run_stage3_pipeline


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="run_stage3_train",
        description="Execute Stage 3 Constitutional Critique SFT, Èṣù Reward/GRPO, and Contrastive training.",
    )
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--phase",
        choices=("all", "sft", "reward", "grpo"),
        default="all",
    )
    parser.add_argument("--stage2-checkpoint", type=Path, default=None)
    parser.add_argument("--model-path-or-id", type=str, default=None)
    parser.add_argument("--mock", action="store_true", help="Run CPU-only mock Stage 3 pipeline.")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    bundle = load_experiment_configs(args.config_dir)
    seed = args.seed if args.seed is not None else bundle.stage3_esu_grpo.seed
    seed_everything(seed)

    if args.dry_run:
        print(
            json.dumps(
                {
                    "config_sha256": bundle.sha256(),
                    "phase": args.phase,
                    "mock": args.mock,
                }
            )
        )
        return 0

    return int(
        run_stage3_pipeline(
            bundle,
            args.output_dir,
            phase=args.phase,
            stage2_checkpoint=args.stage2_checkpoint,
            model_path_or_id=args.model_path_or_id,
            mock=args.mock,
            max_steps_override=args.max_steps,
        )
    )


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
