#!/usr/bin/env python3
"""Single-command end-to-end runner for the Ìwà Pẹ̀lẹ́ Alignment Experiment.

Usage:
    python run_all.py --check-resources              # Show detected laptop/GPU/RAM resources & adaptive plan
    python run_all.py --open-report                  # Adapts automatically to available GPU/RAM/battery & runs all steps
    python run_all.py --mode mock --open-report      # Fast (~1 min) offline synthetic verification on any CPU
    python run_all.py --mode cpu-real --open-report  # Force real weights on CPU (defaults to cached Qwen2.5-1.5B)
    python run_all.py --mode gpu                     # Full live google/gemma-4-12B-it run on an H100/A100 80GB node
    python run_all.py --skip-lean                    # Skip Lean 4 kernel audits (e.g., on a machine without Lean)
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly as `python run_all.py` even without editable install.
_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from iwapele.cli import run_all  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(run_all())
