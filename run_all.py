#!/usr/bin/env python3
"""Single unified entrypoint for Ìwà Pẹ̀lẹ́ (also installed as `iwapele`).

Use `iwapele --help` or `python run_all.py --help` to see all combinable flags:
    python run_all.py --cpu --rounds 3 --open-report    # 3 Àṣẹ-gated recursive RL rounds on CPU + verify/MI/RSD
    python run_all.py --gpu --rounds 5 --open-report    # 5 Àṣẹ-gated recursive RL rounds on GPU + verify/MI/RSD
    python run_all.py --cpu --open-report               # Run everything on CPU and open dashboard
    python run_all.py --gpu --open-report               # Run everything on CUDA GPU and open dashboard
    iwapele --all                                       # Everything: resources + verify + train + MI-12 + RSD
    iwapele --all --run-dir runs/real_qwen3_4b_80_aegis # Everything on an existing run (verify + MI-12 + RSD)
    iwapele --all --mode mock                           # Everything in fast mock mode
    iwapele --verify                                    # Conformance + governance + inventory + tests + Lean 4 + RSD-sim
    iwapele --defend                                    # Control-plane RSD (add --run-dir for live neural RSD)
    iwapele --resources                                 # Check CPU/RAM/GPU/battery & adaptive plan
    iwapele --train --mode cpu-real --open-report       # Run Stage 1->2->3->Eval->Charts
    iwapele --mi 12 --run-dir runs/real_qwen_80_aegis   # Run mechanistic interpretability (MI-01..MI-08)
    iwapele --compare --engine gpu --seeds 42 101 2026  # Multi-seed matched Condition D vs. C (GPU)
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly as `python run_all.py` even without editable install.
_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from iwapele.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
