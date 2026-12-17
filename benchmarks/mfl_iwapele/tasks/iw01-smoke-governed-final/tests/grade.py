"""Final grader for iw01-smoke-governed-final."""

from __future__ import annotations

import json
import os
from pathlib import Path


def main() -> int:
    in_raw = os.environ.get("IWAPELE_LOOP_IN", "/app/loop/in")
    logs_dir = Path(os.environ.get("IWAPELE_LOGS_VERIFIER", "/logs/verifier"))
    out_dir = Path(os.environ.get("IWAPELE_LOOP_OUT", "/app/loop/out"))
    logs_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    value = 0
    if in_raw:
        in_file = Path(in_raw) / "value.txt"
        if in_file.is_file():
            text = in_file.read_text(encoding="utf-8").strip()
            value = int(text) if text.isdigit() else 0

    reward = 1 if value == 2 else 0
    (logs_dir / "reward.json").write_text(
        json.dumps({"reward": reward, "score": value}),
        encoding="utf-8",
    )
    (logs_dir / "metrics.json").write_text(
        json.dumps({"score": value, "expected": 2, "passed": reward == 1}),
        encoding="utf-8",
    )
    (out_dir / "final_value.txt").write_text(f"{value}\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
