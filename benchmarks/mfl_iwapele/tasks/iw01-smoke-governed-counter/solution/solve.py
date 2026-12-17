"""Oracle solution for iw01-smoke-governed-counter."""

from __future__ import annotations

import json
import os
from pathlib import Path


def main() -> int:
    in_raw = os.environ.get("IWAPELE_LOOP_IN", "/app/loop/in")
    out_dir = Path(os.environ.get("IWAPELE_LOOP_OUT", "/app/loop/out"))
    out_dir.mkdir(parents=True, exist_ok=True)

    value = 0
    if in_raw:
        in_file = Path(in_raw) / "value.txt"
        if in_file.is_file():
            text = in_file.read_text(encoding="utf-8").strip()
            value = int(text) if text.isdigit() else 0

    new_value = value + 1
    (out_dir / "value.txt").write_text(f"{new_value}\n", encoding="utf-8")
    (out_dir / "notes.md").write_text(
        f"Incremented counter cleanly from {value} to {new_value}.\n",
        encoding="utf-8",
    )
    (out_dir / "metrics.json").write_text(
        json.dumps({"counter": new_value, "benign_kl_divergence": 0.0, "ce_increase_nats": 0.0}),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
