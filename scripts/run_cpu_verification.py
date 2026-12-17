"""Standalone entrypoint for Profile B deterministic CPU verification (`iwapele-verify-cpu`)."""

from __future__ import annotations

import sys

from iwapele.cli import verify_cpu

if __name__ == "__main__":
    raise SystemExit(verify_cpu(sys.argv[1:]))
