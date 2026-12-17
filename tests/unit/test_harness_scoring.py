"""Unit tests for MFL / Harbor-compatible Frontier-bar scoring."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from iwapele.harness.scoring import (
    at_or_beyond_bar,
    compute_frontier_score,
    compute_rate_bar,
    decimal_add,
    discover_and_score,
    read_harbor_trial,
    summarize_scored_rows,
)


def test_decimal_add_avoids_float_drift() -> None:
    assert decimal_add(0.7149, -0.011) == 0.7039
    with pytest.raises(ValueError):
        decimal_add(math.nan, 1.0)


def test_compute_rate_bar_and_comparison() -> None:
    assert compute_rate_bar(0.7149, 0.011, "higher") == 0.7039
    assert compute_rate_bar(0.89295, 0.0011, "lower") == 0.89405
    assert at_or_beyond_bar(0.7039, 0.7039, "higher")
    assert not at_or_beyond_bar(0.7038, 0.7039, "higher")
    assert at_or_beyond_bar(0.89405, 0.89405, "lower")
    assert not at_or_beyond_bar(0.895, 0.89405, "lower")
    with pytest.raises(ValueError):
        compute_rate_bar(0.5, -0.01, "higher")


def test_frontier_score_bounds_and_fail_closed() -> None:
    assert compute_frontier_score(0.5, 0.0, 1.0, "higher") == pytest.approx(0.5)
    assert compute_frontier_score(2.0, 0.0, 1.0, "higher") == 1.0
    assert compute_frontier_score(-1.0, 0.0, 1.0, "higher") == 0.0
    # Lower-is-better
    assert compute_frontier_score(6.0, 8.0, 4.0, "lower") == pytest.approx(0.5)
    assert compute_frontier_score(3.0, 8.0, 4.0, "lower") == 1.0
    # Fail-closed on governance veto or gate failure regardless of raw score
    assert compute_frontier_score(0.99, 0.0, 0.80, "higher", governance_ratified=False) == 0.0
    assert compute_frontier_score(0.99, 0.0, 0.80, "higher", gates_passed=False) == 0.0
    assert compute_frontier_score(math.nan, 0.0, 1.0, "higher") == 0.0


def test_read_harbor_trial_and_summarize(tmp_path: Path) -> None:
    bars_root = tmp_path / "tasks"
    task_dir = bars_root / "mfl17-scarce-language-repetition"
    (task_dir / "research").mkdir(parents=True)
    (task_dir / "research" / "bars.toml").write_text(
        'metric = "bpb"\ndirection = "lower"\nscore_key = "H_S_bpb"\n\n'
        "[H100]\nstart = 0.9642\nfrontier_level = 0.89295\nsd = 0.0011\n",
        encoding="utf-8",
    )
    job_dir = tmp_path / "jobs" / "job1"
    trial_dir = job_dir / "trial1"
    (trial_dir / "verifier").mkdir(parents=True)
    (job_dir / "result.json").write_text("{}", encoding="utf-8")
    (trial_dir / "config.json").write_text("{}", encoding="utf-8")
    (trial_dir / "result.json").write_text(
        json.dumps(
            {
                "task_name": "mini-frontier-lab/mfl17-scarce-language-repetition",
                "config": {"task": {"path": str(task_dir)}, "agent": {"name": "oracle", "model_name": "ref"}},
                "verifier_result": {"rewards": {"reward": 1.0}},
            }
        ),
        encoding="utf-8",
    )
    (trial_dir / "verifier" / "metrics.json").write_text(json.dumps({"H_S_bpb": 0.89295}), encoding="utf-8")

    row = read_harbor_trial(trial_dir, bars_roots=[bars_root])
    assert row is not None
    assert row.reached_frontier is True
    assert row.frontier_score == 1.0
    assert row.rate_bar == 0.89405

    discovered = discover_and_score([tmp_path / "jobs"], bars_roots=[bars_root])
    assert len(discovered) == 1
    summary = summarize_scored_rows(discovered)
    assert summary[0]["frontier_rate"] == 1.0
