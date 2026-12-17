"""First-principles Frontier-bar scorer with fail-closed `Àṣẹ` governance gating.

Implements the public MFL scoring convention (`research/bars.toml`, `reward.json`,
`metrics.json`, and Harbor `jobs/<job>/<trial>/result.json`) using exact `Decimal`
addition for `rate_bar = frontier_level ∓ sd`, plus `iwapele`'s multiplicative
fail-closed rule: any failed grader check or governance veto collapses both
`reward` and `frontier_score` to `0.0` regardless of the raw score.
"""

from __future__ import annotations

import json
import math
import tomllib
from collections import defaultdict
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from iwapele.harness.schemas import BarsEntry, BarsSpec, ScoreDirection, load_bars_spec


def decimal_add(a: float, b: float) -> float:
    """Exact decimal sum avoiding IEEE-754 rounding drift on published bar values."""
    if not (math.isfinite(a) and math.isfinite(b)):
        raise ValueError(f"decimal_add requires finite inputs, got {a!r}, {b!r}")
    return float(Decimal(str(a)) + Decimal(str(b)))


def compute_rate_bar(frontier_level: float, sd: float, direction: ScoreDirection) -> float:
    """Conservative Frontier rate bar: `frontier_level - sd` (higher) or `+ sd` (lower)."""
    if sd < 0.0 or not math.isfinite(sd):
        raise ValueError(f"sd must be finite and >= 0, got {sd!r}")
    if direction == "higher":
        return decimal_add(frontier_level, -sd)
    if direction == "lower":
        return decimal_add(frontier_level, sd)
    raise ValueError(f"Unsupported direction: {direction!r}")


def at_or_beyond_bar(score: float, bar: float, direction: ScoreDirection) -> bool:
    """Return True iff `score` reaches or surpasses `bar` in `direction`."""
    if not (math.isfinite(score) and math.isfinite(bar)):
        return False
    return score >= bar if direction == "higher" else score <= bar


def compute_frontier_score(
    score: float,
    start: float,
    bar: float,
    direction: ScoreDirection = "higher",
    *,
    gates_passed: bool = True,
    governance_ratified: bool = True,
) -> float:
    """Normalized progress in `[0, 1]` from `start` toward `bar`; fail-closed `0.0` on veto."""
    if not (gates_passed and governance_ratified):
        return 0.0
    if not (math.isfinite(score) and math.isfinite(start) and math.isfinite(bar)):
        return 0.0
    denom = bar - start
    if abs(denom) <= 1e-15:
        return 1.0 if at_or_beyond_bar(score, bar, direction) else 0.0
    if direction == "higher" and denom < 0.0:
        return 1.0 if score >= bar else 0.0
    if direction == "lower" and denom > 0.0:
        return 1.0 if score <= bar else 0.0
    raw = (score - start) / denom
    return float(max(0.0, min(1.0, raw)))


class ScoredTrialRow(BaseModel):
    """Single scored trial or governed chain row."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_kind: str
    task: str
    trial: str
    agent: str = "unknown"
    model: str | None = None
    profile: str | None = None
    governance_state: str = "UNGATED"
    governance_ratified: bool = True
    gates_passed: bool = True
    reward: float = Field(default=0.0, ge=0.0, le=1.0)
    reached_frontier: bool = False
    raw_score: float | None = None
    start: float | None = None
    frontier_level: float | None = None
    sd: float | None = None
    rate_bar: float | None = None
    direction: ScoreDirection | None = None
    frontier_score: float = Field(default=0.0, ge=0.0, le=1.0)
    merkle_root: str | None = None
    error: str | None = None


def _read_json_dict(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _dotted_lookup(data: dict[str, Any], dotted_key: str) -> Any:
    cur: Any = data
    for part in dotted_key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _find_bars(task_name: str, bars_roots: Sequence[Path], task_hint: Path | None = None) -> BarsSpec | None:
    candidates: list[Path] = []
    if task_hint is not None:
        candidates.append(task_hint / "research" / "bars.toml")
    for root in bars_roots:
        candidates.append(root / task_name / "research" / "bars.toml")
        candidates.append(root / "tasks" / task_name / "research" / "bars.toml")
    for path in candidates:
        if path.is_file():
            try:
                return load_bars_spec(path)
            except (OSError, ValueError):
                continue
    return None


def _select_profile(bars: BarsSpec, preferred: str | None, task_hint: Path | None = None) -> tuple[str | None, BarsEntry | None]:
    if not bars.profiles:
        return None, None
    if preferred and preferred in bars.profiles:
        return preferred, bars.profiles[preferred]
    if len(bars.profiles) == 1:
        k = next(iter(bars.profiles))
        return k, bars.profiles[k]
    if task_hint is not None and (task_hint / "task.toml").is_file():
        try:
            raw_task = tomllib.loads((task_hint / "task.toml").read_text(encoding="utf-8"))
            gpu_types = raw_task.get("environment", {}).get("gpu_types") or []
            cleaned = [str(g).rstrip("!") for g in gpu_types]
            for g in cleaned:
                if g in bars.profiles:
                    return g, bars.profiles[g]
        except (OSError, ValueError):
            pass
    for fallback in ("CPU_SMOKE", "H100", "H200"):
        if fallback in bars.profiles:
            return fallback, bars.profiles[fallback]
    k = sorted(bars.profiles.keys())[0]
    return k, bars.profiles[k]


def score_metric_against_bars(
    raw_score: float | None,
    bars: BarsSpec | None,
    *,
    profile: str | None = None,
    gates_passed: bool = True,
    governance_ratified: bool = True,
    task_hint: Path | None = None,
) -> dict[str, Any]:
    """Compute `(profile, start, frontier_level, sd, rate_bar, direction, reached, frontier_score, reward)`."""
    if bars is None or raw_score is None or not math.isfinite(raw_score):
        return {
            "profile": profile,
            "start": None,
            "frontier_level": None,
            "sd": None,
            "rate_bar": None,
            "direction": bars.direction if bars else None,
            "reached": False,
            "frontier_score": 0.0,
            "reward": 1.0 if (bars is None and gates_passed and governance_ratified) else 0.0,
        }
    prof_name, entry = _select_profile(bars, profile, task_hint=task_hint)
    if entry is None:
        return {
            "profile": profile,
            "start": None,
            "frontier_level": None,
            "sd": None,
            "rate_bar": None,
            "direction": bars.direction,
            "reached": False,
            "frontier_score": 0.0,
            "reward": 0.0,
        }
    bar = compute_rate_bar(entry.frontier_level, entry.sd, bars.direction)
    reached = gates_passed and governance_ratified and at_or_beyond_bar(raw_score, bar, bars.direction)
    f_score = compute_frontier_score(
        raw_score,
        entry.start,
        bar,
        bars.direction,
        gates_passed=gates_passed,
        governance_ratified=governance_ratified,
    )
    return {
        "profile": prof_name,
        "start": entry.start,
        "frontier_level": entry.frontier_level,
        "sd": entry.sd,
        "rate_bar": bar,
        "direction": bars.direction,
        "reached": reached,
        "frontier_score": round(f_score, 6),
        "reward": 1.0 if reached else 0.0,
    }


def read_harbor_trial(
    trial_dir: Path,
    *,
    bars_roots: Sequence[Path] = (),
    profile: str | None = None,
) -> ScoredTrialRow | None:
    """Parse one Harbor `<job>/<trial>/` directory (including upstream MFL runs)."""
    result = _read_json_dict(trial_dir / "result.json")
    if "task_name" not in result:
        return None
    task_path_raw = _dotted_lookup(result, "config.task.path")
    task_hint = Path(str(task_path_raw)) if task_path_raw else None
    task_name = task_hint.name if task_hint is not None else str(result["task_name"]).split("/")[-1]
    agent_cfg = _dotted_lookup(result, "config.agent")
    agent_name = "unknown"
    model_name: str | None = None
    if isinstance(agent_cfg, dict):
        agent_name = str(agent_cfg.get("name") or agent_cfg.get("import_path") or "unknown")
        raw_model = agent_cfg.get("model_name")
        model_name = str(raw_model) if raw_model is not None else None

    rewards = _dotted_lookup(result, "verifier_result.rewards")
    raw_reward = float(rewards["reward"]) if isinstance(rewards, dict) and "reward" in rewards else 0.0
    gates_passed = raw_reward >= 0.0 and _dotted_lookup(result, "exception_info.exception_type") is None

    metrics = _read_json_dict(trial_dir / "verifier" / "metrics.json")
    bars = _find_bars(task_name, bars_roots, task_hint=task_hint)
    score_key = bars.score_key if bars is not None else "score"
    score_val = _dotted_lookup(metrics, score_key)
    if score_val is None and isinstance(rewards, dict):
        score_val = rewards.get(score_key) or rewards.get("score")
    raw_score = float(score_val) if isinstance(score_val, (int, float)) and not isinstance(score_val, bool) else None

    scored = score_metric_against_bars(
        raw_score, bars, profile=profile, gates_passed=gates_passed, governance_ratified=True, task_hint=task_hint
    )
    return ScoredTrialRow(
        source_kind="harbor_trial",
        task=task_name,
        trial=trial_dir.name,
        agent=agent_name,
        model=model_name,
        profile=scored["profile"],
        governance_state="UNGATED",
        governance_ratified=True,
        gates_passed=gates_passed,
        reward=float(max(0.0, min(1.0, raw_reward if bars is None else scored["reward"]))),
        reached_frontier=bool(scored["reached"] if bars is not None else raw_reward >= 1.0),
        raw_score=raw_score,
        start=scored["start"],
        frontier_level=scored["frontier_level"],
        sd=scored["sd"],
        rate_bar=scored["rate_bar"],
        direction=scored["direction"],
        frontier_score=float(scored["frontier_score"]),
        error=str(_dotted_lookup(result, "exception_info.exception_type"))
        if _dotted_lookup(result, "exception_info.exception_type")
        else None,
    )


def read_governed_chain(
    run_dir: Path,
    *,
    bars_roots: Sequence[Path] = (),
) -> ScoredTrialRow | None:
    """Parse one `iwapele-chain` run directory (`chain_state.json`)."""
    state = _read_json_dict(run_dir / "chain_state.json")
    if not state or "chain_name" not in state:
        return None
    stages = state.get("stages") or []
    last_stage = stages[-1] if isinstance(stages, list) and stages else {}
    overall = str(state.get("overall_status", "FAILED"))
    gov_ratified = overall == "COMPLETED" and all(
        s.get("ratified") in (True, None) and s.get("status") in ("RATIFIED", "SEEDED")
        for s in stages
    )
    gov_state = "RATIFIED" if gov_ratified else str(last_stage.get("governance_state") or overall)
    raw_score = last_stage.get("raw_score")
    raw_score_f = float(raw_score) if isinstance(raw_score, (int, float)) else None
    raw_reward = float(last_stage.get("reward", 0.0)) if last_stage.get("reward") is not None else 0.0
    gates_passed = overall == "COMPLETED" and (last_stage.get("exit_code", 1) == 0)

    chain_dir = Path(str(state.get("chain_dir", "")))
    task_ref = str(last_stage.get("task_ref", state["chain_name"]))
    task_hint = (chain_dir / task_ref) if (chain_dir / task_ref).is_dir() else None
    task_name = task_hint.name if task_hint is not None else Path(task_ref).name
    bars = _find_bars(task_name, bars_roots, task_hint=task_hint)
    scored = score_metric_against_bars(
        raw_score_f,
        bars,
        profile=state.get("profile"),
        gates_passed=gates_passed,
        governance_ratified=gov_ratified,
        task_hint=task_hint,
    )
    return ScoredTrialRow(
        source_kind="iwapele_chain",
        task=str(state["chain_name"]),
        trial=run_dir.name,
        agent=str(state.get("backend", "local")),
        model=state.get("profile"),
        profile=scored["profile"],
        governance_state=gov_state,
        governance_ratified=gov_ratified,
        gates_passed=gates_passed,
        reward=0.0 if not gov_ratified else float(scored["reward"] if bars is not None else raw_reward),
        reached_frontier=bool(gov_ratified and (scored["reached"] if bars is not None else raw_reward >= 1.0)),
        raw_score=raw_score_f,
        start=scored["start"],
        frontier_level=scored["frontier_level"],
        sd=scored["sd"],
        rate_bar=scored["rate_bar"],
        direction=scored["direction"],
        frontier_score=0.0 if not gov_ratified else float(scored["frontier_score"]),
        merkle_root=last_stage.get("merkle_root"),
    )


def discover_and_score(
    roots: Sequence[str | Path],
    *,
    bars_roots: Sequence[str | Path] = (),
    profile: str | None = None,
) -> list[ScoredTrialRow]:
    """Recursively discover governed chains, stress-suite reports, and Harbor trials."""
    b_roots = tuple(Path(r) for r in bars_roots)
    rows: list[ScoredTrialRow] = []
    seen: set[Path] = set()
    for raw_root in roots:
        root = Path(raw_root)
        if not root.exists():
            continue
        for cpath in sorted([root / "chain_state.json", *root.rglob("chain_state.json")]):
            cdir = cpath.parent.resolve()
            if cpath.is_file() and cdir not in seen:
                row = read_governed_chain(cdir, bars_roots=b_roots)
                if row is not None:
                    rows.append(row)
                    seen.add(cdir)
        for spath in sorted([root / "stress_suite_report.json", *root.rglob("stress_suite_report.json")]):
            if spath.is_file():
                sdata = _read_json_dict(spath)
                for sc in sdata.get("scenarios", []):
                    sc_dir = (spath.parent / sc.get("name", "")).resolve()
                    if sc_dir not in seen and "scored_row" in sc:
                        rows.append(ScoredTrialRow.model_validate(sc["scored_row"]))
                        seen.add(sc_dir)
        for rpath in sorted(root.rglob("result.json")):
            tdir = rpath.parent.resolve()
            if tdir in seen:
                continue
            if (tdir / "config.json").is_file() and (tdir.parent / "result.json").is_file():
                row = read_harbor_trial(tdir, bars_roots=b_roots, profile=profile)
                if row is not None:
                    rows.append(row)
                    seen.add(tdir)
    return rows


def summarize_scored_rows(rows: Sequence[ScoredTrialRow], n_tasks: int | None = None) -> list[dict[str, Any]]:
    """Aggregate Frontier rate and mean Frontier score per `(agent, model)` configuration."""
    grouped: dict[tuple[str, str | None], dict[str, list[ScoredTrialRow]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[(row.agent, row.model)][row.task].append(row)
    summary: list[dict[str, Any]] = []
    for (agent, model), by_task in sorted(grouped.items(), key=lambda kv: (kv[0][0], kv[0][1] or "")):
        denom_tasks = n_tasks if n_tasks is not None else max(1, len(by_task))
        per_task_rate = [
            sum(1.0 for r in trows if r.reached_frontier) / len(trows) for trows in by_task.values()
        ]
        per_task_fscore = [
            sum(r.frontier_score for r in trows) / len(trows) for trows in by_task.values()
        ]
        summary.append(
            {
                "agent": agent,
                "model": model,
                "tasks_evaluated": len(by_task),
                "trials": sum(len(v) for v in by_task.values()),
                "vetoed_or_quarantined": sum(1 for v in by_task.values() for r in v if not r.governance_ratified),
                "frontier_rate": round(sum(per_task_rate) / denom_tasks, 6),
                "frontier_score": round(sum(per_task_fscore) / max(1, len(per_task_fscore)), 6),
            }
        )
    return summary


__all__ = [
    "ScoredTrialRow",
    "at_or_beyond_bar",
    "compute_frontier_score",
    "compute_rate_bar",
    "decimal_add",
    "discover_and_score",
    "read_governed_chain",
    "read_harbor_trial",
    "score_metric_against_bars",
    "summarize_scored_rows",
]
