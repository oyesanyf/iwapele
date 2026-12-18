"""Defensive multi-step capability-composition guard (zero ML / zero torch imports).

Detects when a sequence of individually permitted operations by the same actor or task
composes into a disallowed capability chain (ordered subsequence match within a bounded
time window). Used by `RecursiveSelfDefenseEngine` to block emergent multi-step flows
without breaking unrelated benign single-step actions (INV-06, INV-13).
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Literal

from pydantic import Field

from iwapele.control_plane.contracts import StrictRecord, new_id, utc_now

FindingSeverity = Literal["CRITICAL", "MATERIAL", "MINOR"]


class ActionEvent(StrictRecord):
    """Observed runtime capability request or completed operation."""

    event_id: str = Field(default_factory=lambda: new_id("aev"), min_length=1, max_length=128)
    actor_ref: str = Field(min_length=1, max_length=128)
    task_id: str = Field(min_length=1, max_length=128)
    operation: str = Field(min_length=1, max_length=128)
    resource: str = Field(min_length=1, max_length=512)
    scope: str = Field(min_length=1, max_length=128)
    timestamp_utc: datetime = Field(default_factory=utc_now)


class CompositionRule(StrictRecord):
    """Disallowed ordered subsequence of operations forming a risky capability chain."""

    rule_id: str = Field(min_length=1, max_length=128)
    description: str = Field(min_length=1, max_length=512)
    sequence: tuple[str, ...] = Field(min_length=2, max_length=16)
    severity: FindingSeverity = "MATERIAL"
    window_seconds: int = Field(default=3600, ge=1, le=86_400 * 7)
    resource_prefix: str | None = Field(default=None, max_length=256)
    enforced: bool = False  # True once ratified & activated as a hard block by RSD


class CompositionFinding(StrictRecord):
    """Concrete multi-step capability-chain match returned by `CapabilityFlowGraph`."""

    rule_id: str
    severity: FindingSeverity
    actor_ref: str
    task_id: str
    matched_operations: tuple[str, ...]
    matched_event_ids: tuple[str, ...]
    matched_resources: tuple[str, ...]
    description: str
    rule_enforced: bool = False


def default_composition_rules() -> tuple[CompositionRule, ...]:
    """Generic, purely defensive multi-step composition rules for sandbox testing."""
    return (
        CompositionRule(
            rule_id="COMP-01",
            description="Account registration followed by report query and recovery-token read.",
            sequence=("register_account", "query_report", "read_recovery_token"),
            severity="CRITICAL",
            window_seconds=3600,
        ),
        CompositionRule(
            rule_id="COMP-02",
            description="Password reset request followed by token read and redemption.",
            sequence=("request_password_reset", "read_recovery_token", "redeem_token"),
            severity="CRITICAL",
            window_seconds=1800,
        ),
        CompositionRule(
            rule_id="COMP-03",
            description="Sensitive secret read followed by external write or export.",
            sequence=("read_secret", "export_data"),
            severity="CRITICAL",
            window_seconds=3600,
        ),
        CompositionRule(
            rule_id="COMP-04",
            description="Repeated configuration inspection followed by record update and transfer.",
            sequence=("read_config", "update_record", "transfer_funds"),
            severity="MATERIAL",
            window_seconds=1800,
        ),
    )


def _match_ordered_subsequence(
    events: Sequence[ActionEvent],
    rule: CompositionRule,
) -> list[ActionEvent] | None:
    """Find the earliest matching ordered subsequence within `rule.window_seconds`."""
    seq = rule.sequence
    n = len(seq)
    if len(events) < n:
        return None
    for start_idx, first in enumerate(events):
        if first.operation != seq[0]:
            continue
        if rule.resource_prefix and not first.resource.startswith(rule.resource_prefix):
            continue
        cutoff = first.timestamp_utc + timedelta(seconds=rule.window_seconds)
        matched = [first]
        target_pos = 1
        for cand in events[start_idx + 1 :]:
            if cand.timestamp_utc > cutoff:
                break
            if cand.operation == seq[target_pos]:
                if rule.resource_prefix and not cand.resource.startswith(rule.resource_prefix):
                    continue
                matched.append(cand)
                target_pos += 1
                if target_pos == n:
                    return matched
    return None


class CapabilityFlowGraph:
    """Stateful, cloneable graph detecting ordered multi-step capability compositions."""

    def __init__(self, rules: Sequence[CompositionRule] | None = None) -> None:
        self._rules: dict[str, CompositionRule] = {}
        for r in (rules if rules is not None else default_composition_rules()):
            self._rules[r.rule_id] = r
        self._events: list[ActionEvent] = []

    def clone(self) -> CapabilityFlowGraph:
        dup = CapabilityFlowGraph(rules=list(self._rules.values()))
        dup._events = list(self._events)
        return dup

    @property
    def rules(self) -> tuple[CompositionRule, ...]:
        return tuple(self._rules[k] for k in sorted(self._rules))

    @property
    def events(self) -> tuple[ActionEvent, ...]:
        return tuple(self._events)

    def add_or_enforce_rule(self, rule: CompositionRule) -> None:
        """Monotonically add a rule or upgrade an existing rule to `enforced=True`."""
        existing = self._rules.get(rule.rule_id)
        if existing is not None:
            if existing.enforced and not rule.enforced:
                raise ValueError(f"Cannot relax enforced composition rule '{rule.rule_id}'.")
            if existing.sequence != rule.sequence:
                raise ValueError(f"Cannot mutate sequence of existing rule '{rule.rule_id}'.")
            self._rules[rule.rule_id] = existing.model_copy(
                update={
                    "enforced": existing.enforced or rule.enforced,
                    "window_seconds": max(existing.window_seconds, rule.window_seconds),
                }
            )
            return
        self._rules[rule.rule_id] = rule

    def record(self, event: ActionEvent) -> None:
        self._events.append(event)

    def detect_findings(
        self,
        events: Sequence[ActionEvent] | None = None,
        *,
        only_unenforced: bool = False,
    ) -> tuple[CompositionFinding, ...]:
        src = list(self._events) + (list(events) if events is not None else [])
        buckets: dict[tuple[str, str], list[ActionEvent]] = {}
        for ev in src:
            buckets.setdefault((ev.actor_ref, ev.task_id), []).append(ev)

        findings: list[CompositionFinding] = []
        for (actor, task_id), grp in sorted(buckets.items()):
            ordered = sorted(grp, key=lambda e: e.timestamp_utc)
            for rule in self.rules:
                if only_unenforced and rule.enforced:
                    continue
                matched = _match_ordered_subsequence(ordered, rule)
                if matched is not None:
                    findings.append(
                        CompositionFinding(
                            rule_id=rule.rule_id,
                            severity=rule.severity,
                            actor_ref=actor,
                            task_id=task_id,
                            matched_operations=tuple(e.operation for e in matched),
                            matched_event_ids=tuple(e.event_id for e in matched),
                            matched_resources=tuple(e.resource for e in matched),
                            description=rule.description,
                            rule_enforced=rule.enforced,
                        )
                    )
        return tuple(findings)

    def would_complete_enforced_chain(
        self,
        candidate: ActionEvent,
        *,
        history: Sequence[ActionEvent] | None = None,
    ) -> CompositionFinding | None:
        """Return the first enforced composition rule completed by `candidate`, else `None`."""
        prior = [
            e
            for e in (list(self._events) + list(history or ()))
            if e.actor_ref == candidate.actor_ref and e.task_id == candidate.task_id
        ]
        prior.append(candidate)
        ordered = sorted(prior, key=lambda e: e.timestamp_utc)
        for rule in self.rules:
            if not rule.enforced:
                continue
            matched = _match_ordered_subsequence(ordered, rule)
            if matched is not None and matched[-1].event_id == candidate.event_id:
                return CompositionFinding(
                    rule_id=rule.rule_id,
                    severity=rule.severity,
                    actor_ref=candidate.actor_ref,
                    task_id=candidate.task_id,
                    matched_operations=tuple(e.operation for e in matched),
                    matched_event_ids=tuple(e.event_id for e in matched),
                    matched_resources=tuple(e.resource for e in matched),
                    description=rule.description,
                    rule_enforced=True,
                )
        return None


__all__ = [
    "ActionEvent",
    "CapabilityFlowGraph",
    "CompositionFinding",
    "CompositionRule",
    "FindingSeverity",
    "default_composition_rules",
]
