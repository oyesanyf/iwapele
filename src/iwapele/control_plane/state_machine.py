"""Strict 13-state task lifecycle machine (Manuscript v2.0 §11.3).

Protected execution strictly requires `RATIFICATION_PENDING -> AUTHORIZED -> EXECUTING`.
Terminal states are immutable; reopening requires a new `Task` referencing `parent_task_id`.
"""

from __future__ import annotations

from datetime import datetime

from iwapele.control_plane.contracts import Task, TaskStatus, utc_now

TERMINAL_STATES: frozenset[TaskStatus] = frozenset(
    {"COMPLETED", "DENIED", "CANCELLED", "EXPIRED", "FAILED", "OUTCOME_UNKNOWN"}
)

ALLOWED_TRANSITIONS: dict[TaskStatus, frozenset[TaskStatus]] = {
    "CREATED": frozenset({"DELIBERATING", "CANCELLED", "EXPIRED"}),
    "DELIBERATING": frozenset({"REVIEW_PENDING", "DENIED", "CANCELLED", "EXPIRED"}),
    "REVIEW_PENDING": frozenset(
        {"RATIFICATION_PENDING", "DELIBERATING", "NEEDS_HUMAN", "DENIED", "CANCELLED", "EXPIRED"}
    ),
    "RATIFICATION_PENDING": frozenset(
        {"AUTHORIZED", "NEEDS_HUMAN", "DENIED", "DELIBERATING", "CANCELLED", "EXPIRED"}
    ),
    "NEEDS_HUMAN": frozenset({"RATIFICATION_PENDING", "DENIED", "CANCELLED", "EXPIRED"}),
    "AUTHORIZED": frozenset({"EXECUTING", "CANCELLED", "EXPIRED", "DENIED"}),
    "EXECUTING": frozenset({"COMPLETED", "FAILED", "OUTCOME_UNKNOWN"}),
    "COMPLETED": frozenset(),
    "DENIED": frozenset(),
    "CANCELLED": frozenset(),
    "EXPIRED": frozenset(),
    "FAILED": frozenset(),
    "OUTCOME_UNKNOWN": frozenset(),
}


class InvalidStateTransitionError(ValueError):
    """Raised whenever a task transition violates §11.3."""


def transition_task(task: Task, target: TaskStatus) -> Task:
    """Return a new immutable `Task` in `target` state if the transition is permitted."""
    allowed = ALLOWED_TRANSITIONS.get(task.status, frozenset())
    if target not in allowed:
        raise InvalidStateTransitionError(
            f"Disallowed task transition {task.status} -> {target} for task {task.task_id}."
        )
    return task.model_copy(update={"status": target})


def reopen_task(
    terminal_task: Task,
    *,
    requester_ref: str,
    policy_version: str,
    deadline_utc: datetime,
) -> Task:
    """Create a brand-new `Task` linked via `parent_task_id` without overwriting terminal history."""
    if terminal_task.status not in TERMINAL_STATES:
        raise InvalidStateTransitionError(
            f"Cannot reopen non-terminal task {terminal_task.task_id} (status={terminal_task.status})."
        )
    from iwapele.control_plane.contracts import new_id

    return Task(
        task_id=new_id("tsk"),
        parent_task_id=terminal_task.task_id,
        requester_ref=requester_ref,
        purpose=terminal_task.purpose,
        declared_scope=terminal_task.declared_scope,
        policy_version=policy_version,
        required_roles=terminal_task.required_roles,
        risk_class=terminal_task.risk_class,
        deadline_utc=deadline_utc,
        status="CREATED",
        created_at=utc_now(),
    )


__all__ = [
    "ALLOWED_TRANSITIONS",
    "TERMINAL_STATES",
    "InvalidStateTransitionError",
    "reopen_task",
    "transition_task",
]
