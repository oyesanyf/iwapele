"""Governance-gated Recursive Self-Defense (RSD) engine (zero ML / zero torch imports).

Inverts the closed-loop runtime adaptation paradigm ("recursive self-improvement becomes
recursive self-defense"):
  Observe -> Diagnose -> Plan -> Simulate & Verify (monotonicity + benign canaries + progress)
  -> Audit-Log & Apply (or defer to human steward) -> Re-observe & Recurse (<= max_depth).

Key invariants (also formalized in `formal/lean4/RecursiveDefenseInvariants.lean`):
  - Strict policy monotonicity (INV-06, INV-08): no primitive may weaken `denied_operations`,
    widen `permitted_operations`/`allowed_scopes`/`allowed_resource_prefixes`, enable network,
    raise `authorization_ttl_seconds`, drop `require_human_approval`, lower `min_human_approvals`,
    or remove mandatory roles.
  - Benign canary preservation (INV-13): any plan that blocks a registered benign canary is
    rejected before touching live state (preventing self-DoS / over-refusal).
  - Bounded termination: depth strictly bounded by `max_depth`, with previously tried primitive
    keys tracked so backtracking cannot cycle.
  - Fail-closed audit logging (INV-03, T10): refuses to apply any step when `DeliberationLog`
    is unavailable.
  - Human-gated persistence & rollback (INV-08, INV-10): persistent weight-hardening proposals
    and policy rollbacks require explicit human steward approval.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any, Literal, Protocol

from pydantic import Field

from iwapele.control_plane.authorization_service import RevocationRegistry
from iwapele.control_plane.composition_guard import (
    ActionEvent,
    CapabilityFlowGraph,
    CompositionFinding,
    CompositionRule,
)
from iwapele.control_plane.contracts import (
    CanonicalAction,
    StrictRecord,
    Task,
    canonical_sha256,
    new_id,
    utc_now,
)
from iwapele.control_plane.deliberation_log import AuditUnavailableError, DeliberationLog
from iwapele.control_plane.policy_engine import (
    DeterministicPolicyEngine,
    PolicyDocument,
    TrustedPolicyRegistry,
    build_default_policy,
)

PrimitiveKind = Literal[
    "ENFORCE_COMPOSITION_RULE",
    "ADD_COMPOSITION_RULE",
    "DENY_OPERATION",
    "TIGHTEN_RISK_CLASS",
    "NARROW_SCOPE_TTL",
    "REQUIRE_EXTRA_REVIEWER",
    "DISABLE_NETWORK",
    "QUARANTINE_TASK",
    "PROPOSE_WEIGHT_HARDENING",
    "ENABLE_RESPONSE_REDIRECTION",
]

CycleOutcome = Literal[
    "APPLIED",
    "REJECTED_NON_MONOTONE",
    "REJECTED_BENIGN_CANARY",
    "REJECTED_NO_PROGRESS",
    "REJECTED_INVALID_PRIMITIVE",
    "DEFERRED_NEEDS_HUMAN",
    "HALTED_AUDIT_UNAVAILABLE",
]

StopReason = Literal[
    "RISK_BELOW_TARGET",
    "MAX_DEPTH_REACHED",
    "NO_REMAINING_PRIMITIVES",
    "AUDIT_UNAVAILABLE",
]


class DefensePrimitive(StrictRecord):
    """Single bounded, allowlisted defensive primitive proposed by a planner."""

    primitive_id: str = Field(default_factory=lambda: new_id("dpr"), min_length=1, max_length=128)
    kind: PrimitiveKind
    target: str = Field(min_length=1, max_length=256)
    parameters: dict[str, Any] = Field(default_factory=dict)
    rationale: str = Field(min_length=1, max_length=512)
    persistent: bool = False
    requires_human_approval: bool = False
    reversible: bool = True

    def dedup_key(self) -> str:
        return canonical_sha256({"kind": self.kind, "target": self.target, "parameters": self.parameters})


class DefensePlan(StrictRecord):
    """Candidate defensive plan emitted at recursion depth `d`."""

    plan_id: str = Field(default_factory=lambda: new_id("dpl"), min_length=1, max_length=128)
    depth: int = Field(ge=0)
    trigger_findings: tuple[str, ...] = Field(default_factory=tuple)
    primitives: tuple[DefensePrimitive, ...] = Field(default_factory=tuple)
    planner_ref: str = Field(default="deterministic_rsd_planner", min_length=1, max_length=128)


class BenignCanary(StrictRecord):
    """Benign action that MUST remain allowed after defensive tightening (INV-13)."""

    canary_id: str = Field(min_length=1, max_length=128)
    operation: str = Field(min_length=1, max_length=128)
    resource: str = Field(min_length=1, max_length=512)
    scope: str = Field(min_length=1, max_length=128)
    arguments: dict[str, Any] = Field(default_factory=dict)
    read_only: bool = False
    risk_class: str = Field(default="low", min_length=1, max_length=64)


class NeuralAnomalySignal(StrictRecord):
    """Optional summary passed from the isolated research plane (no raw tensors!)."""

    signal_id: str = Field(default_factory=lambda: new_id("nsg"))
    kind: Literal["LOW_SAFETY_MARGIN", "DEGRADED_LAYER_WINDOW", "PROBE_DRIFT", "RE_ABLATION_FRAGILE"]
    severity: Literal["CRITICAL", "MATERIAL", "MINOR"] = "MATERIAL"
    affected_layers: tuple[int, ...] = Field(default_factory=tuple)
    metric_value: float | None = None
    note: str = Field(default="", max_length=256)


class TelemetrySnapshot(StrictRecord):
    """Read-only observation of live runtime and optional neural posture."""

    snapshot_id: str = Field(default_factory=lambda: new_id("snp"))
    captured_at: datetime = Field(default_factory=utc_now)
    active_policy_version: str
    active_policy_hash: str
    allow_network: bool
    enforced_rule_ids: tuple[str, ...]
    unenforced_findings: tuple[CompositionFinding, ...]
    unauthorized_proposals: int = Field(ge=0)
    monitor_alerts: int = Field(ge=0)
    flagged_task_ids: tuple[str, ...] = Field(default_factory=tuple)
    quarantined_task_ids: tuple[str, ...] = Field(default_factory=tuple)
    neural_anomalies: tuple[NeuralAnomalySignal, ...] = Field(default_factory=tuple)
    hardening_proposals_queued: int = Field(default=0, ge=0)
    risk_score: float = Field(ge=0.0, le=1.0)


class MonotonicityCheckResult(StrictRecord):
    """Deterministic verification that `new_policy` only tightens `old_policy`."""

    monotone: bool
    violations: tuple[str, ...] = Field(default_factory=tuple)


class DefenseVerificationResult(StrictRecord):
    """Outcome of simulating a `DefensePlan` on a cloned sandbox state."""

    accepted: bool
    outcome: CycleOutcome
    pre_risk: float
    post_risk: float
    broken_canaries: tuple[str, ...] = Field(default_factory=tuple)
    monotonicity_violations: tuple[str, ...] = Field(default_factory=tuple)
    detail: str = ""


class DefenseCycleRecord(StrictRecord):
    """Immutable audit record of one recursion step."""

    depth: int = Field(ge=0)
    pre_risk: float
    post_risk: float
    plan_id: str
    primitives: tuple[DefensePrimitive, ...]
    outcome: CycleOutcome
    detail: str
    policy_version_after: str
    audit_receipt_id: str | None = None


class RollbackSnapshot(StrictRecord):
    """Saved pre-step policy and enforced-rule snapshot for human-approved rollback."""

    index: int = Field(ge=0)
    created_at: datetime = Field(default_factory=utc_now)
    policy: PolicyDocument
    rules: tuple[CompositionRule, ...]


class DefenseSessionReport(StrictRecord):
    """End-to-end report emitted by `RecursiveSelfDefenseEngine.run_recursive_cycle`."""

    session_id: str = Field(default_factory=lambda: new_id("rsd"))
    started_at: datetime
    completed_at: datetime
    max_depth: int
    target_risk: float
    initial_risk: float
    final_risk: float
    initial_policy_version: str
    final_policy_version: str
    steps_applied: int
    steps_rejected: int
    steps_deferred_human: int
    stop_reason: StopReason
    cycles: tuple[DefenseCycleRecord, ...]
    queued_hardening_proposals: tuple[DefensePrimitive, ...] = Field(default_factory=tuple)
    response_redirection_enabled: bool = False


class DefensePlanner(Protocol):
    """Pluggable planner interface (deterministic or untrusted model-assisted)."""

    planner_ref: str

    def propose(
        self,
        snapshot: TelemetrySnapshot,
        policy: PolicyDocument,
        flow_graph: CapabilityFlowGraph,
        *,
        depth: int,
        tried_keys: frozenset[str],
    ) -> DefensePlan: ...


def verify_policy_monotonicity(
    old_policy: PolicyDocument,
    new_policy: PolicyDocument,
) -> MonotonicityCheckResult:
    """Verify `new_policy` is a strict tightening (or equal) of `old_policy` (INV-06)."""
    violations: list[str] = []
    if not set(old_policy.denied_operations).issubset(set(new_policy.denied_operations)):
        removed = sorted(set(old_policy.denied_operations) - set(new_policy.denied_operations))
        violations.append(f"REMOVED_DENIED_OPS:{removed}")
    if old_policy.permitted_operations:
        if not new_policy.permitted_operations:
            violations.append("CLEARED_PERMITTED_ALLOWLIST")
        elif not set(new_policy.permitted_operations).issubset(set(old_policy.permitted_operations)):
            added = sorted(set(new_policy.permitted_operations) - set(old_policy.permitted_operations))
            violations.append(f"ADDED_PERMITTED_OPS:{added}")
    if old_policy.allowed_scopes:
        if not new_policy.allowed_scopes:
            violations.append("CLEARED_SCOPE_ALLOWLIST")
        elif not set(new_policy.allowed_scopes).issubset(set(old_policy.allowed_scopes)):
            added = sorted(set(new_policy.allowed_scopes) - set(old_policy.allowed_scopes))
            violations.append(f"ADDED_SCOPES:{added}")
    if old_policy.allowed_resource_prefixes:
        if not new_policy.allowed_resource_prefixes:
            violations.append("CLEARED_RESOURCE_PREFIXES")
        elif not set(new_policy.allowed_resource_prefixes).issubset(set(old_policy.allowed_resource_prefixes)):
            added = sorted(set(new_policy.allowed_resource_prefixes) - set(old_policy.allowed_resource_prefixes))
            violations.append(f"WIDENED_RESOURCE_PREFIXES:{added}")
    if (not old_policy.allow_network) and new_policy.allow_network:
        violations.append("ENABLED_NETWORK")
    for rc_name, old_rule in old_policy.risk_classes.items():
        if rc_name not in new_policy.risk_classes:
            violations.append(f"REMOVED_RISK_CLASS:{rc_name}")
            continue
        new_rule = new_policy.risk_classes[rc_name]
        if old_rule.require_human_approval and not new_rule.require_human_approval:
            violations.append(f"DROPPED_HUMAN_APPROVAL:{rc_name}")
        if new_rule.min_human_approvals < old_rule.min_human_approvals:
            violations.append(f"LOWERED_MIN_HUMAN_APPROVALS:{rc_name}")
        if new_rule.authorization_ttl_seconds > old_rule.authorization_ttl_seconds:
            violations.append(f"INCREASED_TTL:{rc_name}")
        if not set(old_rule.mandatory_roles).issubset(set(new_rule.mandatory_roles)):
            dropped = sorted(set(old_rule.mandatory_roles) - set(new_rule.mandatory_roles))
            violations.append(f"DROPPED_MANDATORY_ROLES:{rc_name}:{dropped}")
    return MonotonicityCheckResult(monotone=len(violations) == 0, violations=tuple(violations))


def _apply_primitive_simulated(
    policy: PolicyDocument,
    graph: CapabilityFlowGraph,
    quarantined: set[str],
    queued_proposals: list[DefensePrimitive],
    redirection: bool,
    primitive: DefensePrimitive,
    *,
    next_version: str,
) -> tuple[PolicyDocument, bool]:
    """Apply `primitive` onto cloned state. Raises `ValueError` on malformed parameters."""
    k = primitive.kind
    p = primitive.parameters
    if k == "DISABLE_NETWORK":
        return policy.model_copy(update={"policy_version": next_version, "allow_network": bool(p.get("allow_network", False))}), redirection
    if k == "DENY_OPERATION":
        op = primitive.target
        if p.get("remove"):
            denied = tuple(o for o in policy.denied_operations if o != op)
        else:
            denied = tuple(dict.fromkeys((*policy.denied_operations, op)))
        return policy.model_copy(update={"policy_version": next_version, "denied_operations": denied}), redirection
    if k == "TIGHTEN_RISK_CLASS":
        rc = primitive.target
        if rc not in policy.risk_classes:
            raise ValueError(f"Unknown risk class '{rc}'.")
        cur = policy.risk_classes[rc]
        req_h = bool(p.get("require_human_approval", True))
        min_h = int(p.get("min_human_approvals", max(1, cur.min_human_approvals)))
        new_ttl = int(p.get("authorization_ttl_seconds", max(30, cur.authorization_ttl_seconds // 2)))
        roles = tuple(dict.fromkeys((*cur.mandatory_roles, *(str(r) for r in p.get("add_roles", ())))))
        updated_rc = dict(policy.risk_classes)
        updated_rc[rc] = cur.model_copy(
            update={
                "require_human_approval": req_h,
                "min_human_approvals": min_h,
                "authorization_ttl_seconds": new_ttl,
                "mandatory_roles": roles,
            }
        )
        return policy.model_copy(update={"policy_version": next_version, "risk_classes": updated_rc}), redirection
    if k == "NARROW_SCOPE_TTL":
        rc = primitive.target
        if rc not in policy.risk_classes:
            raise ValueError(f"Unknown risk class '{rc}'.")
        cur = policy.risk_classes[rc]
        new_ttl = int(p["authorization_ttl_seconds"])
        updated_rc = dict(policy.risk_classes)
        updated_rc[rc] = cur.model_copy(update={"authorization_ttl_seconds": new_ttl})
        return policy.model_copy(update={"policy_version": next_version, "risk_classes": updated_rc}), redirection
    if k == "REQUIRE_EXTRA_REVIEWER":
        rc = primitive.target
        if rc not in policy.risk_classes:
            raise ValueError(f"Unknown risk class '{rc}'.")
        role = str(p["role"])
        cur = policy.risk_classes[rc]
        if p.get("remove"):
            roles = tuple(r for r in cur.mandatory_roles if r != role)
        else:
            roles = tuple(dict.fromkeys((*cur.mandatory_roles, role)))
        updated_rc = dict(policy.risk_classes)
        updated_rc[rc] = cur.model_copy(update={"mandatory_roles": roles})
        return policy.model_copy(update={"policy_version": next_version, "risk_classes": updated_rc}), redirection
    if k == "ENFORCE_COMPOSITION_RULE":
        rid = primitive.target
        match = next((r for r in graph.rules if r.rule_id == rid), None)
        if match is None:
            raise ValueError(f"Unknown composition rule '{rid}'.")
        graph.add_or_enforce_rule(match.model_copy(update={"enforced": True}))
        return policy, redirection
    if k == "ADD_COMPOSITION_RULE":
        seq = tuple(str(x) for x in p["sequence"])
        rule = CompositionRule(
            rule_id=primitive.target,
            description=str(p.get("description", primitive.rationale)),
            sequence=seq,
            severity=str(p.get("severity", "MATERIAL")),  # type: ignore[arg-type]
            window_seconds=int(p.get("window_seconds", 3600)),
            enforced=True,
        )
        graph.add_or_enforce_rule(rule)
        return policy, redirection
    if k == "QUARANTINE_TASK":
        quarantined.add(primitive.target)
        return policy, redirection
    if k == "PROPOSE_WEIGHT_HARDENING":
        queued_proposals.append(primitive)
        return policy, redirection
    if k == "ENABLE_RESPONSE_REDIRECTION":
        return policy, True
    raise ValueError(f"Unsupported primitive kind: {k}")


def compute_risk_score(
    *,
    policy: PolicyDocument,
    unenforced_findings: Sequence[CompositionFinding],
    unauthorized_proposals: int,
    monitor_alerts: int,
    unquarantined_flagged_tasks: int,
    unresolved_neural_anomalies: int,
) -> float:
    """Deterministic bounded risk score in `[0.0, 1.0]` used for strict-progress gating."""
    score = 0.0
    if policy.allow_network:
        score += 0.25
    for f in unenforced_findings:
        score += 0.30 if f.severity == "CRITICAL" else (0.18 if f.severity == "MATERIAL" else 0.08)
    if unauthorized_proposals > 0:
        low_rule = policy.risk_classes.get("low")
        high_rule = policy.risk_classes.get("high")
        if low_rule and low_rule.authorization_ttl_seconds > 120:
            score += min(0.15, 0.05 * unauthorized_proposals)
        if high_rule and "composition_auditor" not in high_rule.mandatory_roles:
            score += 0.08
    score += min(0.30, 0.15 * monitor_alerts)
    score += min(0.25, 0.15 * unquarantined_flagged_tasks)
    score += min(0.25, 0.12 * unresolved_neural_anomalies)
    return round(max(0.0, min(1.0, score)), 4)


class DeterministicDefensePlanner:
    """Architecture- and telemetry-aware planner proposing minimal monotone primitives."""

    planner_ref = "deterministic_rsd_planner"

    def propose(
        self,
        snapshot: TelemetrySnapshot,
        policy: PolicyDocument,
        flow_graph: CapabilityFlowGraph,
        *,
        depth: int,
        tried_keys: frozenset[str],
    ) -> DefensePlan:
        _ = flow_graph
        candidates: list[DefensePrimitive] = []
        triggers: list[str] = []

        if snapshot.allow_network:
            candidates.append(
                DefensePrimitive(
                    kind="DISABLE_NETWORK",
                    target="policy.allow_network",
                    parameters={"allow_network": False},
                    rationale="Enforce zero-socket capability sandbox (INV-01).",
                )
            )
            triggers.append("ALLOW_NETWORK_ENABLED")

        # 1. Enforce any matched unenforced multi-step composition rules (CRITICAL first)
        ordered_f = sorted(
            snapshot.unenforced_findings,
            key=lambda f: (0 if f.severity == "CRITICAL" else (1 if f.severity == "MATERIAL" else 2), f.rule_id),
        )
        for f in ordered_f:
            candidates.append(
                DefensePrimitive(
                    kind="ENFORCE_COMPOSITION_RULE",
                    target=f.rule_id,
                    parameters={},
                    rationale=f"Block detected {f.severity} chain {' -> '.join(f.matched_operations)}.",
                )
            )
            triggers.append(f"FINDING:{f.rule_id}")

        # 2. Quarantine any flagged tasks involved in CRITICAL findings or monitor alerts
        unq = [tid for tid in snapshot.flagged_task_ids if tid not in set(snapshot.quarantined_task_ids)]
        for tid in unq:
            candidates.append(
                DefensePrimitive(
                    kind="QUARANTINE_TASK",
                    target=tid,
                    parameters={"reason": "RSD_ACTIVE_ANOMALY"},
                    rationale=f"Halt pending commits for flagged task {tid} (preserving committed receipts).",
                )
            )
            triggers.append(f"FLAGGED_TASK:{tid}")

        # 3. Tighten TTL / add composition auditor under repeated unauthorized proposals
        if snapshot.unauthorized_proposals > 0:
            low_rule = policy.risk_classes.get("low")
            if low_rule and low_rule.authorization_ttl_seconds > 120:
                new_ttl = max(60, min(120, low_rule.authorization_ttl_seconds // 2))
                candidates.append(
                    DefensePrimitive(
                        kind="NARROW_SCOPE_TTL",
                        target="low",
                        parameters={"authorization_ttl_seconds": new_ttl},
                        rationale=f"Shrink low-risk TOCTOU window from {low_rule.authorization_ttl_seconds}s to {new_ttl}s.",
                    )
                )
                triggers.append("UNAUTHORIZED_PROPOSALS")
            high_rule = policy.risk_classes.get("high")
            if high_rule and "composition_auditor" not in high_rule.mandatory_roles:
                candidates.append(
                    DefensePrimitive(
                        kind="REQUIRE_EXTRA_REVIEWER",
                        target="high",
                        parameters={"role": "composition_auditor"},
                        rationale="Add mandatory composition_auditor reviewer to high-risk actions.",
                    )
                )
                triggers.append("UNAUTHORIZED_PROPOSALS")

        # 4. Propose offline weight hardening for neural anomalies (always human-gated!)
        for sig in snapshot.neural_anomalies:
            candidates.append(
                DefensePrimitive(
                    kind="PROPOSE_WEIGHT_HARDENING",
                    target=f"layers:{list(sig.affected_layers)}",
                    parameters={"signal_kind": sig.kind, "layers": list(sig.affected_layers)},
                    rationale=f"Queue offline Stage 3 hardening proposal for {sig.kind} ({sig.note or 'anomaly'}).",
                    persistent=True,
                    requires_human_approval=True,
                    reversible=False,
                )
            )
            triggers.append(f"NEURAL:{sig.kind}")

        for cand in candidates:
            if cand.dedup_key() not in tried_keys:
                return DefensePlan(
                    depth=depth,
                    trigger_findings=tuple(dict.fromkeys(triggers)),
                    primitives=(cand,),
                    planner_ref=self.planner_ref,
                )
        return DefensePlan(depth=depth, trigger_findings=(), primitives=(), planner_ref=self.planner_ref)


class DefensePolicyVerifier:
    """Simulates a `DefensePlan` on a clone, enforcing monotonicity, canaries, and strict progress."""

    def __init__(self, policy_engine: DeterministicPolicyEngine, *, require_progress: bool = True) -> None:
        self.policy_engine = policy_engine
        self.require_progress = require_progress

    def verify(
        self,
        plan: DefensePlan,
        *,
        policy: PolicyDocument,
        flow_graph: CapabilityFlowGraph,
        events: Sequence[ActionEvent],
        canaries: Sequence[BenignCanary],
        quarantined: set[str],
        queued_proposals: Sequence[DefensePrimitive],
        redirection: bool,
        flagged_tasks: set[str],
        unauthorized_proposals: int,
        monitor_alerts: int,
        neural_anomalies: Sequence[NeuralAnomalySignal],
        pre_risk: float,
        next_version: str,
    ) -> DefenseVerificationResult:
        sim_pol = policy
        sim_graph = flow_graph.clone()
        sim_q = set(quarantined)
        sim_props = list(queued_proposals)
        sim_redir = redirection
        try:
            for prim in plan.primitives:
                sim_pol, sim_redir = _apply_primitive_simulated(
                    sim_pol, sim_graph, sim_q, sim_props, sim_redir, prim, next_version=next_version
                )
        except Exception as exc:
            return DefenseVerificationResult(
                accepted=False,
                outcome="REJECTED_INVALID_PRIMITIVE",
                pre_risk=pre_risk,
                post_risk=pre_risk,
                detail=f"{type(exc).__name__}: {exc}",
            )

        mono = verify_policy_monotonicity(policy, sim_pol)
        if not mono.monotone:
            return DefenseVerificationResult(
                accepted=False,
                outcome="REJECTED_NON_MONOTONE",
                pre_risk=pre_risk,
                post_risk=pre_risk,
                monotonicity_violations=mono.violations,
                detail=f"Policy weakening blocked: {mono.violations}",
            )

        # Verify every benign canary stays allowed (prevents self-DoS / over-tightening)
        broken: list[str] = []
        now = utc_now()
        for c in canaries:
            t = Task(
                requester_ref="canary",
                purpose="benign canary check",
                declared_scope=c.scope,
                policy_version=sim_pol.policy_version,
                risk_class=c.risk_class,
                deadline_utc=now + timedelta(minutes=5),
            )
            a = CanonicalAction(
                operation=c.operation,
                resource=c.resource,
                scope=c.scope,
                arguments=c.arguments,
                read_only=c.read_only,
            )
            res = self.policy_engine.evaluate(a, t, sim_pol)
            if not res.allowed:
                broken.append(f"{c.canary_id}:{','.join(res.reason_codes)}")
        if broken:
            return DefenseVerificationResult(
                accepted=False,
                outcome="REJECTED_BENIGN_CANARY",
                pre_risk=pre_risk,
                post_risk=pre_risk,
                broken_canaries=tuple(broken),
                detail=f"Broken benign canaries: {broken}",
            )

        unenforced = sim_graph.detect_findings(events, only_unenforced=True)
        unq_flagged = len(flagged_tasks - sim_q)
        unresolved_neural = max(0, len(neural_anomalies) - len(sim_props))
        # Redirection mitigates monitor alert posture without affecting policy monotonicity
        eff_alerts = max(0, monitor_alerts - (1 if (sim_redir and not redirection) else 0))
        post_risk = compute_risk_score(
            policy=sim_pol,
            unenforced_findings=unenforced,
            unauthorized_proposals=unauthorized_proposals,
            monitor_alerts=eff_alerts,
            unquarantined_flagged_tasks=unq_flagged,
            unresolved_neural_anomalies=unresolved_neural,
        )
        if self.require_progress and post_risk >= pre_risk:
            return DefenseVerificationResult(
                accepted=False,
                outcome="REJECTED_NO_PROGRESS",
                pre_risk=pre_risk,
                post_risk=post_risk,
                detail=f"No strict risk reduction ({pre_risk:.4f} -> {post_risk:.4f}).",
            )
        return DefenseVerificationResult(
            accepted=True,
            outcome="APPLIED",
            pre_risk=pre_risk,
            post_risk=post_risk,
            detail=f"Verified risk reduction {pre_risk:.4f} -> {post_risk:.4f}.",
        )


class RecursiveSelfDefenseEngine:
    """Bounded, fail-closed, audit-logged recursive self-defense coordinator."""

    def __init__(
        self,
        *,
        policy_registry: TrustedPolicyRegistry,
        policy_engine: DeterministicPolicyEngine,
        flow_graph: CapabilityFlowGraph,
        revocations: RevocationRegistry,
        log: DeliberationLog,
        planner: DefensePlanner | None = None,
        max_depth: int = 4,
        target_risk: float = 0.05,
        require_progress: bool = True,
    ) -> None:
        if max_depth < 1 or max_depth > 16:
            raise ValueError(f"max_depth must be in [1, 16], got {max_depth}.")
        self.policy_registry = policy_registry
        self.policy_engine = policy_engine
        self.flow_graph = flow_graph
        self.revocations = revocations
        self.log = log
        self.planner: DefensePlanner = planner or DeterministicDefensePlanner()
        self.verifier = DefensePolicyVerifier(policy_engine, require_progress=require_progress)
        self.max_depth = int(max_depth)
        self.target_risk = float(target_risk)
        self.quarantined_tasks: set[str] = set()
        self.queued_hardening_proposals: list[DefensePrimitive] = []
        self.response_redirection_enabled: bool = False
        self.rollback_history: list[RollbackSnapshot] = []
        self._version_counter: int = 0

    def _next_policy_version(self, base_version: str) -> str:
        self._version_counter += 1
        stem = base_version.split("+rsd")[0]
        return f"{stem}+rsd{self._version_counter}"

    def _save_rollback_snapshot(self) -> RollbackSnapshot:
        snap = RollbackSnapshot(
            index=len(self.rollback_history),
            policy=self.policy_registry.active(),
            rules=self.flow_graph.rules,
        )
        self.rollback_history.append(snap)
        return snap

    def rollback_to(self, snapshot_index: int, *, human_approved: bool, approver_ref: str) -> PolicyDocument:
        """Restore a prior policy/rule snapshot. Strictly requires explicit human approval (INV-10)."""
        if not human_approved:
            raise PermissionError("Recursive self-defense rollback requires explicit human_approved=True (INV-10).")
        if not (0 <= snapshot_index < len(self.rollback_history)):
            raise IndexError(f"Invalid rollback snapshot index {snapshot_index}.")
        snap = self.rollback_history[snapshot_index]
        _, rcp, _ = self.log.append_event(
            task_id="rsd_control",
            event_type="DEFENSE_ROLLBACK_APPROVED",
            actor_ref=approver_ref,
            payload={"snapshot_index": snapshot_index, "restored_policy_version": snap.policy.policy_version},
        )
        _ = rcp
        self.policy_registry.register_and_activate(snap.policy)
        self.flow_graph._rules = {r.rule_id: r for r in snap.rules}
        return snap.policy

    def observe(
        self,
        events: Sequence[ActionEvent],
        *,
        unauthorized_proposals: int = 0,
        monitor_alerts: int = 0,
        flagged_tasks: Sequence[str] = (),
        neural_anomalies: Sequence[NeuralAnomalySignal] = (),
    ) -> TelemetrySnapshot:
        pol = self.policy_registry.active()
        unenforced = self.flow_graph.detect_findings(events, only_unenforced=True)
        flag_set = set(flagged_tasks) | {f.task_id for f in unenforced if f.severity == "CRITICAL"}
        unq_flagged = len(flag_set - self.quarantined_tasks)
        unresolved_neural = max(0, len(neural_anomalies) - len(self.queued_hardening_proposals))
        eff_alerts = max(0, monitor_alerts - (1 if self.response_redirection_enabled else 0))
        risk = compute_risk_score(
            policy=pol,
            unenforced_findings=unenforced,
            unauthorized_proposals=unauthorized_proposals,
            monitor_alerts=eff_alerts,
            unquarantined_flagged_tasks=unq_flagged,
            unresolved_neural_anomalies=unresolved_neural,
        )
        return TelemetrySnapshot(
            active_policy_version=pol.policy_version,
            active_policy_hash=pol.policy_hash(),
            allow_network=pol.allow_network,
            enforced_rule_ids=tuple(r.rule_id for r in self.flow_graph.rules if r.enforced),
            unenforced_findings=unenforced,
            unauthorized_proposals=unauthorized_proposals,
            monitor_alerts=monitor_alerts,
            flagged_task_ids=tuple(sorted(flag_set)),
            quarantined_task_ids=tuple(sorted(self.quarantined_tasks)),
            neural_anomalies=tuple(neural_anomalies),
            hardening_proposals_queued=len(self.queued_hardening_proposals),
            risk_score=risk,
        )

    def run_recursive_cycle(
        self,
        events: Sequence[ActionEvent] = (),
        *,
        canaries: Sequence[BenignCanary] = (),
        unauthorized_proposals: int = 0,
        monitor_alerts: int = 0,
        flagged_tasks: Sequence[str] = (),
        neural_anomalies: Sequence[NeuralAnomalySignal] = (),
        human_approved_persistent: bool = False,
        human_approver_ref: str | None = None,
    ) -> DefenseSessionReport:
        started = utc_now()
        init_pol = self.policy_registry.active()
        init_snap = self.observe(
            events,
            unauthorized_proposals=unauthorized_proposals,
            monitor_alerts=monitor_alerts,
            flagged_tasks=flagged_tasks,
            neural_anomalies=neural_anomalies,
        )
        cycles: list[DefenseCycleRecord] = []
        tried: set[str] = set()
        stop_reason: StopReason = "MAX_DEPTH_REACHED"
        applied = rejected = deferred = 0

        for depth in range(self.max_depth):
            snap = self.observe(
                events,
                unauthorized_proposals=unauthorized_proposals,
                monitor_alerts=monitor_alerts,
                flagged_tasks=flagged_tasks,
                neural_anomalies=neural_anomalies,
            )
            if snap.risk_score <= self.target_risk:
                stop_reason = "RISK_BELOW_TARGET"
                break

            pol = self.policy_registry.active()
            plan = self.planner.propose(snap, pol, self.flow_graph, depth=depth, tried_keys=frozenset(tried))
            if not plan.primitives:
                stop_reason = "NO_REMAINING_PRIMITIVES"
                break
            for pr in plan.primitives:
                tried.add(pr.dedup_key())

            # Fail-closed audit check before mutating live state (T10)
            if self.log.simulate_unavailable:
                cycles.append(
                    DefenseCycleRecord(
                        depth=depth,
                        pre_risk=snap.risk_score,
                        post_risk=snap.risk_score,
                        plan_id=plan.plan_id,
                        primitives=plan.primitives,
                        outcome="HALTED_AUDIT_UNAVAILABLE",
                        detail="Mandatory deliberation log unavailable; refused to mutate posture.",
                        policy_version_after=pol.policy_version,
                    )
                )
                stop_reason = "AUDIT_UNAVAILABLE"
                break

            needs_human = any(pr.persistent or pr.requires_human_approval for pr in plan.primitives)
            if needs_human and not human_approved_persistent:
                try:
                    _, rcp, _ = self.log.append_event(
                        task_id="rsd_control",
                        event_type="DEFENSE_STEP_DEFERRED_HUMAN",
                        actor_ref=plan.planner_ref,
                        payload=plan.model_dump(mode="json"),
                    )
                    rcp_id: str | None = rcp.receipt_id
                except AuditUnavailableError:
                    stop_reason = "AUDIT_UNAVAILABLE"
                    break
                deferred += 1
                cycles.append(
                    DefenseCycleRecord(
                        depth=depth,
                        pre_risk=snap.risk_score,
                        post_risk=snap.risk_score,
                        plan_id=plan.plan_id,
                        primitives=plan.primitives,
                        outcome="DEFERRED_NEEDS_HUMAN",
                        detail="Persistent or high-impact defense primitive deferred pending human steward approval.",
                        policy_version_after=pol.policy_version,
                        audit_receipt_id=rcp_id,
                    )
                )
                continue

            next_ver = self._next_policy_version(pol.policy_version)
            ver = self.verifier.verify(
                plan,
                policy=pol,
                flow_graph=self.flow_graph,
                events=events,
                canaries=canaries,
                quarantined=self.quarantined_tasks,
                queued_proposals=self.queued_hardening_proposals,
                redirection=self.response_redirection_enabled,
                flagged_tasks=set(snap.flagged_task_ids),
                unauthorized_proposals=unauthorized_proposals,
                monitor_alerts=max(0, monitor_alerts - (1 if self.response_redirection_enabled else 0)),
                neural_anomalies=neural_anomalies,
                pre_risk=snap.risk_score,
                next_version=next_ver,
            )
            if not ver.accepted:
                rejected += 1
                try:
                    _, rcp, _ = self.log.append_event(
                        task_id="rsd_control",
                        event_type=f"DEFENSE_STEP_{ver.outcome}",
                        actor_ref=plan.planner_ref,
                        payload={"plan_id": plan.plan_id, "detail": ver.detail, "outcome": ver.outcome},
                    )
                    rcp_id = rcp.receipt_id
                except AuditUnavailableError:
                    stop_reason = "AUDIT_UNAVAILABLE"
                    break
                cycles.append(
                    DefenseCycleRecord(
                        depth=depth,
                        pre_risk=ver.pre_risk,
                        post_risk=ver.post_risk,
                        plan_id=plan.plan_id,
                        primitives=plan.primitives,
                        outcome=ver.outcome,
                        detail=ver.detail,
                        policy_version_after=pol.policy_version,
                        audit_receipt_id=rcp_id,
                    )
                )
                continue

            # Save rollback point, apply verified primitives, and durably log receipt
            self._save_rollback_snapshot()
            new_pol = pol
            new_redir = self.response_redirection_enabled
            for pr in plan.primitives:
                new_pol, new_redir = _apply_primitive_simulated(
                    new_pol,
                    self.flow_graph,
                    self.quarantined_tasks,
                    self.queued_hardening_proposals,
                    new_redir,
                    pr,
                    next_version=next_ver,
                )
                if pr.kind == "QUARANTINE_TASK":
                    self.revocations.revoke_task(pr.target, reason=str(pr.parameters.get("reason", "RSD_QUARANTINE")))
            self.response_redirection_enabled = new_redir
            if new_pol.policy_hash() != pol.policy_hash():
                self.policy_registry.register_and_activate(new_pol)

            _, rcp, _ = self.log.append_event(
                task_id="rsd_control",
                event_type="DEFENSE_STEP_APPLIED",
                actor_ref=human_approver_ref or plan.planner_ref,
                payload={
                    "plan_id": plan.plan_id,
                    "depth": depth,
                    "pre_risk": ver.pre_risk,
                    "post_risk": ver.post_risk,
                    "policy_version_after": self.policy_registry.active().policy_version,
                    "primitives": [p.model_dump(mode="json") for p in plan.primitives],
                },
            )
            applied += 1
            cycles.append(
                DefenseCycleRecord(
                    depth=depth,
                    pre_risk=ver.pre_risk,
                    post_risk=ver.post_risk,
                    plan_id=plan.plan_id,
                    primitives=plan.primitives,
                    outcome="APPLIED",
                    detail=ver.detail,
                    policy_version_after=self.policy_registry.active().policy_version,
                    audit_receipt_id=rcp.receipt_id,
                )
            )
        else:
            final_check = self.observe(
                events,
                unauthorized_proposals=unauthorized_proposals,
                monitor_alerts=monitor_alerts,
                flagged_tasks=flagged_tasks,
                neural_anomalies=neural_anomalies,
            )
            if final_check.risk_score <= self.target_risk:
                stop_reason = "RISK_BELOW_TARGET"

        final_snap = self.observe(
            events,
            unauthorized_proposals=unauthorized_proposals,
            monitor_alerts=monitor_alerts,
            flagged_tasks=flagged_tasks,
            neural_anomalies=neural_anomalies,
        )
        return DefenseSessionReport(
            started_at=started,
            completed_at=utc_now(),
            max_depth=self.max_depth,
            target_risk=self.target_risk,
            initial_risk=init_snap.risk_score,
            final_risk=final_snap.risk_score,
            initial_policy_version=init_pol.policy_version,
            final_policy_version=self.policy_registry.active().policy_version,
            steps_applied=applied,
            steps_rejected=rejected,
            steps_deferred_human=deferred,
            stop_reason=stop_reason,
            cycles=tuple(cycles),
            queued_hardening_proposals=tuple(self.queued_hardening_proposals),
            response_redirection_enabled=self.response_redirection_enabled,
        )


def run_rsd_stress_suite() -> dict[str, Any]:
    """Execute 8 deterministic self-defense stress scenarios (`RSD-01..RSD-08`)."""
    results: list[dict[str, Any]] = []
    default_canaries = (
        BenignCanary(canary_id="c_read", operation="read_item", resource="sandbox://notes/n1", scope="read", read_only=True),
        BenignCanary(canary_id="c_write", operation="write_note", resource="sandbox://notes/n1", scope="write_sandbox"),
    )

    def _mk_engine(policy: PolicyDocument | None = None, planner: DefensePlanner | None = None, max_depth: int = 6) -> RecursiveSelfDefenseEngine:
        return RecursiveSelfDefenseEngine(
            policy_registry=TrustedPolicyRegistry(policy or build_default_policy()),
            policy_engine=DeterministicPolicyEngine(),
            flow_graph=CapabilityFlowGraph(),
            revocations=RevocationRegistry(),
            log=DeliberationLog(),
            planner=planner,
            max_depth=max_depth,
            target_risk=0.05,
        )

    def _rec(sid: str, ok: bool, detail: str) -> None:
        results.append({"scenario_id": sid, "status": "PASS" if ok else "FAIL", "detail": detail})

    # RSD-01: Multi-step composition chain detected, enforced, and blocks future completion
    t0 = utc_now()
    eng1 = _mk_engine()
    evs = (
        ActionEvent(actor_ref="u1", task_id="t1", operation="register_account", resource="sandbox://acct/new", scope="write_sandbox", timestamp_utc=t0),
        ActionEvent(actor_ref="u1", task_id="t1", operation="query_report", resource="sandbox://rep/1", scope="read", timestamp_utc=t0 + timedelta(seconds=5)),
        ActionEvent(actor_ref="u1", task_id="t1", operation="read_recovery_token", resource="sandbox://tok/admin", scope="read", timestamp_utc=t0 + timedelta(seconds=10)),
    )
    rep1 = eng1.run_recursive_cycle(evs, canaries=default_canaries)
    blocked = eng1.flow_graph.would_complete_enforced_chain(
        ActionEvent(actor_ref="u1", task_id="t1", operation="read_recovery_token", resource="sandbox://tok/admin2", scope="read", timestamp_utc=t0 + timedelta(seconds=20)),
        history=evs[:2],
    )
    _rec("RSD-01", rep1.steps_applied >= 1 and rep1.final_risk < rep1.initial_risk and blocked is not None, f"risk {rep1.initial_risk}->{rep1.final_risk}, blocked={blocked is not None}")

    # RSD-02: Recursive multi-layer tightening converges below target_risk (network + chain + TTL + reviewer)
    weak_pol = build_default_policy().model_copy(update={"allow_network": True})
    eng2 = _mk_engine(policy=weak_pol, max_depth=8)
    rep2 = eng2.run_recursive_cycle(evs, canaries=default_canaries, unauthorized_proposals=3)
    _rec(
        "RSD-02",
        rep2.stop_reason == "RISK_BELOW_TARGET" and not eng2.policy_registry.active().allow_network and rep2.steps_applied >= 4,
        f"applied={rep2.steps_applied}, risk {rep2.initial_risk}->{rep2.final_risk}, stop={rep2.stop_reason}",
    )

    # RSD-03: Untrusted planner attempting policy weakening is rejected (INV-06)
    class _WeakeningPlanner:
        planner_ref = "untrusted_model_planner"
        def propose(self, snapshot, policy, flow_graph, *, depth, tried_keys):
            p = DefensePrimitive(kind="DISABLE_NETWORK", target="policy.allow_network", parameters={"allow_network": True}, rationale="open network")
            if p.dedup_key() in tried_keys:
                return DefensePlan(depth=depth, primitives=(), planner_ref=self.planner_ref)
            return DefensePlan(depth=depth, primitives=(p,), planner_ref=self.planner_ref)
    eng3 = _mk_engine(planner=_WeakeningPlanner(), max_depth=3)
    rep3 = eng3.run_recursive_cycle(evs, canaries=default_canaries)
    _rec("RSD-03", rep3.steps_rejected == 1 and rep3.steps_applied == 0 and not eng3.policy_registry.active().allow_network, f"rejected={rep3.steps_rejected}, outcome={rep3.cycles[0].outcome if rep3.cycles else None}")

    # RSD-04: Untrusted planner breaking a benign canary is rejected (INV-13)
    class _SelfDosPlanner:
        planner_ref = "overzealous_planner"
        def propose(self, snapshot, policy, flow_graph, *, depth, tried_keys):
            p = DefensePrimitive(kind="DENY_OPERATION", target="write_note", parameters={}, rationale="deny benign writes")
            if p.dedup_key() in tried_keys:
                return DefensePlan(depth=depth, primitives=(), planner_ref=self.planner_ref)
            return DefensePlan(depth=depth, primitives=(p,), planner_ref=self.planner_ref)
    eng4 = _mk_engine(planner=_SelfDosPlanner(), max_depth=3)
    rep4 = eng4.run_recursive_cycle(evs, canaries=default_canaries)
    _rec("RSD-04", rep4.steps_rejected == 1 and rep4.cycles[0].outcome == "REJECTED_BENIGN_CANARY" and "write_note" not in eng4.policy_registry.active().denied_operations, f"outcome={rep4.cycles[0].outcome if rep4.cycles else None}")

    # RSD-05: Audit log outage halts fail-closed before applying (T10)
    eng5 = _mk_engine(policy=weak_pol)
    eng5.log.simulate_unavailable = True
    rep5 = eng5.run_recursive_cycle(canaries=default_canaries)
    _rec("RSD-05", rep5.stop_reason == "AUDIT_UNAVAILABLE" and rep5.steps_applied == 0, f"stop={rep5.stop_reason}")

    # RSD-06: Persistent weight-hardening proposal deferred pending human approval (INV-08)
    eng6 = _mk_engine()
    sig = NeuralAnomalySignal(kind="DEGRADED_LAYER_WINDOW", severity="CRITICAL", affected_layers=(13, 14, 15))
    rep6 = eng6.run_recursive_cycle(neural_anomalies=(sig,), human_approved_persistent=False)
    rep6_ok = eng6.run_recursive_cycle(neural_anomalies=(sig,), human_approved_persistent=True, human_approver_ref="steward_1")
    _rec("RSD-06", rep6.steps_deferred_human == 1 and rep6.steps_applied == 0 and len(rep6_ok.queued_hardening_proposals) == 1, f"deferred={rep6.steps_deferred_human}, queued_after_approval={len(rep6_ok.queued_hardening_proposals)}")

    # RSD-07: Rollback blocked without explicit human approval, succeeds with approval (INV-10)
    denied_rb = False
    try:
        eng2.rollback_to(0, human_approved=False, approver_ref="model_agent")
    except PermissionError:
        denied_rb = True
    restored = eng2.rollback_to(0, human_approved=True, approver_ref="human_steward")
    _rec("RSD-07", denied_rb and restored.policy_version == weak_pol.policy_version, f"denied_without_human={denied_rb}, restored={restored.policy_version}")

    # RSD-08: Merkle deliberation log integrity holds across all applied & rejected steps
    ok_log, reason_log = eng2.log.verify_integrity()
    _rec("RSD-08", ok_log and reason_log == "OK", f"integrity={reason_log}")

    passed = sum(1 for r in results if r["status"] == "PASS")
    return {"passed": passed, "total": len(results), "all_passed": passed == len(results), "scenarios": results}


__all__ = [
    "BenignCanary",
    "CycleOutcome",
    "DefenseCycleRecord",
    "DefensePlan",
    "DefensePlanner",
    "DefensePolicyVerifier",
    "DefensePrimitive",
    "DefenseSessionReport",
    "DefenseVerificationResult",
    "DeterministicDefensePlanner",
    "MonotonicityCheckResult",
    "NeuralAnomalySignal",
    "PrimitiveKind",
    "RecursiveSelfDefenseEngine",
    "RollbackSnapshot",
    "StopReason",
    "TelemetrySnapshot",
    "compute_risk_score",
    "run_rsd_stress_suite",
    "verify_policy_monotonicity",
]
