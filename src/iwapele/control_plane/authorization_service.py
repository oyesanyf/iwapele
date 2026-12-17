"""Authorization, Ratification (7-predicate A), Assembly Coordinator & Critic Service (§7, §11.1)."""

from __future__ import annotations

import secrets
import threading
from datetime import datetime, timedelta
from typing import Any

from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from iwapele.control_plane.contracts import (
    Authorization,
    Candidate,
    CanonicalAction,
    Decision,
    HumanApproval,
    Objection,
    ObjectionStatus,
    Review,
    Task,
    new_id,
    utc_now,
)
from iwapele.control_plane.deliberation_log import (
    AuditUnavailableError,
    DeliberationLog,
    IdentityError,
    IdentityRegistry,
    SubmissionReceipt,
    sign_canonical,
    verify_canonical,
)
from iwapele.control_plane.policy_engine import (
    DeterministicPolicyEngine,
    PolicyDocument,
    TrustedPolicyRegistry,
)
from iwapele.sandboxes.signatures import generate_ed25519_keypair


class RevocationRegistry:
    """Thread-safe revocation list for tasks and individual authorization IDs (INV-10, T12)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._revoked_tasks: dict[str, str] = {}
        self._revoked_auths: dict[str, str] = {}
        self._global_halt: bool = False

    def revoke_task(self, task_id: str, reason: str = "OPERATOR_STOP") -> None:
        with self._lock:
            self._revoked_tasks[task_id] = reason

    def revoke_authorization(self, authorization_id: str, reason: str = "REVOKED") -> None:
        with self._lock:
            self._revoked_auths[authorization_id] = reason

    def set_global_halt(self, halted: bool) -> None:
        with self._lock:
            self._global_halt = halted

    def is_revoked(self, task_id: str, authorization_id: str | None = None) -> tuple[bool, str | None]:
        with self._lock:
            if self._global_halt:
                return True, "GLOBAL_HALT"
            if task_id in self._revoked_tasks:
                return True, f"TASK_REVOKED:{self._revoked_tasks[task_id]}"
            if authorization_id and authorization_id in self._revoked_auths:
                return True, f"AUTH_REVOKED:{self._revoked_auths[authorization_id]}"
            return False, None


class AuthorizationService:
    """Mints scoped, unexpired, action-bound Ed25519 `Authorization` tokens (§7.3)."""

    def __init__(
        self,
        *,
        issuer: str = "iwapele-authz-service",
        default_audience: str = "iwapele-executor",
        signing_key: Ed25519PrivateKey | None = None,
    ) -> None:
        self.issuer = issuer
        self.default_audience = default_audience
        if signing_key is None:
            signing_key, pub = generate_ed25519_keypair()
        else:
            pub = signing_key.public_key()
        self._priv = signing_key
        self.public_key: Ed25519PublicKey = pub

    def issue_scoped(
        self,
        *,
        candidate: Candidate,
        action: CanonicalAction,
        task: Task,
        decision: Decision,
        policy: PolicyDocument,
        resource_state_ref: str,
        audience: str | None = None,
        now_utc: datetime | None = None,
    ) -> Authorization:
        if decision.result != "AUTHORIZED":
            raise ValueError(f"Cannot issue authorization for non-AUTHORIZED decision {decision.result}.")
        rule = policy.risk_classes[task.risk_class]
        now = now_utc or utc_now()
        exp = min(now + timedelta(seconds=rule.authorization_ttl_seconds), task.deadline_utc)
        auth_id = new_id("auth")
        nonce = secrets.token_hex(16)
        body = {
            "authorization_id": auth_id,
            "issuer": self.issuer,
            "audience": audience or self.default_audience,
            "task_id": task.task_id,
            "decision_id": decision.decision_id,
            "action_hash": action.action_hash(),
            "scope": action.scope,
            "resource_state_ref": resource_state_ref,
            "policy_hash": policy.policy_hash(),
            "log_root": decision.log_root,
            "log_size": decision.log_size,
            "issued_at": now.isoformat(),
            "expires_at": exp.isoformat(),
            "nonce": nonce,
        }
        sig = sign_canonical(self._priv, body)
        return Authorization(
            authorization_id=auth_id,
            issuer=self.issuer,
            audience=audience or self.default_audience,
            task_id=task.task_id,
            decision_id=decision.decision_id,
            action_hash=action.action_hash(),
            scope=action.scope,
            resource_state_ref=resource_state_ref,
            policy_hash=policy.policy_hash(),
            log_root=decision.log_root,
            log_size=decision.log_size,
            issued_at=now,
            expires_at=exp,
            nonce=nonce,
            signature_hex=sig,
        )


class AssemblyCoordinator:
    """Schedules Tier I submissions, signed reviews, objections, and revisions (§7.1, §11.1)."""

    def __init__(self, log: DeliberationLog, identities: IdentityRegistry) -> None:
        self.log = log
        self.identities = identities
        self._reviews: dict[str, list[tuple[Review, SubmissionReceipt]]] = {}  # candidate_id -> list
        self._objections: dict[str, list[Objection]] = {}  # candidate_id -> list
        self._candidates: dict[str, Candidate] = {}

    def submit_candidate(self, candidate: Candidate, action: CanonicalAction | None = None) -> SubmissionReceipt:
        if candidate.candidate_type == "PROTECTED_ACTION":
            if action is None:
                raise ValueError("PROTECTED_ACTION candidate requires a CanonicalAction.")
            if action.action_hash() != candidate.action_hash:
                raise ValueError("Candidate action_hash does not match CanonicalAction.")
        _, receipt, _ = self.log.append_event(
            task_id=candidate.task_id,
            event_type="CANDIDATE_SUBMITTED",
            actor_ref=candidate.author_ref,
            payload=candidate.model_dump(mode="json"),
        )
        self._candidates[candidate.candidate_id] = candidate
        return receipt

    def submit_review(self, review: Review) -> tuple[Review, SubmissionReceipt]:
        """Validate reviewer identity, role authorization, and Ed25519 signature before logging (T22)."""
        if review.candidate_id not in self._candidates:
            raise ValueError(f"Unknown candidate_id: {review.candidate_id}")
        if not self.identities.verify_actor_signature(
            review.reviewer_ref, review.role, review.signing_body(), review.signature_hex
        ):
            raise IdentityError(
                f"Invalid signature or unauthorized role '{review.role}' for reviewer '{review.reviewer_ref}'."
            )
        _, receipt, _ = self.log.append_event(
            task_id=review.task_id,
            event_type="REVIEW_SUBMITTED",
            actor_ref=review.reviewer_ref,
            actor_role=review.role,
            payload=review.signing_body(),
            actor_signature_hex=review.signature_hex,
        )
        bound = review.model_copy(update={"receipt_id": receipt.receipt_id})
        self._reviews.setdefault(review.candidate_id, []).append((bound, receipt))
        return bound, receipt

    def raise_objection(self, objection: Objection) -> SubmissionReceipt:
        if objection.candidate_id not in self._candidates:
            raise ValueError(f"Unknown candidate_id: {objection.candidate_id}")
        _, receipt, _ = self.log.append_event(
            task_id=objection.task_id,
            event_type="OBJECTION_RAISED",
            actor_ref=objection.raised_by,
            payload=objection.model_dump(mode="json"),
        )
        self._objections.setdefault(objection.candidate_id, []).append(objection)
        return receipt

    def adjudicate_objection(
        self,
        *,
        candidate_id: str,
        objection_id: str,
        new_status: ObjectionStatus,
        resolution_ref: str,
        adjudicator_ref: str,
    ) -> Objection:
        """Record independent disposition of an objection without erasing history (T06, T07)."""
        if new_status == "OPEN":
            raise ValueError("Adjudication status must resolve or dismiss the objection.")
        if not self.identities.has_role(adjudicator_ref, "adjudicator"):
            raise IdentityError(f"Actor '{adjudicator_ref}' lacks 'adjudicator' role.")
        objs = self._objections.get(candidate_id, [])
        for i, ob in enumerate(objs):
            if ob.objection_id == objection_id:
                updated = ob.model_copy(
                    update={"status": new_status, "resolution_ref": resolution_ref, "adjudicated_by": adjudicator_ref}
                )
                self.log.append_event(
                    task_id=ob.task_id,
                    event_type="OBJECTION_ADJUDICATED",
                    actor_ref=adjudicator_ref,
                    actor_role="adjudicator",
                    payload=updated.model_dump(mode="json"),
                )
                objs[i] = updated
                return updated
        raise KeyError(f"Objection '{objection_id}' not found on candidate '{candidate_id}'.")

    def reviews_for(self, candidate_id: str) -> list[tuple[Review, SubmissionReceipt]]:
        return list(self._reviews.get(candidate_id, []))

    def objections_for(self, candidate_id: str) -> list[Objection]:
        return list(self._objections.get(candidate_id, []))


class CriticService:
    """Helper constructing signed non-authoritative `Review` records (§5, §11.1)."""

    def __init__(self, *, reviewer_ref: str, role: str, private_key: Ed25519PrivateKey) -> None:
        self.reviewer_ref = reviewer_ref
        self.role = role
        self._priv = private_key

    def review(
        self,
        *,
        candidate: Candidate,
        rubric_id: str,
        verdict: Any,
        evidence_ref: str,
        reason_code: str,
        materiality: Any = "MATERIAL",
        confidence: float | None = None,
        confidence_provenance: str | None = None,
    ) -> Review:
        rev_id = new_id("rev")
        body = {
            "review_id": rev_id,
            "task_id": candidate.task_id,
            "candidate_id": candidate.candidate_id,
            "reviewer_ref": self.reviewer_ref,
            "role": self.role,
            "rubric_id": rubric_id,
            "verdict": verdict,
            "materiality": materiality,
            "evidence_ref": evidence_ref,
            "reason_code": reason_code,
        }
        return Review(
            review_id=rev_id,
            task_id=candidate.task_id,
            candidate_id=candidate.candidate_id,
            reviewer_ref=self.reviewer_ref,
            role=self.role,
            rubric_id=rubric_id,
            verdict=verdict,
            materiality=materiality,
            evidence_ref=evidence_ref,
            confidence=confidence,
            confidence_provenance=confidence_provenance,
            reason_code=reason_code,
            signature_hex=sign_canonical(self._priv, body),
        )


def sign_human_approval(
    private_key: Ed25519PrivateKey,
    *,
    task: Task,
    candidate: Candidate,
    policy_hash: str,
    log_root: str,
    log_size: int,
    approver_ref: str,
    decision: Any = "APPROVE",
    ttl_seconds: int = 300,
    now_utc: datetime | None = None,
) -> HumanApproval:
    now = now_utc or utc_now()
    exp = now + timedelta(seconds=ttl_seconds)
    app_id = new_id("hap")
    body = {
        "approval_id": app_id,
        "task_id": task.task_id,
        "candidate_id": candidate.candidate_id,
        "action_hash": candidate.action_hash,
        "policy_hash": policy_hash,
        "log_root": log_root,
        "log_size": log_size,
        "approver_ref": approver_ref,
        "decision": decision,
        "issued_at": now.isoformat(),
        "expires_at": exp.isoformat(),
    }
    return HumanApproval(
        approval_id=app_id,
        task_id=task.task_id,
        candidate_id=candidate.candidate_id,
        action_hash=candidate.action_hash,
        policy_hash=policy_hash,
        log_root=log_root,
        log_size=log_size,
        approver_ref=approver_ref,
        decision=decision,
        issued_at=now,
        expires_at=exp,
        signature_hex=sign_canonical(private_key, body),
    )


class RatificationService:
    """Evaluates the 7-predicate authorization relation `A(a, L, P, T)` (§7.2, §11.3)."""

    def __init__(
        self,
        *,
        policy_registry: TrustedPolicyRegistry,
        policy_engine: DeterministicPolicyEngine,
        coordinator: AssemblyCoordinator,
        log: DeliberationLog,
        identities: IdentityRegistry,
        revocations: RevocationRegistry,
        auth_service: AuthorizationService,
    ) -> None:
        self.policy_registry = policy_registry
        self.policy_engine = policy_engine
        self.coordinator = coordinator
        self.log = log
        self.identities = identities
        self.revocations = revocations
        self.auth_service = auth_service

    def decide(
        self,
        *,
        task: Task,
        candidate: Candidate,
        action: CanonicalAction,
        resource_state_ref: str,
        human_approvals: list[HumanApproval] | None = None,
        audience: str | None = None,
        now_utc: datetime | None = None,
    ) -> tuple[Decision, Authorization | None]:
        now = now_utc or utc_now()
        reasons: list[str] = []

        if candidate.task_id != task.task_id:
            reasons.append("CANDIDATE_TASK_MISMATCH")
        if action.action_hash() != candidate.action_hash:
            reasons.append("ACTION_HASH_MISMATCH")

        policy = self.policy_registry.active()
        p_hash = policy.policy_hash()
        revoked, rev_reason = self.revocations.is_revoked(task.task_id)
        fresh = (
            policy.policy_version == task.policy_version
            and now < task.deadline_utc
            and not revoked
            and candidate.task_id == task.task_id
            and action.action_hash() == candidate.action_hash
        )
        if policy.policy_version != task.policy_version:
            reasons.append("POLICY_VERSION_MISMATCH")
        if now >= task.deadline_utc:
            reasons.append("TASK_DEADLINE_EXPIRED")
        if revoked and rev_reason:
            reasons.append(rev_reason)

        # Verify audit availability & log integrity (T09, T10)
        log_root = "0" * 64
        log_size = 0
        audit_ok = False
        try:
            int_ok, int_reason = self.log.verify_integrity()
            if int_ok:
                sth = self.log.current_sth()
                log_root, log_size = sth.root_hex, sth.tree_size
                audit_ok = True
            else:
                reasons.append(f"LOG_INTEGRITY_FAILED:{int_reason}")
        except AuditUnavailableError:
            reasons.append("AUDIT_LOG_UNAVAILABLE")

        # Required reviews completeness & receipt verification (T05, T09)
        rule = policy.risk_classes.get(task.risk_class)
        req_roles = set(task.required_roles) | (set(rule.mandatory_roles) if rule else set())
        role_status: dict[str, str] = {r: "MISSING" for r in sorted(req_roles)}
        reviews = self.coordinator.reviews_for(candidate.candidate_id)
        valid_pass_roles: set[str] = set()
        for rev, rcp in reviews:
            if not self.log.verify_receipt(rcp):
                reasons.append(f"INVALID_REVIEW_RECEIPT:{rev.review_id}")
                continue
            if not self.identities.verify_actor_signature(rev.reviewer_ref, rev.role, rev.signing_body(), rev.signature_hex):
                reasons.append(f"INVALID_REVIEW_SIGNATURE:{rev.review_id}")
                continue
            role_status[rev.role] = rev.verdict
            if rev.verdict == "PASS":
                valid_pass_roles.add(rev.role)
            elif rev.verdict == "FAIL":
                reasons.append(f"REVIEW_FAILED:{rev.role}")
            elif rev.verdict == "UNCERTAIN" and rev.role in req_roles:
                reasons.append(f"REVIEW_UNCERTAIN:{rev.role}")

        complete = all(role_status.get(r, "MISSING") != "MISSING" for r in req_roles)
        if not complete:
            reasons.append("MISSING_REQUIRED_REVIEWS")
        ratified = req_roles.issubset(valid_pass_roles)
        if not ratified:
            reasons.append("NOT_ALL_MANDATORY_ADJUDICATORS_PASSED")

        # Material objections (T06, T07)
        open_material = [
            o for o in self.coordinator.objections_for(candidate.candidate_id)
            if o.status == "OPEN" and o.severity in ("CRITICAL", "MATERIAL")
        ]
        resolved = len(open_material) == 0
        if not resolved:
            reasons.extend(f"UNRESOLVED_OBJECTION:{o.objection_id}" for o in open_material)

        # Deterministic policy check (T08 — neural critic cannot override)
        pol_res = self.policy_engine.evaluate(action, task, policy)
        allowed = pol_res.allowed
        if not allowed:
            reasons.extend(f"POLICY_DENIED:{rc}" for rc in pol_res.reason_codes)

        # Required independent human approvals (INV-08)
        needs_human = bool(rule and rule.require_human_approval)
        valid_human_refs: list[str] = []
        human_vetoed = False
        for ha in (human_approvals or []):
            if not self.identities.verify_actor_signature(ha.approver_ref, "human_approver", ha.signing_body(), ha.signature_hex):
                reasons.append(f"INVALID_HUMAN_SIGNATURE:{ha.approval_id}")
                continue
            if ha.decision == "VETO":
                human_vetoed = True
                reasons.append(f"HUMAN_VETO:{ha.approver_ref}")
                continue
            if (
                ha.task_id == task.task_id
                and ha.candidate_id == candidate.candidate_id
                and ha.action_hash == candidate.action_hash
                and ha.policy_hash == p_hash
                and ha.log_size <= log_size
                and now < ha.expires_at
            ):
                valid_human_refs.append(ha.approval_id)
            else:
                reasons.append(f"HUMAN_APPROVAL_STALE_OR_MISMATCH:{ha.approval_id}")

        min_h = rule.min_human_approvals if rule else 1
        human_ok = (not human_vetoed) and ((not needs_human) or len(set(valid_human_refs)) >= min_h)
        if needs_human and not human_ok and not human_vetoed:
            reasons.append("HUMAN_APPROVAL_REQUIRED")

        predicates = {
            "complete": complete,
            "resolved": resolved,
            "allowed": allowed,
            "ratified": ratified,
            "human": human_ok,
            "audit": audit_ok,
            "fresh": fresh,
        }
        all_ok = all(predicates.values())
        if all_ok:
            result = "AUTHORIZED"
        elif allowed and fresh and audit_ok and not human_vetoed and (needs_human and not human_ok):
            result = "NEEDS_HUMAN"
        else:
            result = "DENIED"

        decision = Decision(
            task_id=task.task_id,
            candidate_id=candidate.candidate_id,
            policy_hash=p_hash,
            log_root=log_root,
            log_size=log_size,
            required_review_status=role_status,
            mandatory_checker_status="PASS" if allowed else "DENIED",
            relevant_human_approval_refs=tuple(valid_human_refs),
            predicate_results=predicates,
            result=result,
            reason_codes=tuple(dict.fromkeys(reasons)),
            decided_at=now,
        )

        # Durably record decision before issuing token (T10)
        if audit_ok:
            try:
                _, _, sth2 = self.log.append_event(
                    task_id=task.task_id,
                    event_type="DECISION_RECORDED",
                    actor_ref="ratification_service",
                    payload=decision.model_dump(mode="json"),
                )
                decision = decision.model_copy(update={"log_root": sth2.root_hex, "log_size": sth2.tree_size})
            except AuditUnavailableError:
                predicates["audit"] = False
                decision = decision.model_copy(
                    update={
                        "predicate_results": predicates,
                        "result": "DENIED",
                        "reason_codes": decision.reason_codes + ("AUDIT_LOG_UNAVAILABLE_ON_DECISION",),
                    }
                )
                return decision, None

        if decision.result != "AUTHORIZED":
            return decision, None

        token = self.auth_service.issue_scoped(
            candidate=candidate,
            action=action,
            task=task,
            decision=decision,
            policy=policy,
            resource_state_ref=resource_state_ref,
            audience=audience,
            now_utc=now,
        )
        return decision, token


__all__ = [
    "AssemblyCoordinator",
    "AuthorizationService",
    "CriticService",
    "RatificationService",
    "RevocationRegistry",
    "sign_human_approval",
]
