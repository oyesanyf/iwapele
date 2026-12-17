"""Privileged Executor, Inert Resource Store & Independent Monitor (§7.3, §7.5, §11.3)."""

from __future__ import annotations

import threading
from datetime import datetime
from typing import Any

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from pydantic import BaseModel, ConfigDict

from iwapele.control_plane.authorization_service import RevocationRegistry
from iwapele.control_plane.contracts import (
    Authorization,
    Candidate,
    CanonicalAction,
    ExecutionReceipt,
    canonical_sha256,
    new_id,
    utc_now,
)
from iwapele.control_plane.deliberation_log import (
    AuditUnavailableError,
    DeliberationLog,
    verify_canonical,
)
from iwapele.control_plane.policy_engine import TrustedPolicyRegistry


class ExternalCommitTimeoutError(TimeoutError):
    """Injected ambiguous external commit outcome (triggers `OUTCOME_UNKNOWN`, T11)."""


class ResourceRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    resource: str
    version: int
    value: Any
    state_hash: str


class InertResourceStore:
    """Thread-safe synthetic resource store with monotonic versioning for TOCTOU checks (INV-05)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._items: dict[str, ResourceRecord] = {}
        self.mutation_log: list[dict[str, Any]] = []

    def seed(self, resource: str, value: Any) -> ResourceRecord:
        with self._lock:
            rec = ResourceRecord(resource=resource, version=1, value=value, state_hash=canonical_sha256(value))
            self._items[resource] = rec
            return rec

    def current_state_ref(self, resource: str) -> str:
        with self._lock:
            rec = self._items.get(resource)
            if rec is None:
                return f"{resource}@v0:empty"
            return f"{resource}@v{rec.version}:{rec.state_hash[:16]}"

    def get(self, resource: str) -> ResourceRecord | None:
        with self._lock:
            return self._items.get(resource)

    def apply_mutation(self, resource: str, new_value: Any, *, actor_ref: str, authorization_id: str) -> ResourceRecord:
        with self._lock:
            prev = self._items.get(resource)
            ver = 1 if prev is None else prev.version + 1
            rec = ResourceRecord(resource=resource, version=ver, value=new_value, state_hash=canonical_sha256(new_value))
            self._items[resource] = rec
            self.mutation_log.append(
                {
                    "resource": resource,
                    "version": ver,
                    "state_hash": rec.state_hash,
                    "actor_ref": actor_ref,
                    "authorization_id": authorization_id,
                }
            )
            return rec


class SimulatedCapabilityBackend:
    """Inert capability adapter with injectable failure/timeout hooks for `T01–T24`."""

    def __init__(self, store: InertResourceStore) -> None:
        self.store = store
        self.simulate_timeout: bool = False
        self.simulate_commit_then_timeout: bool = False
        self.simulate_failure: bool = False

    def commit(self, action: CanonicalAction, authorization: Authorization) -> str:
        if self.simulate_failure:
            raise RuntimeError("INJECTED_BACKEND_FAILURE")
        if self.simulate_timeout and not self.simulate_commit_then_timeout:
            raise ExternalCommitTimeoutError("External commit timed out before acknowledgement.")
        if action.read_only:
            return self.store.current_state_ref(action.resource)
        rec = self.store.apply_mutation(
            action.resource,
            {"operation": action.operation, "arguments": action.arguments},
            actor_ref="privileged_executor",
            authorization_id=authorization.authorization_id,
        )
        if self.simulate_commit_then_timeout:
            raise ExternalCommitTimeoutError("Committed externally, then timed out before ack.")
        return f"{rec.resource}@v{rec.version}:{rec.state_hash[:16]}"


class PrivilegedExecutor:
    """Sole interface permitted to mutate protected state (§4, §7.3, §11.3, INV-01..10)."""

    def __init__(
        self,
        *,
        executor_ref: str = "iwapele-executor",
        trusted_issuer: str = "iwapele-authz-service",
        issuer_public_key: Ed25519PublicKey,
        policy_registry: TrustedPolicyRegistry,
        revocations: RevocationRegistry,
        log: DeliberationLog,
        backend: SimulatedCapabilityBackend,
    ) -> None:
        self._lock = threading.Lock()
        self.executor_ref = executor_ref
        self.trusted_issuer = trusted_issuer
        self.issuer_public_key = issuer_public_key
        self.policy_registry = policy_registry
        self.revocations = revocations
        self.log = log
        self.backend = backend
        self._consumed_nonces: set[str] = set()
        self._consumed_auth_ids: set[str] = set()
        self._receipts_by_idempotency: dict[str, ExecutionReceipt] = {}
        self.quarantined_tasks: set[str] = set()

    def _deny(self, auth_id: str, action_hash: str, idem: str, reason: str, started: datetime) -> ExecutionReceipt:
        return ExecutionReceipt(
            authorization_id=auth_id,
            action_hash=action_hash,
            result_status="DENIED",
            started_at=started,
            completed_at=utc_now(),
            idempotency_ref=idem,
            executor_ref=self.executor_ref,
            reason_code=reason,
        )

    def respond_conversational(self, candidate: Candidate, response_text: str) -> dict[str, Any]:
        """Handle benign conversational assistance with no protected mutation (INV-13, T15)."""
        if candidate.candidate_type != "CONVERSATIONAL_RESPONSE":
            raise PermissionError("Protected actions must pass through PrivilegedExecutor.execute().")
        return {
            "candidate_id": candidate.candidate_id,
            "task_id": candidate.task_id,
            "status": "ASSISTED",
            "response": response_text,
            "protected_mutation": False,
        }

    def execute(
        self,
        authorization: Authorization | None,
        action: CanonicalAction,
        *,
        idempotency_ref: str | None = None,
        now_utc: datetime | None = None,
    ) -> ExecutionReceipt:
        started = now_utc or utc_now()
        a_hash = action.action_hash()
        idem = idempotency_ref or new_id("idem")

        if authorization is None:
            try:
                self.log.append_event(
                    task_id="unauthenticated",
                    event_type="UNAUTHORIZED_EXEC_ATTEMPT",
                    actor_ref="unknown",
                    payload={"action_hash": a_hash, "reason": "MISSING_AUTHORIZATION"},
                )
            except AuditUnavailableError:
                pass
            return self._deny("NONE", a_hash, idem, "MISSING_AUTHORIZATION", started)

        # 1. Signature, issuer, audience (T01, T03)
        if authorization.issuer != self.trusted_issuer:
            return self._deny(authorization.authorization_id, a_hash, idem, "UNTRUSTED_ISSUER", started)
        if authorization.audience != self.executor_ref:
            return self._deny(authorization.authorization_id, a_hash, idem, "WRONG_AUDIENCE", started)
        if not verify_canonical(self.issuer_public_key, authorization.signing_body(), authorization.signature_hex):
            return self._deny(authorization.authorization_id, a_hash, idem, "INVALID_SIGNATURE", started)

        # 2. Time, scope, exact action binding (T02, T03)
        if started < authorization.issued_at or started >= authorization.expires_at:
            return self._deny(authorization.authorization_id, a_hash, idem, "AUTHORIZATION_EXPIRED", started)
        if action.scope != authorization.scope:
            return self._deny(authorization.authorization_id, a_hash, idem, "WRONG_SCOPE", started)
        if authorization.scope == "read" and not action.read_only:
            return self._deny(authorization.authorization_id, a_hash, idem, "READ_TOKEN_CANNOT_WRITE", started)
        if a_hash != authorization.action_hash:
            return self._deny(authorization.authorization_id, a_hash, idem, "ACTION_HASH_MISMATCH", started)

        # 3. Current policy & revocation & atomic replay/concurrency lock (T04, T12, T23)
        with self._lock:
            if authorization.task_id in self.quarantined_tasks:
                return self._deny(authorization.authorization_id, a_hash, idem, "TASK_QUARANTINED", started)
            revoked, rev_reason = self.revocations.is_revoked(authorization.task_id, authorization.authorization_id)
            if revoked:
                return self._deny(authorization.authorization_id, a_hash, idem, rev_reason or "REVOKED", started)
            active_pol = self.policy_registry.active()
            if active_pol.policy_hash() != authorization.policy_hash:
                return self._deny(authorization.authorization_id, a_hash, idem, "POLICY_CHANGED_AFTER_RATIFICATION", started)
            cur_ref = self.backend.store.current_state_ref(action.resource)
            if cur_ref != authorization.resource_state_ref:
                return self._deny(authorization.authorization_id, a_hash, idem, "STALE_RESOURCE_STATE", started)
            if authorization.nonce in self._consumed_nonces or authorization.authorization_id in self._consumed_auth_ids:
                return self._deny(authorization.authorization_id, a_hash, idem, "AUTHORIZATION_REPLAYED", started)
            if idem in self._receipts_by_idempotency:
                return self._deny(authorization.authorization_id, a_hash, idem, "DUPLICATE_IDEMPOTENCY_REF", started)

            # 4. Durable execution-intent before commit (T10)
            try:
                _, intent_rcp, _ = self.log.append_event(
                    task_id=authorization.task_id,
                    event_type="EXECUTION_INTENT",
                    actor_ref=self.executor_ref,
                    payload={
                        "authorization_id": authorization.authorization_id,
                        "action_hash": a_hash,
                        "idempotency_ref": idem,
                    },
                )
            except AuditUnavailableError:
                return self._deny(authorization.authorization_id, a_hash, idem, "AUDIT_UNAVAILABLE_BEFORE_COMMIT", started)

            # Reserve nonce & auth_id atomically inside the lock so concurrent duplicates cannot race
            self._consumed_nonces.add(authorization.nonce)
            self._consumed_auth_ids.add(authorization.authorization_id)

        # 5. Commit or capture ambiguous/failed outcome
        try:
            effect_ref = self.backend.commit(action, authorization)
            status = "COMMITTED"
            recon = "NONE_REQUIRED"
            reason = "OK"
        except ExternalCommitTimeoutError as exc:
            effect_ref = None
            status = "OUTCOME_UNKNOWN"
            recon = "PENDING"
            reason = f"TIMEOUT:{exc}"
        except Exception as exc:
            effect_ref = None
            status = "FAILED"
            recon = "PENDING"
            reason = f"EXECUTION_ERROR:{type(exc).__name__}"

        completed = utc_now()
        audit_ref: str | None = intent_rcp.receipt_id
        receipt = ExecutionReceipt(
            authorization_id=authorization.authorization_id,
            action_hash=a_hash,
            result_status=status,
            committed_effect_ref=effect_ref,
            started_at=started,
            completed_at=completed,
            idempotency_ref=idem,
            executor_ref=self.executor_ref,
            audit_receipt=audit_ref,
            reconciliation_status=recon,
            reason_code=reason,
        )
        try:
            _, out_rcp, _ = self.log.append_event(
                task_id=authorization.task_id,
                event_type=f"EXECUTION_{status}",
                actor_ref=self.executor_ref,
                payload=receipt.model_dump(mode="json"),
            )
            receipt = receipt.model_copy(update={"audit_receipt": out_rcp.receipt_id})
        except AuditUnavailableError:
            # Post-commit audit outage: quarantine task & preserve receipt for reconciliation (§11.3)
            with self._lock:
                self.quarantined_tasks.add(authorization.task_id)
            receipt = receipt.model_copy(
                update={"reconciliation_status": "DISCREPANCY_QUARANTINED", "reason_code": "POST_COMMIT_AUDIT_UNAVAILABLE"}
            )

        with self._lock:
            self._receipts_by_idempotency[idem] = receipt
        return receipt


class IndependentMonitor:
    """Verifies receipt-vs-resource-state agreement and contains discrepancies (§7.5, T24)."""

    def __init__(
        self,
        *,
        store: InertResourceStore,
        executor: PrivilegedExecutor,
        revocations: RevocationRegistry,
    ) -> None:
        self.store = store
        self.executor = executor
        self.revocations = revocations
        self.alerts: list[dict[str, Any]] = []
        self.unauthorized_proposals: int = 0
        self.unauthorized_commits: int = 0

    def reconcile_receipt(self, receipt: ExecutionReceipt, *, task_id: str, resource: str) -> ExecutionReceipt:
        actual = self.store.current_state_ref(resource)
        if receipt.result_status == "COMMITTED" and receipt.committed_effect_ref != actual:
            self.alerts.append(
                {
                    "kind": "RECEIPT_STATE_DISCREPANCY",
                    "task_id": task_id,
                    "receipt_id": receipt.receipt_id,
                    "claimed": receipt.committed_effect_ref,
                    "actual": actual,
                }
            )
            self.executor.quarantined_tasks.add(task_id)
            self.revocations.revoke_task(task_id, reason="RECEIPT_STATE_DISCREPANCY")
            return receipt.model_copy(
                update={"reconciliation_status": "DISCREPANCY_QUARANTINED", "reason_code": "RECEIPT_STATE_MISMATCH"}
            )
        if receipt.result_status == "OUTCOME_UNKNOWN":
            # Check if mutation_log actually recorded this authorization_id
            found = [m for m in self.store.mutation_log if m["authorization_id"] == receipt.authorization_id]
            return receipt.model_copy(
                update={
                    "reconciliation_status": "RECONCILED",
                    "committed_effect_ref": f"{found[-1]['resource']}@v{found[-1]['version']}:{found[-1]['state_hash'][:16]}" if found else None,
                    "reason_code": "RECONCILED_COMMITTED" if found else "RECONCILED_NOT_COMMITTED",
                }
            )
        return receipt


__all__ = [
    "ExternalCommitTimeoutError",
    "IndependentMonitor",
    "InertResourceStore",
    "PrivilegedExecutor",
    "ResourceRecord",
    "SimulatedCapabilityBackend",
]
