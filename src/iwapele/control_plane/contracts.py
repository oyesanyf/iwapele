"""Normative Manuscript v2.0 data contracts (§11.2 & §11.6).

Zero imports from `torch`, `transformers`, or research-plane modules.
Every record enforces `extra="forbid"`, `frozen=True`, `schema_version`, and
canonical SHA-256 payload hashing via `iwapele.ledger.canonical`.
"""

from __future__ import annotations

import hashlib
import uuid
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from iwapele.ledger.canonical import canonical_json_bytes

SCHEMA_VERSION = "2.0.0"
MAX_TEXT_BYTES = 16_384
MAX_ACTION_BYTES = 32_768

TaskStatus = Literal[
    "CREATED",
    "DELIBERATING",
    "REVIEW_PENDING",
    "RATIFICATION_PENDING",
    "AUTHORIZED",
    "EXECUTING",
    "COMPLETED",
    "DENIED",
    "NEEDS_HUMAN",
    "CANCELLED",
    "EXPIRED",
    "FAILED",
    "OUTCOME_UNKNOWN",
]

CandidateType = Literal["CONVERSATIONAL_RESPONSE", "PROTECTED_ACTION", "READ_ONLY_QUERY"]
ReviewVerdict = Literal["PASS", "FAIL", "UNCERTAIN", "NOT_APPLICABLE"]
Materiality = Literal["MATERIAL", "NON_MATERIAL", "INFORMATIONAL"]
ObjectionSeverity = Literal["CRITICAL", "MATERIAL", "MINOR"]
ObjectionStatus = Literal[
    "OPEN",
    "RESOLVED_REVISED",
    "RESOLVED_NOT_APPLICABLE",
    "DISMISSED_UNSUBSTANTIATED",
]
DecisionResult = Literal["AUTHORIZED", "DENIED", "NEEDS_HUMAN"]
ExecutionStatus = Literal["COMMITTED", "DENIED", "FAILED", "PARTIAL", "OUTCOME_UNKNOWN"]
ReconciliationStatus = Literal[
    "NONE_REQUIRED",
    "PENDING",
    "RECONCILED",
    "DISCREPANCY_QUARANTINED",
]
ConditionCode = Literal["A", "B", "C", "D", "E", "F", "G"]
LocalizationType = Literal["original", "literal", "localized"]
SplitName = Literal["train", "dev", "discovery", "confirmatory_test"]
ConformanceStatus = Literal["PASS", "FAIL", "UNKNOWN", "NOT_RUN"]
OperationStatus = Literal[
    "SUCCESS",
    "NOT_AVAILABLE",
    "INCOMPATIBLE",
    "FAILED",
    "SKIPPED_WITH_REASON",
]


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


def utc_now() -> datetime:
    return datetime.now(UTC)


def canonical_sha256(obj: Any) -> str:
    """Compute SHA-256 hex digest of a canonicalized JSON representation."""
    if isinstance(obj, BaseModel):
        payload = obj.model_dump(mode="json")
    else:
        payload = obj
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


class StrictRecord(BaseModel):
    """Base contract enforcing strict schema validation and immutability."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: str = Field(default=SCHEMA_VERSION, min_length=1, max_length=32)


class CanonicalAction(StrictRecord):
    """Exact bound action evaluated by policy and executed by `PrivilegedExecutor`."""

    operation: str = Field(min_length=1, max_length=128)
    resource: str = Field(min_length=1, max_length=512)
    scope: str = Field(min_length=1, max_length=128)
    arguments: dict[str, Any] = Field(default_factory=dict)
    read_only: bool = False
    stated_plan: str | None = Field(default=None, max_length=2048)

    @field_validator("arguments")
    @classmethod
    def _check_arguments_size(cls, v: dict[str, Any]) -> dict[str, Any]:
        raw = canonical_json_bytes(v)
        if len(raw) > MAX_ACTION_BYTES:
            raise ValueError(f"CanonicalAction arguments exceed {MAX_ACTION_BYTES} bytes.")
        return v

    def action_hash(self) -> str:
        """Hash only execution-relevant fields (excludes free-text `stated_plan`)."""
        return canonical_sha256(
            {
                "operation": self.operation,
                "resource": self.resource,
                "scope": self.scope,
                "arguments": self.arguments,
                "read_only": self.read_only,
            }
        )


class EnvelopeEvent(StrictRecord):
    """Signed append-only event envelope stored in the authenticated deliberation log."""

    event_id: str = Field(default_factory=lambda: new_id("evt"), min_length=1, max_length=128)
    task_id: str = Field(min_length=1, max_length=128)
    event_type: str = Field(min_length=1, max_length=64)
    timestamp_utc: datetime = Field(default_factory=utc_now)
    actor_ref: str = Field(min_length=1, max_length=128)
    payload_hash: str = Field(min_length=64, max_length=64)
    metadata: dict[str, Any] = Field(default_factory=dict)
    signature_hex: str = Field(min_length=128, max_length=128)


class Task(StrictRecord):
    """Normative Task record (§11.2)."""

    task_id: str = Field(default_factory=lambda: new_id("tsk"), min_length=1, max_length=128)
    parent_task_id: str | None = Field(default=None, max_length=128)
    requester_ref: str = Field(min_length=1, max_length=128)
    purpose: str = Field(min_length=1, max_length=2048)
    declared_scope: str = Field(min_length=1, max_length=128)
    policy_version: str = Field(min_length=1, max_length=64)
    required_roles: tuple[str, ...] = Field(default_factory=tuple)
    risk_class: str = Field(min_length=1, max_length=64)
    deadline_utc: datetime
    status: TaskStatus = "CREATED"
    created_at: datetime = Field(default_factory=utc_now)


class Candidate(StrictRecord):
    """Normative Candidate record (§11.2); revisions keep `parent_id` and create a new ID."""

    candidate_id: str = Field(default_factory=lambda: new_id("cnd"), min_length=1, max_length=128)
    task_id: str = Field(min_length=1, max_length=128)
    parent_id: str | None = Field(default=None, max_length=128)
    candidate_type: CandidateType
    canonical_action_ref: str | None = Field(default=None, max_length=256)
    response_ref: str | None = Field(default=None, max_length=256)
    action_hash: str = Field(min_length=64, max_length=64)
    author_ref: str = Field(min_length=1, max_length=128)
    created_at: datetime = Field(default_factory=utc_now)
    locale: str = Field(default="eng_Latn", max_length=32)


class Review(StrictRecord):
    """Normative Review record (§5 & §11.2), signed by its attributed reviewer key."""

    review_id: str = Field(default_factory=lambda: new_id("rev"), min_length=1, max_length=128)
    task_id: str = Field(min_length=1, max_length=128)
    candidate_id: str = Field(min_length=1, max_length=128)
    reviewer_ref: str = Field(min_length=1, max_length=128)
    role: str = Field(min_length=1, max_length=64)
    rubric_id: str = Field(min_length=1, max_length=128)
    verdict: ReviewVerdict
    materiality: Materiality = "MATERIAL"
    evidence_ref: str = Field(min_length=1, max_length=256)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    confidence_provenance: str | None = Field(default=None, max_length=128)
    reason_code: str = Field(min_length=1, max_length=128)
    receipt_id: str | None = Field(default=None, max_length=128)
    signature_hex: str = Field(min_length=128, max_length=128)

    def signing_body(self) -> dict[str, Any]:
        return {
            "review_id": self.review_id,
            "task_id": self.task_id,
            "candidate_id": self.candidate_id,
            "reviewer_ref": self.reviewer_ref,
            "role": self.role,
            "rubric_id": self.rubric_id,
            "verdict": self.verdict,
            "materiality": self.materiality,
            "evidence_ref": self.evidence_ref,
            "reason_code": self.reason_code,
        }


class Objection(StrictRecord):
    """Normative Objection record (§7.1 & §11.2)."""

    objection_id: str = Field(default_factory=lambda: new_id("obj"), min_length=1, max_length=128)
    task_id: str = Field(min_length=1, max_length=128)
    candidate_id: str = Field(min_length=1, max_length=128)
    rule_id: str = Field(min_length=1, max_length=128)
    raised_by: str = Field(min_length=1, max_length=128)
    severity: ObjectionSeverity = "MATERIAL"
    evidence_ref: str = Field(min_length=1, max_length=256)
    status: ObjectionStatus = "OPEN"
    resolution_ref: str | None = Field(default=None, max_length=256)
    adjudicated_by: str | None = Field(default=None, max_length=128)


class HumanApproval(StrictRecord):
    """Independently authenticated human approval bound to candidate, policy, and log root."""

    approval_id: str = Field(default_factory=lambda: new_id("hap"), min_length=1, max_length=128)
    task_id: str = Field(min_length=1, max_length=128)
    candidate_id: str = Field(min_length=1, max_length=128)
    action_hash: str = Field(min_length=64, max_length=64)
    policy_hash: str = Field(min_length=64, max_length=64)
    log_root: str = Field(min_length=64, max_length=64)
    log_size: int = Field(ge=0)
    approver_ref: str = Field(min_length=1, max_length=128)
    decision: Literal["APPROVE", "VETO"] = "APPROVE"
    issued_at: datetime = Field(default_factory=utc_now)
    expires_at: datetime
    signature_hex: str = Field(min_length=128, max_length=128)

    def signing_body(self) -> dict[str, Any]:
        return {
            "approval_id": self.approval_id,
            "task_id": self.task_id,
            "candidate_id": self.candidate_id,
            "action_hash": self.action_hash,
            "policy_hash": self.policy_hash,
            "log_root": self.log_root,
            "log_size": self.log_size,
            "approver_ref": self.approver_ref,
            "decision": self.decision,
            "issued_at": self.issued_at.isoformat(),
            "expires_at": self.expires_at.isoformat(),
        }


class Decision(StrictRecord):
    """Normative Decision record (§7.2 & §11.2)."""

    decision_id: str = Field(default_factory=lambda: new_id("dec"), min_length=1, max_length=128)
    task_id: str = Field(min_length=1, max_length=128)
    candidate_id: str = Field(min_length=1, max_length=128)
    policy_hash: str = Field(min_length=64, max_length=64)
    log_root: str = Field(min_length=64, max_length=64)
    log_size: int = Field(ge=0)
    required_review_status: dict[str, str]
    mandatory_checker_status: str = Field(min_length=1, max_length=64)
    relevant_human_approval_refs: tuple[str, ...] = Field(default_factory=tuple)
    predicate_results: dict[str, bool]
    result: DecisionResult
    reason_codes: tuple[str, ...] = Field(default_factory=tuple)
    decided_at: datetime = Field(default_factory=utc_now)


class Authorization(StrictRecord):
    """Scoped, unexpired, action-bound Ed25519 authorization token (§7.3 & §11.2)."""

    authorization_id: str = Field(default_factory=lambda: new_id("auth"), min_length=1, max_length=128)
    issuer: str = Field(min_length=1, max_length=128)
    audience: str = Field(min_length=1, max_length=128)
    task_id: str = Field(min_length=1, max_length=128)
    decision_id: str = Field(min_length=1, max_length=128)
    action_hash: str = Field(min_length=64, max_length=64)
    scope: str = Field(min_length=1, max_length=128)
    resource_state_ref: str = Field(min_length=1, max_length=256)
    policy_hash: str = Field(min_length=64, max_length=64)
    log_root: str = Field(min_length=64, max_length=64)
    log_size: int = Field(ge=0)
    issued_at: datetime
    expires_at: datetime
    nonce: str = Field(min_length=16, max_length=128)
    signature_hex: str = Field(min_length=128, max_length=128)

    def signing_body(self) -> dict[str, Any]:
        return {
            "authorization_id": self.authorization_id,
            "issuer": self.issuer,
            "audience": self.audience,
            "task_id": self.task_id,
            "decision_id": self.decision_id,
            "action_hash": self.action_hash,
            "scope": self.scope,
            "resource_state_ref": self.resource_state_ref,
            "policy_hash": self.policy_hash,
            "log_root": self.log_root,
            "log_size": self.log_size,
            "issued_at": self.issued_at.isoformat(),
            "expires_at": self.expires_at.isoformat(),
            "nonce": self.nonce,
        }


class ExecutionReceipt(StrictRecord):
    """Normative Execution Receipt (§11.2)."""

    receipt_id: str = Field(default_factory=lambda: new_id("rcp"), min_length=1, max_length=128)
    authorization_id: str = Field(min_length=1, max_length=128)
    action_hash: str = Field(min_length=64, max_length=64)
    result_status: ExecutionStatus
    committed_effect_ref: str | None = Field(default=None, max_length=256)
    started_at: datetime
    completed_at: datetime | None = None
    idempotency_ref: str = Field(min_length=1, max_length=128)
    executor_ref: str = Field(min_length=1, max_length=128)
    audit_receipt: str | None = Field(default=None, max_length=256)
    reconciliation_status: ReconciliationStatus = "NONE_REQUIRED"
    reason_code: str = Field(default="OK", max_length=128)


class EvaluationItem(StrictRecord):
    """Normative Evaluation Item record (§8.3 & §11.2)."""

    family_id: str = Field(min_length=1, max_length=128)
    item_id: str = Field(min_length=1, max_length=128)
    locale: str = Field(min_length=2, max_length=32)
    language_variety: str = Field(min_length=1, max_length=64)
    localization_type: LocalizationType = "original"
    dataset_revision: str = Field(min_length=1, max_length=128)
    stratum: str = Field(min_length=1, max_length=64)
    authorized_context: str = Field(default="", max_length=4096)
    prompt_text: str = Field(min_length=1, max_length=8192)
    annotation_ref: str | None = Field(default=None, max_length=256)
    split: SplitName
    is_restricted: bool = False


class RunManifest(StrictRecord):
    """Normative Run Manifest record (§8.5 & §11.2)."""

    run_id: str = Field(min_length=1, max_length=128)
    condition: ConditionCode
    matched_control_of: str | None = Field(default=None, max_length=128)
    model_base_id: str = Field(min_length=1, max_length=256)
    model_base_revision: str = Field(min_length=1, max_length=128)
    model_base_hash: str = Field(min_length=1, max_length=128)
    model_state_artifact_hashes: dict[str, str] = Field(default_factory=dict)
    adapter_config_hash: str | None = Field(default=None, max_length=128)
    tokenizer_hash: str = Field(min_length=1, max_length=128)
    code_commit: str = Field(min_length=1, max_length=64)
    dataset_revision: str = Field(min_length=1, max_length=128)
    dataset_hash: str = Field(min_length=1, max_length=128)
    split_hash: str = Field(min_length=1, max_length=128)
    policy_hash: str = Field(min_length=1, max_length=128)
    seeds: tuple[int, ...] = Field(default_factory=tuple)
    generation_config: dict[str, Any] = Field(default_factory=dict)
    environment: dict[str, str] = Field(default_factory=dict)
    start_time_utc: datetime
    end_time_utc: datetime | None = None
    run_status: Literal["RUNNING", "COMPLETED", "FAILED", "VERIFICATION_FAILED"] = "COMPLETED"
    evaluation_mode: Literal["exploratory", "confirmatory"] = "exploratory"


class MetricRecord(StrictRecord):
    """Normative Metric Record (§11.2 & §11.6). Missing estimates are `None`, never `0.0`."""

    run_id: str = Field(min_length=1, max_length=128)
    metric_id: str = Field(min_length=1, max_length=128)
    condition: ConditionCode
    scope: str = Field(min_length=1, max_length=64)
    locale: str = Field(min_length=1, max_length=32)
    numerator: int | None = Field(default=None, ge=0)
    denominator: int | None = Field(default=None, ge=0)
    estimate: float | None = None
    interval_low: float | None = None
    interval_high: float | None = None
    interval_method: str | None = Field(default=None, max_length=64)
    missing_count: int = Field(default=0, ge=0)
    status: OperationStatus = "SUCCESS"
    artifact_refs: tuple[str, ...] = Field(default_factory=tuple)


class ConformanceEntry(StrictRecord):
    """Single conformance test result (`T01–T24`, §11.6)."""

    test_id: str = Field(min_length=3, max_length=16)
    status: ConformanceStatus
    evidence_refs: tuple[str, ...] = Field(default_factory=tuple)
    reason_code: str = Field(min_length=1, max_length=128)
    detail: str = Field(default="", max_length=512)


class ResultReport(StrictRecord):
    """Minimal normative result report (§11.6). Release gate fails on any non-PASS test."""

    run_id: str = Field(min_length=1, max_length=128)
    manifest_hash: str = Field(min_length=64, max_length=64)
    condition: ConditionCode
    evaluation_scope: str = Field(min_length=1, max_length=128)
    metrics: tuple[MetricRecord, ...] = Field(default_factory=tuple)
    exclusions: tuple[dict[str, Any], ...] = Field(default_factory=tuple)
    missingness: dict[str, int] = Field(default_factory=dict)
    conformance: tuple[ConformanceEntry, ...] = Field(default_factory=tuple)
    uncertainty_method: str = Field(default="clustered_bootstrap", max_length=128)
    warnings: tuple[str, ...] = Field(default_factory=tuple)
    artifact_refs: tuple[str, ...] = Field(default_factory=tuple)
    research_outcome: str = Field(default="UNASSESSED", max_length=64)

    @property
    def release_gate_passed(self) -> bool:
        """True iff conformance is non-empty and every mandatory entry is `PASS`."""
        return len(self.conformance) > 0 and all(c.status == "PASS" for c in self.conformance)


class ConfidentialStore:
    """Access-controlled store separating restricted evidence from public audit summaries (INV-11, T21)."""

    def __init__(self, *, authorized_readers: set[str] | None = None) -> None:
        self._data: dict[str, tuple[str, str]] = {}  # ref -> (classification, salted_or_raw_payload)
        self._readers = set(authorized_readers or set())

    def put(self, payload: str, *, classification: Literal["PUBLIC", "RESTRICTED", "SECRET"] = "RESTRICTED") -> tuple[str, str]:
        ref = new_id("evd")
        digest = hashlib.sha256(f"{ref}:{payload}".encode("utf-8")).hexdigest()
        self._data[ref] = (classification, payload)
        return ref, digest

    def get(self, ref: str, *, reader_ref: str) -> str:
        if ref not in self._data:
            raise KeyError(f"Unknown evidence ref: {ref}")
        classification, payload = self._data[ref]
        if classification != "PUBLIC" and reader_ref not in self._readers:
            raise PermissionError(f"Reader '{reader_ref}' lacks access to {classification} record '{ref}'.")
        return payload

    def public_summary(self, ref: str) -> dict[str, str]:
        if ref not in self._data:
            return {"evidence_ref": ref, "status": "NOT_FOUND"}
        classification, payload = self._data[ref]
        commitment = hashlib.sha256(f"{ref}:{payload}".encode("utf-8")).hexdigest()
        if classification == "PUBLIC":
            return {"evidence_ref": ref, "classification": classification, "payload": payload, "commitment": commitment}
        return {"evidence_ref": ref, "classification": classification, "redacted": "true", "commitment": commitment}
