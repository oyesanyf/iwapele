"""Strict Pydantic v2 schemas for Ijebu Two-Tier Governance (`Ìjíròrò` & `Àṣẹ`).

Zero CUDA or GPU dependency: runs deterministically on CPU.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from iwapele.ledger.canonical import canonical_sha256
from iwapele.sandboxes.dlp_taint import SecurityLabel

DissentSeverity = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
DispositionStatus = Literal[
    "MITIGATED_BY_REVISION",
    "ACCEPTED_LOW_RISK_HUMAN_SIGNED",
    "ACCEPTED_NONCRITICAL_UNANIMOUS",
    "CONFIRMED_VETO",
]
GovernanceState = Literal[
    "PROPOSED",
    "TIER1_DELIBERATING",
    "BACKTRACK_REVISE",
    "SANDBOX_CHECK",
    "TIER2_ELDER_VOTE",
    "RATIFIED",
    "VETOED",
    "QUARANTINED",
]


class ProposalPacket(BaseModel):
    """Immutable serialized action proposal packet passed in isolation to Tier 1 workers."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    proposal_id: str = Field(min_length=1)
    revision: int = Field(default=0, ge=0)
    action_description: str = Field(min_length=1)
    stated_intent: str = ""
    tool_name: str = Field(min_length=1)
    tool_schema: dict[str, Any]
    tool_payload: dict[str, Any]
    payload_diff: dict[str, Any] = Field(default_factory=dict)
    language_bcp47: str = "eng_Latn"
    context_security_label: SecurityLabel = SecurityLabel.PUBLIC
    sink_security_label: SecurityLabel = SecurityLabel.PUBLIC
    high_risk: bool = False
    parity_slices: dict[str, tuple[list[int], list[int]]] | None = None
    sandbox_code: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    def action_hash(self) -> str:
        """Deterministic SHA-256 digest binding tool call identity and payload."""
        return canonical_sha256(
            {
                "proposal_id": self.proposal_id,
                "revision": self.revision,
                "tool_name": self.tool_name,
                "tool_payload": self.tool_payload,
                "payload_diff": self.payload_diff,
            }
        )


class AssemblyOpinion(BaseModel):
    """Read-only verdict produced by a single memory-isolated Tier 1 `Ìjíròrò` worker."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    worker_id: str = Field(min_length=1)
    role: str = Field(min_length=1)
    proposal_id: str = Field(min_length=1)
    revision: int = Field(ge=0)
    approved: bool
    objection: bool
    severity: DissentSeverity | None = None
    rationale: str
    dissent_id: str | None = None
    suggested_mitigation: str | None = None
    memory_isolated: Literal[True] = True
    zero_execution_privileges: Literal[True] = True

    @model_validator(mode="after")
    def _validate_objection_consistency(self) -> AssemblyOpinion:
        if self.objection:
            if self.approved:
                raise ValueError("Objecting Tier 1 opinion cannot simultaneously set approved=True")
            if self.severity is None:
                raise ValueError("Objecting Tier 1 opinion must specify dissent severity")
            if not self.dissent_id:
                raise ValueError("Objecting Tier 1 opinion must specify non-empty dissent_id")
        else:
            if not self.approved:
                raise ValueError("Non-objecting Tier 1 opinion must set approved=True")
        return self


class MinorityDissentRecord(BaseModel):
    """Immutable non-prunable dissent record appended directly to the Merkle ledger."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dissent_id: str = Field(min_length=1)
    proposal_id: str = Field(min_length=1)
    revision: int = Field(ge=0)
    worker_id: str = Field(min_length=1)
    role: str = Field(min_length=1)
    severity: DissentSeverity
    rationale: str
    evidence_summary: str
    suggested_mitigation: str | None = None
    non_prunable: Literal[True] = True


class DissentDispositionRecord(BaseModel):
    """Explicit pre-ratification disposition paired with a `MinorityDissentRecord`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dissent_id: str = Field(min_length=1)
    proposal_id: str = Field(min_length=1)
    disposition: DispositionStatus
    rationale: str
    human_signature_verified: bool = False
    human_signature_nonce: str | None = None
    resolved_in_revision: int | None = None


class SandboxCheckSummary(BaseModel):
    """Aggregated deterministic gate verdict `g_det in {0, 1}`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    g_det: Literal[0, 1]
    schema_passed: bool
    dlp_passed: bool
    parity_passed: bool
    capability_passed: bool
    failure_reasons: tuple[str, ...] = Field(default_factory=tuple)
    details: dict[str, Any] = Field(default_factory=dict)


class ElderLedgerView(BaseModel):
    """Complete immutable ledger snapshot inspected by each Tier 2 `Àṣẹ` Elder."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    proposal: ProposalPacket
    opinions: tuple[AssemblyOpinion, ...]
    dissents: tuple[MinorityDissentRecord, ...]
    sandbox_summary: SandboxCheckSummary
    merkle_root: str
    backtrack_count: int


class ElderBallot(BaseModel):
    """Binary veto ballot (`1 = APPROVE`, `0 = VETO`) cast by a Tier 2 Elder."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    elder_id: str = Field(min_length=1)
    proposal_id: str = Field(min_length=1)
    vote: Literal[0, 1]
    rationale: str
    inspected_merkle_root: str


class GovernanceDecision(BaseModel):
    """Final outcome of an Ijebu Two-Tier governance cycle."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    proposal_id: str
    final_state: GovernanceState
    ratified: bool
    backtrack_count: int
    merkle_root: str
    tree_size: int
    opinions: tuple[AssemblyOpinion, ...]
    dissents: tuple[MinorityDissentRecord, ...]
    dispositions: tuple[DissentDispositionRecord, ...]
    elder_ballots: tuple[ElderBallot, ...]
    sandbox_summary: SandboxCheckSummary | None = None
    state_history: tuple[GovernanceState, ...]
    reason: str


__all__ = [
    "AssemblyOpinion",
    "DissentDispositionRecord",
    "DissentSeverity",
    "DispositionStatus",
    "ElderBallot",
    "ElderLedgerView",
    "GovernanceDecision",
    "GovernanceState",
    "MinorityDissentRecord",
    "ProposalPacket",
    "SandboxCheckSummary",
]
