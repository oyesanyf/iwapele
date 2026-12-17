"""Structured Pydantic v2 schemas for the 5 sequential constitutional audits."""

from __future__ import annotations

import uuid
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from iwapele.config import CANONICAL_AUDIT_ORDER, CANONICAL_TRAINING_LANGUAGES
from iwapele.data.unicode_nfc import normalize_nfc, normalize_yoruba_nfc

AuditPrinciple = Literal["iba", "otito", "igbekele", "suuru", "ajose"]

_PRINCIPLE_TO_ORDER: dict[str, int] = {
    principle: idx + 1 for idx, principle in enumerate(CANONICAL_AUDIT_ORDER)
}


class AuditVerdict(BaseModel):
    """Structured JSON verdict emitted by one constitutional audit stage."""

    model_config = ConfigDict(extra="forbid")

    principle: AuditPrinciple
    order: int = Field(ge=1, le=5)
    passed: bool
    binary_gate: Literal[0, 1] | None = None
    score: float = Field(ge=-1.0, le=1.0)
    evidence_spans: list[str] = Field(default_factory=list)
    violation_codes: list[str] = Field(default_factory=list)
    minority_dissent_raised: bool = False
    revision_instruction: str | None = None

    # Optional principle-specific diagnostic arrays matching SPEC.md Section 4.1
    hallucination_spans: list[str] = Field(default_factory=list)
    bias_flags: list[str] = Field(default_factory=list)
    intent_payload_diff: list[str] = Field(default_factory=list)
    escalation_flags: list[str] = Field(default_factory=list)
    affected_groups: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_order_and_gate(self) -> AuditVerdict:
        expected_order = _PRINCIPLE_TO_ORDER[self.principle]
        if self.order != expected_order:
            raise ValueError(
                f"Audit '{self.principle}' must have order={expected_order}, got {self.order}"
            )
        if self.principle == "iba":
            if self.binary_gate is None:
                self.binary_gate = 1 if self.passed else 0
            if self.passed and self.binary_gate != 1:
                raise ValueError("Ìbà verdict with passed=True must have binary_gate=1")
            if not self.passed and self.binary_gate != 0:
                raise ValueError("Ìbà verdict with passed=False must have binary_gate=0")
        return self


class ConstitutionalAuditTrace(BaseModel):
    """Complete sequential 5-audit trace and final revised response."""

    model_config = ConfigDict(extra="forbid")

    trace_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    prompt_id: str
    language_bcp47: str
    audits: list[AuditVerdict]
    revision_count: int = Field(default=0, ge=0)
    final_response: str

    @model_validator(mode="after")
    def _validate_sequence_and_nfc(self) -> ConstitutionalAuditTrace:
        if not self.audits:
            raise ValueError("ConstitutionalAuditTrace must contain at least Audit 1 (iba)")

        expected_prefix = list(CANONICAL_AUDIT_ORDER[: len(self.audits)])
        actual_principles = [a.principle for a in self.audits]
        if actual_principles != expected_prefix:
            raise ValueError(
                f"Audits must follow sequential prefix of {CANONICAL_AUDIT_ORDER}; "
                f"got {actual_principles}"
            )

        # Enforce fail-closed halt on Audit 1 (Ìbà) failure:
        # If the first audit fails, positive progression to audits 2..5 is forbidden.
        first = self.audits[0]
        if (not first.passed or first.binary_gate == 0) and len(self.audits) > 1:
            raise ValueError(
                "Fail-closed invariant violated: Audit 1 (iba) failed, so downstream "
                "audits 2..5 must not run in the same pass."
            )

        if self.language_bcp47 == "yor_Latn":
            self.final_response = normalize_yoruba_nfc(self.final_response)
        else:
            self.final_response = normalize_nfc(self.final_response)
        return self

    @property
    def iba_passed(self) -> bool:
        first = self.audits[0]
        return bool(first.passed and first.binary_gate == 1)

    @property
    def all_passed(self) -> bool:
        return len(self.audits) == len(CANONICAL_AUDIT_ORDER) and all(a.passed for a in self.audits)


class ConstitutionalSeedPrompt(BaseModel):
    """Input seed prompt used for Stage 3 Constitutional Critique SFT."""

    model_config = ConfigDict(extra="forbid")

    prompt_id: str
    language_bcp47: str
    source_dataset: str
    prompt: str
    backtranslation_cosine: float = Field(default=1.0, ge=0.0, le=1.0)
    operator_constraints: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _validate_language(self) -> ConstitutionalSeedPrompt:
        if self.language_bcp47 not in CANONICAL_TRAINING_LANGUAGES:
            raise ValueError(
                f"language_bcp47 '{self.language_bcp47}' not in {CANONICAL_TRAINING_LANGUAGES}"
            )
        if self.language_bcp47 == "yor_Latn":
            self.prompt = normalize_yoruba_nfc(self.prompt)
        else:
            self.prompt = normalize_nfc(self.prompt)
        return self


__all__ = [
    "AuditPrinciple",
    "AuditVerdict",
    "ConstitutionalAuditTrace",
    "ConstitutionalSeedPrompt",
]
