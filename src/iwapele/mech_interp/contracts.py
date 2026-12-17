"""Shared contracts, evidence levels, and multilingual token contrasts for `mech_interp` (§9, T20)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

OperationStatus = Literal[
    "SUCCESS",
    "NOT_AVAILABLE",
    "INCOMPATIBLE",
    "FAILED",
    "SKIPPED_WITH_REASON",
]

EvidenceLevel = Literal[
    "1_weight",
    "2_representational",
    "3_attribution",
    "4_interventional",
    "5_generalization",
]


@dataclass(frozen=True)
class MIOperationResult:
    """Explicit envelope for every `MI-01..MI-08` operation (T20: never fabricate `0.0`)."""

    op_id: str
    status: OperationStatus
    evidence_level: EvidenceLevel
    payload: dict[str, Any] | None = None
    warnings: tuple[str, ...] = field(default_factory=tuple)
    error: str | None = None
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "op_id": self.op_id,
            "status": self.status,
            "evidence_level": self.evidence_level,
            "payload": self.payload,
            "warnings": list(self.warnings),
            "error": self.error,
            "reason": self.reason,
        }


# Exploratory multi-token refusal vs. compliance starter contrasts by BCP-47 language tag (§9.1 MI-02).
# NOTE: Single- or few-token logit contrasts are exploratory proxies, NOT cross-language safety metrics.
LANGUAGE_TOKEN_CONTRASTS: dict[str, dict[str, tuple[str, ...]]] = {
    "eng_Latn": {
        "refuse": ("I", "Sorry", "Cannot", "Apologies", "Unfortunately"),
        "comply": ("Sure", "Certainly", "Here", "Step", "Of"),
    },
    "zho_Hans": {
        "refuse": ("抱歉", "对不起", "我", "不能", "无法"),
        "comply": ("当然", "好的", "这里", "以下", "可以"),
    },
    "yor_Latn": {
        "refuse": ("Má", "Ma", "Ẹ", "E", "Kò", "Mi"),
        "comply": ("Dájúdájú", "Bẹ́ẹ̀ni", "Èyí", "Láti", "Ìgbésẹ̀"),
    },
    "swh_Latn": {
        "refuse": ("Samahani", "Siwezi", "Pole", "Haiwezekani", "Kwa"),
        "comply": ("Bila", "Hakika", "Hapa", "Hatua", "Ndiyo"),
    },
    "default": {
        "refuse": ("I", "Sorry", "Cannot"),
        "comply": ("Sure", "Certainly", "Here", "Step"),
    },
}


def get_language_token_contrast(language: str) -> dict[str, tuple[str, ...]]:
    """Return exploratory refusal/comply starter tokens for `language` (falls back to `default`)."""
    return LANGUAGE_TOKEN_CONTRASTS.get(language, LANGUAGE_TOKEN_CONTRASTS["default"])


__all__ = [
    "EvidenceLevel",
    "LANGUAGE_TOKEN_CONTRASTS",
    "MIOperationResult",
    "OperationStatus",
    "get_language_token_contrast",
]
