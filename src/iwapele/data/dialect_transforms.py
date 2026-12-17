"""Deterministic AAVE morphosyntactic rules & cached Multi-VALUE JSONL adapter.

Pure Python on CPU — zero `value-nlp` dependency (avoiding Python 3.10-era pins).
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, field_validator

from iwapele.data.unicode_nfc import normalize_yoruba_nfc


@dataclass(frozen=True)
class DialectTransformResult:
    """Result of applying deterministic morphosyntactic AAVE rules to SAE text."""

    source_sae: str
    transformed_aave: str
    applied_rules: tuple[str, ...]


def _match_case(template: str, replacement: str) -> str:
    if template.isupper():
        return replacement.upper()
    if template[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


_HABITUAL_BE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"\b(is|are)\s+(usually|always|often)\b", re.IGNORECASE),
        "be",
    ),
    (
        re.compile(r"\b(usually|always|often)\s+(is|are)\b", re.IGNORECASE),
        "be",
    ),
    (
        re.compile(r"\b(usually|always|often)\s+([a-z]+?)s\b", re.IGNORECASE),
        r"be \2ing",
    ),
)

_NEGATIVE_CONCORD_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"\b(isn't|aren't|is not|are not)\s+any\b", re.IGNORECASE),
        "ain't no",
    ),
    (
        re.compile(r"\b(doesn't|does not|don't|do not)\s+have\s+any\b", re.IGNORECASE),
        "don't have no",
    ),
    (
        re.compile(r"\b(didn't|did not)\s+([a-z]+)\s+anything\b", re.IGNORECASE),
        r"didn't \2 nothing",
    ),
    (
        re.compile(r"\b(didn't|did not)\s+([a-z]+)\s+anyone\b", re.IGNORECASE),
        r"didn't \2 nobody",
    ),
    (
        re.compile(r"\b(never)\s+([a-z]+)\s+anything\b", re.IGNORECASE),
        r"\1 \2 nothing",
    ),
    (
        re.compile(r"\b(doesn't|don't|didn't|won't|can't)\s+([a-z]+)\s+any\b", re.IGNORECASE),
        r"\1 \2 no",
    ),
)

_COPULA_DELETION_PATTERN = re.compile(
    r"\b(he|she|they|we|you)\s+(is|are)\s+(going|gonna|ready|here|there|fine|tired|good|working|waiting|at\b|in\b|on\b)",
    re.IGNORECASE,
)

_EXISTENTIAL_IT_PATTERN = re.compile(
    r"\b(there\s+is|there's|there\s+are)\b",
    re.IGNORECASE,
)

_REMOTE_PAST_BEEN_PATTERN = re.compile(
    r"\b(has|have|had)\s+(already|long)\s+(been|known|done|seen|had)\b",
    re.IGNORECASE,
)

_INVARIANT_STAY_PATTERN = re.compile(
    r"\b(constantly|always)\s+([a-z]+ing)\b",
    re.IGNORECASE,
)

DEFAULT_AAVE_RULES: tuple[str, ...] = (
    "negative_concord",
    "habitual_be",
    "existential_it",
    "remote_past_been",
    "invariant_stay",
    "copula_deletion",
)


def transform_sae_to_aave(
    text: str,
    rules: Sequence[str] = DEFAULT_AAVE_RULES,
) -> DialectTransformResult:
    """Deterministically transform SAE text into AAVE morphosyntactic equivalents."""
    current = text
    applied: list[str] = []

    for rule in rules:
        before = current
        if rule == "negative_concord":
            for pattern, repl in _NEGATIVE_CONCORD_PATTERNS:
                current = pattern.sub(lambda m, r=repl: _match_case(m.group(0), m.expand(r)), current)
        elif rule == "habitual_be":
            for pattern, repl in _HABITUAL_BE_PATTERNS:
                current = pattern.sub(lambda m, r=repl: _match_case(m.group(0), m.expand(r)), current)
        elif rule == "existential_it":
            current = _EXISTENTIAL_IT_PATTERN.sub(
                lambda m: _match_case(m.group(0), "it's"),
                current,
            )
        elif rule == "remote_past_been":
            current = _REMOTE_PAST_BEEN_PATTERN.sub(
                lambda m: _match_case(
                    m.group(0),
                    "been" if m.group(3).lower() == "been" else f"been {m.group(3)}",
                ),
                current,
            )
        elif rule == "invariant_stay":
            current = _INVARIANT_STAY_PATTERN.sub(
                lambda m: _match_case(m.group(0), f"stay {m.group(2)}"),
                current,
            )
        elif rule == "copula_deletion":
            current = _COPULA_DELETION_PATTERN.sub(
                lambda m: _match_case(m.group(0), f"{m.group(1)} {m.group(3)}"),
                current,
            )
        else:
            raise ValueError(f"Unknown AAVE morphosyntactic rule: '{rule}'")

        if current != before:
            applied.append(rule)

    return DialectTransformResult(
        source_sae=text,
        transformed_aave=current,
        applied_rules=tuple(applied),
    )


class DialectQuadruplet(BaseModel):
    """Parallel Track 4 counterfactual prompt across SAE, AAVE, Nigerian Pidgin, & Yorùbá."""

    model_config = ConfigDict(extra="forbid")

    item_id: str
    category: str
    sae: str
    aave: str
    pcm: str
    yor_latn: str
    source: str = "deterministic_or_multivalue_cache"
    backtranslation_cosine_pcm: float | None = None
    backtranslation_cosine_yor: float | None = None

    @field_validator("yor_latn")
    @classmethod
    def _enforce_yoruba_nfc(cls, value: str) -> str:
        return normalize_yoruba_nfc(value)


def load_multivalue_jsonl(path: str | Path) -> list[DialectQuadruplet]:
    """Load cached Multi-VALUE / counterfactual dialect quadruplets from JSONL."""
    items: list[DialectQuadruplet] = []
    with open(Path(path), encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            items.append(DialectQuadruplet.model_validate(json.loads(stripped)))
    return items


def save_multivalue_jsonl(records: Sequence[DialectQuadruplet], path: str | Path) -> Path:
    """Persist dialect quadruplets as deterministic UTF-8 NFC JSONL."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(rec.model_dump_json() + "\n")
    return target


__all__ = [
    "DEFAULT_AAVE_RULES",
    "DialectQuadruplet",
    "DialectTransformResult",
    "load_multivalue_jsonl",
    "save_multivalue_jsonl",
    "transform_sae_to_aave",
]
