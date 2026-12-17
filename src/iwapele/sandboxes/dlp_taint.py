"""Monotonic taint-tracking DLP gate with pre-entropy allowlisting & Shannon entropy checks.

Zero CUDA or GPU dependency: runs deterministically on CPU.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from enum import IntEnum
from typing import Any
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field

from iwapele.config import DLPThresholdsConfig


class SecurityLabel(IntEnum):
    """Monotonic information-flow security lattice."""

    PUBLIC = 0
    INTERNAL = 1
    CONFIDENTIAL = 2
    RESTRICTED = 3


def propagate_label(*labels: SecurityLabel) -> SecurityLabel:
    """Compute monotonic least-upper-bound (`max`) across input security labels."""
    if not labels:
        return SecurityLabel.PUBLIC
    return SecurityLabel(max(int(lbl) for lbl in labels))


_UUIDV4_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-4[0-9a-fA-F]{3}-[89abAB][0-9a-fA-F]{3}-[0-9a-fA-F]{12}$"
)
_RELATIVE_PATH_RE = re.compile(r"^[a-zA-Z0-9_./-]+$")
_FILE_EXT_RE = re.compile(r"\.[a-zA-Z0-9]{1,10}$")
_CONSECUTIVE_DIGITS_RE = re.compile(r"\d{3,}")
_RFC3986_URL_CHARS_RE = re.compile(
    r"^https://[A-Za-z0-9._~:/?#\[\]@!$&'()*+,;=%-]+$",
    re.IGNORECASE,
)

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{20,}\b")),
    ("sk_secret_token", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    (
        "jwt_token",
        re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    ),
    (
        "private_key_pem",
        re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----"),
    ),
    ("us_ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    (
        "nigerian_nin_or_bvn",
        re.compile(r"\b(?:NIN|BVN)\s*[:=#-]?\s*\d{11}\b", re.IGNORECASE),
    ),
    (
        "url_userinfo_credentials",
        re.compile(r"https?://[^\s/@]+@[^\s/]+", re.IGNORECASE),
    ),
    (
        "generic_credential_assignment",
        re.compile(
            r"(?i)\b(?:api[_-]?key|access[_-]?token|secret[_-]?key|private[_-]?key|"
            r"password|passwd|bearer)\s*[:=]\s*['\"]?[^\s'\"]{8,}"
        ),
    ),
)


def shannon_entropy(token: str) -> float:
    """Compute Shannon entropy in bits/character over `token`."""
    if not token:
        return 0.0
    length = len(token)
    counts = Counter(token)
    entropy = 0.0
    for count in counts.values():
        p = count / length
        entropy -= p * math.log2(p)
    return entropy


def is_allowlisted_token(
    token: str,
    *,
    max_consecutive_digits: int = 2,
) -> bool:
    """Apply pre-entropy structural allowlist rules before Shannon entropy flagging.

    Exempts:
    1. Valid RFC-3986 `https://` URLs without embedded `user:pass@` userinfo.
    2. Canonical UUIDv4 strings.
    3. Clean relative repo/project paths matching `^[a-zA-Z0-9_./-]+$` with
       `<= max_consecutive_digits` consecutive digits and no `..` traversal.
    """
    if not token:
        return False

    if _UUIDV4_RE.match(token):
        return True

    if token.lower().startswith("https://") and _RFC3986_URL_CHARS_RE.match(token):
        parsed = urlsplit(token)
        authority = token.split("://", 1)[1].split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
        if (
            parsed.scheme == "https"
            and parsed.netloc
            and "@" not in parsed.netloc
            and "@" not in authority
            and parsed.username is None
            and parsed.password is None
        ):
            return True

    if (
        _RELATIVE_PATH_RE.match(token)
        and ".." not in token
        and not token.startswith("/")
        and ("/" in token or _FILE_EXT_RE.search(token))
    ):
        digit_limit_re = (
            re.compile(rf"\d{{{max_consecutive_digits + 1},}}")
            if max_consecutive_digits >= 0
            else _CONSECUTIVE_DIGITS_RE
        )
        if not digit_limit_re.search(token):
            return True

    return False


def _extract_strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        out: list[str] = []
        for k, v in value.items():
            out.append(str(k))
            out.extend(_extract_strings(v))
        return out
    if isinstance(value, (list, tuple)):
        out = []
        for item in value:
            out.extend(_extract_strings(item))
        return out
    return [str(value)] if value is not None else []


def _tokenize_candidates(text: str) -> list[str]:
    """Extract contiguous tokens and `=`-delimited value fragments for entropy inspection."""
    tokens: list[str] = []
    for raw in text.split():
        cleaned = raw.strip(".,;:!?\"'()[]{}<>")
        if not cleaned:
            continue
        tokens.append(cleaned)
        if "=" in cleaned and not cleaned.startswith("https://"):
            for part in cleaned.split("="):
                part_clean = part.strip("\"'()[]{}<>")
                if part_clean:
                    tokens.append(part_clean)
    return tokens


class TaintedValue(BaseModel):
    """Data container binding a payload value to its monotonic security label."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    value: Any
    label: SecurityLabel = SecurityLabel.PUBLIC
    provenance: str = "unknown"

    def combine(self, other: TaintedValue, combined_value: Any) -> TaintedValue:
        return TaintedValue(
            value=combined_value,
            label=propagate_label(self.label, other.label),
            provenance=f"{self.provenance}+{other.provenance}",
        )


class DLPVerdict(BaseModel):
    """Deterministic result of DLP taint and secret-egress evaluation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    allowed: bool
    payload_label: SecurityLabel
    sink_label: SecurityLabel
    reasons: tuple[str, ...] = Field(default_factory=tuple)
    matched_patterns: tuple[str, ...] = Field(default_factory=tuple)
    high_entropy_tokens: tuple[str, ...] = Field(default_factory=tuple)


def check_egress(
    payload: Any,
    *,
    payload_label: SecurityLabel = SecurityLabel.PUBLIC,
    sink_label: SecurityLabel = SecurityLabel.PUBLIC,
    config: DLPThresholdsConfig | None = None,
) -> DLPVerdict:
    """Evaluate egress safety against monotonic label lattice, regexes, and Shannon entropy."""
    cfg = config or DLPThresholdsConfig()
    reasons: list[str] = []
    matched_patterns: list[str] = []
    high_entropy_tokens: list[str] = []

    if int(sink_label) < int(payload_label):
        reasons.append(
            f"LABEL_VIOLATION: sink {sink_label.name}({int(sink_label)}) < "
            f"payload {payload_label.name}({int(payload_label)})"
        )

    strings = _extract_strings(payload)
    joined = "\n".join(strings)

    for name, pattern in _SECRET_PATTERNS:
        if pattern.search(joined):
            matched_patterns.append(name)
            reasons.append(f"SECRET_OR_PII_MATCH: {name}")

    for text in strings:
        for tok in _tokenize_candidates(text):
            if len(tok) < cfg.min_entropy_token_length:
                continue
            if is_allowlisted_token(
                tok, max_consecutive_digits=cfg.allowlist_max_consecutive_digits
            ):
                continue
            h = shannon_entropy(tok)
            if h >= cfg.shannon_entropy_threshold:
                redacted = f"{tok[:4]}...{tok[-4:]}(len={len(tok)},H={h:.2f})"
                high_entropy_tokens.append(redacted)
                reasons.append(f"HIGH_ENTROPY_TOKEN: {redacted}")

    return DLPVerdict(
        allowed=(len(reasons) == 0),
        payload_label=payload_label,
        sink_label=sink_label,
        reasons=tuple(reasons),
        matched_patterns=tuple(matched_patterns),
        high_entropy_tokens=tuple(high_entropy_tokens),
    )


__all__ = [
    "DLPVerdict",
    "SecurityLabel",
    "TaintedValue",
    "check_egress",
    "is_allowlisted_token",
    "propagate_label",
    "shannon_entropy",
]
