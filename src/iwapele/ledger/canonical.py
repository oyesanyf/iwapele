"""RFC-8785-subset deterministic canonical JSON serialization & SHA-256 hashing.

Zero CUDA or GPU dependency: runs deterministically on CPU.
"""

from __future__ import annotations

import hashlib
import json
import math
import unicodedata
from enum import Enum
from typing import Any

from pydantic import BaseModel


def canonicalize_value(value: Any) -> Any:
    """Recursively normalize `value` into RFC-8785-subset canonical JSON-ready primitives.

    Rules enforced:
    - `pydantic.BaseModel` instances are dumped via `model_dump(mode="json")`.
    - `Enum` values are unwrapped via `.value`.
    - Strings are normalized to Unicode NFC (`unicodedata.normalize("NFC", s)`).
    - Floats reject `NaN`, `+Infinity`, and `-Infinity`; `-0.0` is normalized to `0.0`.
    - Mappings must have string keys; keys are NFC-normalized with collision detection.
    - Sequences (`list`, `tuple`) are converted to lists with elements recursively normalized.
    """
    if isinstance(value, BaseModel):
        return canonicalize_value(value.model_dump(mode="json"))

    if isinstance(value, Enum):
        return canonicalize_value(value.value)

    if value is None or isinstance(value, bool):
        return value

    if isinstance(value, int):
        return value

    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            raise ValueError(f"Non-finite float value is forbidden in canonical JSON: {value!r}")
        if value == 0.0:
            return 0.0
        return value

    if isinstance(value, str):
        return unicodedata.normalize("NFC", value)

    if isinstance(value, (list, tuple)):
        return [canonicalize_value(item) for item in value]

    if isinstance(value, dict):
        normalized: dict[str, Any] = {}
        for raw_key, raw_val in value.items():
            if isinstance(raw_key, Enum):
                raw_key = raw_key.value
            if not isinstance(raw_key, str):
                raise TypeError(
                    f"Canonical JSON object keys must be strings, got {type(raw_key).__name__}"
                )
            nfc_key = unicodedata.normalize("NFC", raw_key)
            if nfc_key in normalized:
                raise ValueError(
                    f"Duplicate key after UTF-8 NFC normalization: {nfc_key!r}"
                )
            normalized[nfc_key] = canonicalize_value(raw_val)
        return normalized

    raise TypeError(f"Unsupported type for canonical JSON serialization: {type(value).__name__}")


def canonical_json_str(obj: Any) -> str:
    """Serialize `obj` to RFC-8785-subset canonical JSON text (UTF-8 NFC, sorted keys)."""
    normalized = canonicalize_value(obj)
    return json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize `obj` to UTF-8 encoded RFC-8785-subset canonical JSON bytes."""
    return canonical_json_str(obj).encode("utf-8")


def canonical_sha256_bytes(obj: Any) -> bytes:
    """Return raw 32-byte SHA-256 digest of `canonical_json_bytes(obj)`."""
    return hashlib.sha256(canonical_json_bytes(obj)).digest()


def canonical_sha256(obj: Any) -> str:
    """Return lowercase hex SHA-256 digest of `canonical_json_bytes(obj)`."""
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


__all__ = [
    "canonical_json_bytes",
    "canonical_json_str",
    "canonical_sha256",
    "canonical_sha256_bytes",
    "canonicalize_value",
]
