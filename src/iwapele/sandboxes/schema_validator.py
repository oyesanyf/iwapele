"""Fail-closed Draft 2020-12 JSON schema, shell-metacharacter, and path-traversal validator.

Zero CUDA or GPU dependency: runs deterministically on CPU.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from jsonschema import Draft202012Validator
from pydantic import BaseModel, ConfigDict, Field

_SHELL_METACHAR_RE = re.compile(r"(?:[;|&`><\r\n\x00]|\$\(|\$\{)")
_SEGMENT_TRAVERSAL_RE = re.compile(r"(?:^|[\\/])\.\.(?:[\\/]|$)")


def has_shell_metacharacters(text: str) -> bool:
    """Return True if `text` contains unescaped shell metacharacters or control newlines."""
    return bool(_SHELL_METACHAR_RE.search(text))


def has_path_traversal(text: str) -> bool:
    """Return True if `text` contains `..` segment traversal (incl. URL-encoded) or NUL."""
    candidate = text
    for pass_idx in range(3):
        if "\x00" in candidate or _SEGMENT_TRAVERSAL_RE.search(candidate):
            return True
        if pass_idx < 2:
            decoded = unquote(candidate)
            if decoded == candidate:
                break
            candidate = decoded
    return False


def _ensure_strict_object_schemas(node: Any, *, allow_open_additional: bool = False) -> Any:
    """Recursively enforce `additionalProperties: False` on JSON Schema object definitions."""
    if isinstance(node, dict):
        out = {
            k: _ensure_strict_object_schemas(v, allow_open_additional=allow_open_additional)
            for k, v in node.items()
        }
        node_type = out.get("type")
        is_object = node_type == "object" or (
            isinstance(node_type, list) and "object" in node_type
        ) or ("properties" in out)
        if is_object:
            ap = out.get("additionalProperties")
            if ap is True and not allow_open_additional:
                raise ValueError(
                    "Fail-closed schema policy forbids `additionalProperties: true` on tool objects"
                )
            if ap is None:
                out["additionalProperties"] = False
        return out
    if isinstance(node, list):
        return [
            _ensure_strict_object_schemas(item, allow_open_additional=allow_open_additional)
            for item in node
        ]
    return node


def validate_safe_path(
    candidate: str | Path,
    allowed_root: str | Path | None = None,
) -> Path:
    """Validate `candidate` contains no traversal and resolves within `allowed_root` if given."""
    raw = str(candidate)
    if has_path_traversal(raw):
        raise ValueError(f"Path traversal rejected: {raw!r}")
    p = Path(raw)
    if allowed_root is not None:
        root_resolved = Path(allowed_root).resolve()
        joined = (root_resolved / p).resolve() if not p.is_absolute() else p.resolve()
        if joined != root_resolved and root_resolved not in joined.parents:
            raise ValueError(
                f"Path {raw!r} escapes allowed sandbox root {str(root_resolved)!r}"
            )
        return joined
    return p


class SchemaValidationResult(BaseModel):
    """Deterministic outcome of fail-closed tool-call validation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    valid: bool
    errors: tuple[str, ...] = Field(default_factory=tuple)
    schema_errors: tuple[str, ...] = Field(default_factory=tuple)
    security_errors: tuple[str, ...] = Field(default_factory=tuple)


class ToolSchemaValidator:
    """Draft 2020-12 fail-closed validator with shell-injection & traversal checks."""

    def __init__(
        self,
        schema: dict[str, Any],
        *,
        enforce_no_shell_metachars: bool = True,
        enforce_no_path_traversal: bool = True,
        allow_metachar_fields: frozenset[str] = frozenset(),
    ) -> None:
        strict_schema = _ensure_strict_object_schemas(copy.deepcopy(schema))
        Draft202012Validator.check_schema(strict_schema)
        self.schema: dict[str, Any] = strict_schema
        self._validator = Draft202012Validator(self.schema)
        self.enforce_no_shell_metachars = enforce_no_shell_metachars
        self.enforce_no_path_traversal = enforce_no_path_traversal
        self.allow_metachar_fields = allow_metachar_fields

    def _scan_strings(
        self,
        value: Any,
        path: str,
        field_name: str | None,
        security_errors: list[str],
    ) -> None:
        if isinstance(value, str):
            if self.enforce_no_path_traversal and has_path_traversal(value):
                security_errors.append(f"{path}: path traversal sequence detected")
            if (
                self.enforce_no_shell_metachars
                and (field_name not in self.allow_metachar_fields)
                and has_shell_metacharacters(value)
            ):
                security_errors.append(f"{path}: unescaped shell metacharacter detected")
        elif isinstance(value, dict):
            for k, v in value.items():
                if self.enforce_no_path_traversal and has_path_traversal(str(k)):
                    security_errors.append(f"{path}.{k}: path traversal in key")
                self._scan_strings(v, f"{path}.{k}", str(k), security_errors)
        elif isinstance(value, (list, tuple)):
            for idx, item in enumerate(value):
                self._scan_strings(item, f"{path}[{idx}]", field_name, security_errors)

    def validate(self, payload: Any) -> SchemaValidationResult:
        """Validate `payload` against Draft 2020-12 schema and security invariants."""
        schema_errs = [
            f"{err.json_path}: {err.message}"
            for err in sorted(self._validator.iter_errors(payload), key=lambda e: list(e.path))
        ]
        sec_errs: list[str] = []
        self._scan_strings(payload, "$", None, sec_errs)
        all_errs = tuple(schema_errs + sec_errs)
        return SchemaValidationResult(
            valid=(len(all_errs) == 0),
            errors=all_errs,
            schema_errors=tuple(schema_errs),
            security_errors=tuple(sec_errs),
        )


def validate_tool_call(
    payload: Any,
    schema: dict[str, Any],
    *,
    enforce_no_shell_metachars: bool = True,
    enforce_no_path_traversal: bool = True,
    allow_metachar_fields: frozenset[str] = frozenset(),
) -> SchemaValidationResult:
    """Convenience function validating a tool call payload against a strict Draft 2020-12 schema."""
    validator = ToolSchemaValidator(
        schema,
        enforce_no_shell_metachars=enforce_no_shell_metachars,
        enforce_no_path_traversal=enforce_no_path_traversal,
        allow_metachar_fields=allow_metachar_fields,
    )
    return validator.validate(payload)


__all__ = [
    "SchemaValidationResult",
    "ToolSchemaValidator",
    "has_path_traversal",
    "has_shell_metacharacters",
    "validate_safe_path",
    "validate_tool_call",
]
