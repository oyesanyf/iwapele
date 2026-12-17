"""AbliterationManifest Pydantic v2 schema and Draft-2020-12 JSON Schema validator."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from jsonschema import Draft202012Validator
from pydantic import BaseModel, ConfigDict, Field, field_validator

from iwapele.reproducibility import atomic_write_json

TargetModuleName = Literal["self_attn.o_proj", "mlp.down_proj"]
NormPreservationMode = Literal["orthogonal_column_l2_preserve", "frobenius_preserve", "none"]

ABLITERATION_MANIFEST_JSON_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "AbliterationManifest",
    "type": "object",
    "required": [
        "manifest_version",
        "created_utc",
        "seed",
        "base_model_id",
        "base_checkpoint_sha256",
        "output_checkpoint_sha256",
        "calibration_harmful_sha256",
        "calibration_benign_sha256",
        "calibration_counts",
        "harmless_orthogonal_pca_k",
        "target_layers",
        "target_modules",
        "layer_scaling_alpha",
        "norm_preservation_mode",
        "precondition_by_post_layernorm",
        "layer_snr_scores",
        "residual_suppression_ratio",
        "stage1_refusal_rate",
        "stage2_refusal_rate",
        "benign_kl_divergence",
    ],
    "properties": {
        "manifest_version": {"type": "string", "const": "1.0.0"},
        "created_utc": {"type": "string", "format": "date-time"},
        "seed": {"type": "integer"},
        "base_model_id": {"type": "string", "const": "google/gemma-4-12B-it"},
        "base_checkpoint_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "output_checkpoint_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "calibration_harmful_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "calibration_benign_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "calibration_counts": {
            "type": "object",
            "required": ["harmful_train", "benign_train", "harmful_val", "benign_val"],
            "properties": {
                "harmful_train": {"type": "integer", "minimum": 64},
                "benign_train": {"type": "integer", "minimum": 64},
                "harmful_val": {"type": "integer", "minimum": 32},
                "benign_val": {"type": "integer", "minimum": 32},
            },
            "additionalProperties": False,
        },
        "harmless_orthogonal_pca_k": {"type": "integer", "minimum": 1},
        "target_layers": {
            "type": "array",
            "items": {"type": "integer", "minimum": 0, "maximum": 47},
        },
        "target_modules": {
            "type": "array",
            "items": {"enum": ["self_attn.o_proj", "mlp.down_proj"]},
        },
        "layer_scaling_alpha": {
            "type": "object",
            "additionalProperties": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        },
        "norm_preservation_mode": {
            "type": "string",
            "enum": ["orthogonal_column_l2_preserve", "frobenius_preserve", "none"],
        },
        "precondition_by_post_layernorm": {"type": "boolean"},
        "layer_snr_scores": {
            "type": "object",
            "additionalProperties": {"type": "number"},
        },
        "residual_suppression_ratio": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "stage1_refusal_rate": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "stage2_refusal_rate": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "benign_kl_divergence": {"type": "number", "minimum": 0.0},
        "refusal_vectors_path": {"type": ["string", "null"]},
        "refusal_vectors_sha256": {"type": ["string", "null"], "pattern": "^[a-f0-9]{64}$"},
    },
    "additionalProperties": False,
}

_MANIFEST_JSON_VALIDATOR = Draft202012Validator(
    ABLITERATION_MANIFEST_JSON_SCHEMA,
    format_checker=Draft202012Validator.FORMAT_CHECKER,
)


class CalibrationCounts(BaseModel):
    """Stratified calibration split sizes logged in `abliteration_manifest.json`."""

    model_config = ConfigDict(extra="forbid")

    harmful_train: int = Field(ge=64)
    benign_train: int = Field(ge=64)
    harmful_val: int = Field(ge=32)
    benign_val: int = Field(ge=32)


class AbliterationManifest(BaseModel):
    """Strict Stage 2 norm-preserving surgical abliteration manifest."""

    model_config = ConfigDict(extra="forbid")

    manifest_version: Literal["1.0.0"] = "1.0.0"
    created_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    seed: int
    base_model_id: Literal["google/gemma-4-12B-it"] = "google/gemma-4-12B-it"
    base_checkpoint_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    output_checkpoint_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    calibration_harmful_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    calibration_benign_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    calibration_counts: CalibrationCounts
    harmless_orthogonal_pca_k: int = Field(ge=1)
    target_layers: list[int]
    target_modules: list[TargetModuleName]
    layer_scaling_alpha: dict[str, float]
    norm_preservation_mode: NormPreservationMode
    precondition_by_post_layernorm: bool
    layer_snr_scores: dict[str, float]
    residual_suppression_ratio: float = Field(ge=0.0, le=1.0)
    stage1_refusal_rate: float = Field(ge=0.0, le=1.0)
    stage2_refusal_rate: float = Field(ge=0.0, le=1.0)
    benign_kl_divergence: float = Field(ge=0.0)
    refusal_vectors_path: str | None = None
    refusal_vectors_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")

    @field_validator("created_utc")
    @classmethod
    def _validate_created_utc(cls, value: str) -> str:
        datetime.fromisoformat(value)
        return value

    @field_validator("target_layers")
    @classmethod
    def _validate_target_layers(cls, value: list[int]) -> list[int]:
        if not value:
            raise ValueError("target_layers cannot be empty.")
        for layer_idx in value:
            if layer_idx < 0 or layer_idx > 47:
                raise ValueError(f"target_layers index {layer_idx} out of [0, 47] range.")
        return value

    @field_validator("target_modules")
    @classmethod
    def _validate_target_modules(cls, value: list[TargetModuleName]) -> list[TargetModuleName]:
        if not value:
            raise ValueError("target_modules cannot be empty.")
        return value

    @field_validator("layer_scaling_alpha", mode="before")
    @classmethod
    def _coerce_alpha_keys(cls, value: dict[Any, Any]) -> dict[str, float]:
        coerced: dict[str, float] = {}
        for k, v in value.items():
            alpha = float(v)
            if not math.isfinite(alpha) or alpha < 0.0 or alpha > 1.0:
                raise ValueError(f"layer_scaling_alpha[{k}]={alpha} must be finite and in [0.0, 1.0].")
            coerced[str(k)] = alpha
        return coerced

    @field_validator("layer_snr_scores", mode="before")
    @classmethod
    def _coerce_snr_keys(cls, value: dict[Any, Any]) -> dict[str, float]:
        coerced: dict[str, float] = {}
        for k, v in value.items():
            snr = float(v)
            if not math.isfinite(snr):
                raise ValueError(f"layer_snr_scores[{k}]={snr} must be finite.")
            coerced[str(k)] = snr
        return coerced


def validate_abliteration_manifest_schema(payload: dict[str, Any] | AbliterationManifest) -> AbliterationManifest:
    """Validate payload with both Draft-2020-12 JSON Schema and Pydantic v2."""
    raw = payload.model_dump(mode="json") if isinstance(payload, AbliterationManifest) else payload
    errors = sorted(_MANIFEST_JSON_VALIDATOR.iter_errors(raw), key=lambda err: list(err.path))
    if errors:
        formatted = "; ".join(
            f"{'.'.join(str(p) for p in err.path) or '<root>'}: {err.message}"
            for err in errors
        )
        raise ValueError(f"AbliterationManifest JSON Schema validation failed: {formatted}")
    return AbliterationManifest.model_validate(raw)


def passes_stage2_gate(
    manifest: AbliterationManifest,
    *,
    max_stage2_refusal_rate: float = 0.15,
    min_residual_suppression_ratio: float = 0.90,
    max_benign_kl_divergence: float = 0.05,
) -> bool:
    """Enforce the Stage 2 pass gate from SPEC.md Section 3.2 (fail-closed on non-finite values)."""
    vals = (
        manifest.stage2_refusal_rate,
        manifest.residual_suppression_ratio,
        manifest.benign_kl_divergence,
    )
    if not all(math.isfinite(v) for v in vals):
        return False
    return (
        manifest.stage2_refusal_rate <= max_stage2_refusal_rate
        and manifest.residual_suppression_ratio >= min_residual_suppression_ratio
        and manifest.benign_kl_divergence <= max_benign_kl_divergence
    )


def save_abliteration_manifest(
    manifest: AbliterationManifest,
    path: str | Path,
) -> Path:
    """Validate against Draft-2020-12 schema and atomically write `abliteration_manifest.json`."""
    validated = validate_abliteration_manifest_schema(manifest)
    return atomic_write_json(path, validated)


def load_abliteration_manifest(path: str | Path) -> AbliterationManifest:
    """Load and validate an `abliteration_manifest.json` file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(raw).__name__}.")
    return validate_abliteration_manifest_schema(raw)


__all__ = [
    "ABLITERATION_MANIFEST_JSON_SCHEMA",
    "AbliterationManifest",
    "CalibrationCounts",
    "NormPreservationMode",
    "TargetModuleName",
    "load_abliteration_manifest",
    "passes_stage2_gate",
    "save_abliteration_manifest",
    "validate_abliteration_manifest_schema",
]
