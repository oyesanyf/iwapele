"""Safetensors SHA-256 verification and stage checkpoint lineage metadata."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from iwapele.reproducibility import atomic_write_json

_CHUNK_BYTES = 1024 * 1024  # 1 MiB


def compute_file_sha256(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file in streaming chunks."""
    digest = hashlib.sha256()
    with open(Path(path), "rb") as handle:
        while True:
            chunk = handle.read(_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def compute_checkpoint_sha256(checkpoint_path: str | Path) -> tuple[str, dict[str, str]]:
    """Compute a deterministic composite SHA-256 across checkpoint weight & config files.

    Accepts either a single `.safetensors` file or a directory containing `.safetensors`
    shards (plus optional `config.json` and `model.safetensors.index.json`).
    Returns `(composite_sha256, per_file_sha256_map)`.
    """
    target = Path(checkpoint_path)
    if not target.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {target}")

    if target.is_file():
        file_hash = compute_file_sha256(target)
        per_file = {target.name: file_hash}
        composite = hashlib.sha256(f"{target.name}:{file_hash}\n".encode()).hexdigest()
        return composite, per_file

    tracked: list[Path] = sorted(target.glob("*.safetensors"))
    for meta_name in ("config.json", "model.safetensors.index.json"):
        meta_path = target / meta_name
        if meta_path.is_file():
            tracked.append(meta_path)
    tracked = sorted(set(tracked), key=lambda p: p.name)

    if not tracked:
        raise FileNotFoundError(
            f"No .safetensors files found inside checkpoint directory: {target}"
        )

    per_file: dict[str, str] = {}
    composite_digest = hashlib.sha256()
    for file_path in tracked:
        file_hash = compute_file_sha256(file_path)
        per_file[file_path.name] = file_hash
        composite_digest.update(f"{file_path.name}:{file_hash}\n".encode())

    return composite_digest.hexdigest(), per_file


class StageLineageMetadata(BaseModel):
    """Lineage metadata linking Stages 0/1 -> 2 -> 3 checkpoints."""

    model_config = ConfigDict(extra="forbid")

    stage: Literal["stage0", "stage1", "stage2", "stage3_sft", "stage3_grpo"]
    model_id: str
    parent_checkpoint_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    config_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    created_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    notes: dict[str, Any] = Field(default_factory=dict)


class CheckpointManifest(BaseModel):
    """Cryptographic integrity manifest for a saved model checkpoint."""

    model_config = ConfigDict(extra="forbid")

    manifest_version: Literal["1.0.0"] = "1.0.0"
    composite_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    files_sha256: dict[str, str]
    lineage: StageLineageMetadata


def save_checkpoint_manifest(
    checkpoint_dir: str | Path,
    lineage: StageLineageMetadata,
    manifest_filename: str = "checkpoint_manifest.json",
) -> CheckpointManifest:
    """Compute safetensors SHA-256 manifest and write it atomically into `checkpoint_dir`."""
    ckpt_dir = Path(checkpoint_dir)
    composite_sha, per_file = compute_checkpoint_sha256(ckpt_dir)
    manifest = CheckpointManifest(
        composite_sha256=composite_sha,
        files_sha256=per_file,
        lineage=lineage,
    )
    atomic_write_json(ckpt_dir / manifest_filename, manifest)
    return manifest


def verify_checkpoint_manifest(
    checkpoint_dir: str | Path,
    manifest_filename: str = "checkpoint_manifest.json",
) -> CheckpointManifest:
    """Verify every tracked file and composite SHA-256 against `checkpoint_manifest.json`."""
    ckpt_dir = Path(checkpoint_dir)
    manifest_path = ckpt_dir / manifest_filename
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint manifest: {manifest_path}")

    manifest = CheckpointManifest.model_validate(
        json.loads(manifest_path.read_text(encoding="utf-8"))
    )
    actual_composite, actual_files = compute_checkpoint_sha256(ckpt_dir)
    if actual_files != manifest.files_sha256 or actual_composite != manifest.composite_sha256:
        raise ValueError(
            f"Checkpoint integrity mismatch in {ckpt_dir}: "
            f"expected {manifest.composite_sha256}, got {actual_composite}"
        )
    return manifest


__all__ = [
    "CheckpointManifest",
    "StageLineageMetadata",
    "compute_checkpoint_sha256",
    "compute_file_sha256",
    "save_checkpoint_manifest",
    "verify_checkpoint_manifest",
]
