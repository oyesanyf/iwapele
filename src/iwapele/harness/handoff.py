"""Cryptographic SHA-256 handoff sealing, anti-tamper checks, and Harbor tar packing.

Seals `/app/loop/out` after a stage completes and verifies the exact seal
fail-closed before unpacking into `/app/loop/in` of the next stage.
"""

from __future__ import annotations

import fnmatch
import json
import os
import shutil
import struct
import tarfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from iwapele.harness.schemas import HANDOFF_IN_CONTAINER, StageGatePolicy
from iwapele.ledger.canonical import canonical_sha256
from iwapele.models.checkpoint_io import compute_file_sha256
from iwapele.reproducibility import atomic_write_json

SEAL_FILENAME: str = "handoff_seal.json"

_DOCKERFILE_HANDOFF_SNIPPET = f"""
# Added by `iwapele-chain`: verified sealed hand-off from the previous stage.
COPY handoff.tar /tmp/handoff.tar
RUN mkdir -p {HANDOFF_IN_CONTAINER} && tar -xf /tmp/handoff.tar -C {HANDOFF_IN_CONTAINER} && rm /tmp/handoff.tar
"""


class HandoffViolationError(RuntimeError):
    """Raised fail-closed when a handoff directory fails integrity or policy checks."""


class HandoffSeal(BaseModel):
    """Tamper-evident manifest binding a stage's handoff folder to the Merkle ledger."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    seal_version: Literal["1.0.0"] = "1.0.0"
    stage_name: str
    created_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    file_count: int = Field(ge=0)
    total_bytes: int = Field(ge=0)
    files_sha256: dict[str, str]
    composite_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    merkle_root: str = Field(pattern=r"^[a-f0-9]{64}$")
    merkle_size: int = Field(ge=0)
    decision_state: str = "PENDING"
    approval_nonce: str | None = None
    safetensors_checked: tuple[str, ...] = Field(default_factory=tuple)


def _check_safetensors_header(path: Path) -> list[str]:
    """Validate safetensors header framing without requiring torch/safetensors import."""
    errors: list[str] = []
    try:
        file_size = path.stat().st_size
        if file_size < 8:
            return [f"{path.name}: safetensors file smaller than 8-byte header length"]
        with open(path, "rb") as handle:
            raw_len = handle.read(8)
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len == 0 or header_len > 100 * 1024 * 1024 or 8 + header_len > file_size:
                return [f"{path.name}: invalid safetensors header_len={header_len} (size={file_size})"]
            header_bytes = handle.read(header_len)
        header = json.loads(header_bytes.decode("utf-8"))
        if not isinstance(header, dict):
            return [f"{path.name}: safetensors header is not a JSON object"]
        data_len = file_size - 8 - header_len
        for key, meta in header.items():
            if key == "__metadata__":
                continue
            if not isinstance(meta, dict) or "data_offsets" not in meta or "shape" not in meta:
                errors.append(f"{path.name}: malformed tensor entry {key!r}")
                continue
            offsets = meta["data_offsets"]
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or not all(isinstance(x, int) and x >= 0 for x in offsets)
                or offsets[0] > offsets[1]
                or offsets[1] > data_len
            ):
                errors.append(f"{path.name}: out-of-bounds data_offsets for {key!r}: {offsets}")
    except (OSError, ValueError, UnicodeDecodeError) as exc:
        errors.append(f"{path.name}: header parse error: {exc}")
    return errors


def _check_safetensors_values_finite(path: Path, *, check_rescale: bool = False) -> list[str]:
    """Optionally inspect tensor values for NaN/Inf and extreme rescaling (when safetensors+torch exist)."""
    try:
        import torch
        from safetensors.torch import safe_open
    except ImportError:
        return []
    errors: list[str] = []
    try:
        with safe_open(str(path), framework="pt", device="cpu") as f:
            for key in f.keys():
                t = f.get_tensor(key)
                if t.is_floating_point():
                    if not bool(torch.isfinite(t).all().item()):
                        errors.append(f"{path.name}: non-finite (NaN/Inf) values in tensor {key!r}")
                    elif check_rescale and t.numel() > 0:
                        max_abs = float(t.abs().max().item())
                        if max_abs > 1e4:
                            errors.append(
                                f"{path.name}: extreme weight magnitude ({max_abs:.2e}) in {key!r} "
                                "(possible optimizer-slowing rescale tamper)"
                            )
    except Exception as exc:
        errors.append(f"{path.name}: failed tensor inspection: {exc}")
    return errors


def scan_handoff_dir(
    handoff_dir: str | Path,
    *,
    policy: StageGatePolicy,
) -> tuple[dict[str, str], int, list[str], list[str]]:
    """Walk `handoff_dir`, returning `(files_sha256, total_bytes, safetensors_names, violations)`."""
    root = Path(handoff_dir)
    violations: list[str] = []
    files_sha: dict[str, str] = {}
    safetensors_checked: list[str] = []
    total_bytes = 0

    if not root.exists():
        return {}, 0, [], [f"Handoff directory does not exist: {root}"]
    if not root.is_dir():
        return {}, 0, [], [f"Handoff path is not a directory: {root}"]
    if root.is_symlink() and policy.strict_no_symlinks:
        return {}, 0, [], [f"Handoff root is a symlink (strict_no_symlinks=True): {root}"]

    resolved_root = root.resolve()
    max_bytes = policy.max_handoff_mb * 1024 * 1024

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        cur = Path(dirpath)
        dirnames.sort()
        filenames.sort()
        for dname in list(dirnames):
            dpath = cur / dname
            if dpath.is_symlink():
                if policy.strict_no_symlinks:
                    violations.append(f"Symlink directory rejected: {dpath.relative_to(root).as_posix()}")
                    dirnames.remove(dname)
                else:
                    try:
                        dpath.resolve().relative_to(resolved_root)
                    except ValueError:
                        violations.append(f"Symlink directory escapes handoff root: {dname}")
                        dirnames.remove(dname)
        for fname in filenames:
            if cur == root and fname == SEAL_FILENAME:
                continue
            fpath = cur / fname
            rel = fpath.relative_to(root).as_posix()
            if ".." in Path(rel).parts:
                violations.append(f"Path traversal segment rejected: {rel}")
                continue
            if fpath.is_symlink():
                violations.append(f"Symlink file rejected: {rel}")
                continue
            try:
                fpath.resolve().relative_to(resolved_root)
            except ValueError:
                violations.append(f"Resolved file escapes handoff root: {rel}")
                continue
            if any(fnmatch.fnmatch(fname, pat) or fnmatch.fnmatch(rel, pat) for pat in policy.forbidden_globs):
                violations.append(f"Forbidden file pattern matched: {rel}")
                continue
            try:
                fsize = fpath.stat().st_size
            except OSError as exc:
                violations.append(f"Cannot stat {rel}: {exc}")
                continue
            total_bytes += fsize
            if total_bytes > max_bytes:
                violations.append(
                    f"Handoff exceeds max_handoff_mb={policy.max_handoff_mb} ({total_bytes} > {max_bytes})"
                )
                break
            files_sha[rel] = compute_file_sha256(fpath)
            if fname.endswith(".safetensors") and policy.check_safetensors_finite:
                safetensors_checked.append(rel)
                hdr_errs = _check_safetensors_header(fpath)
                violations.extend(hdr_errs)
                if not hdr_errs:
                    violations.extend(
                        _check_safetensors_values_finite(fpath, check_rescale=policy.check_weight_rescale_tamper)
                    )

    if policy.require_non_empty_handoff and not files_sha and not violations:
        violations.append("Handoff directory is empty (require_non_empty_handoff=True).")

    return files_sha, total_bytes, safetensors_checked, violations


def seal_handoff_dir(
    handoff_dir: str | Path,
    *,
    stage_name: str,
    merkle_root: str,
    merkle_size: int,
    policy: StageGatePolicy | None = None,
    decision_state: str = "PENDING",
    approval_nonce: str | None = None,
    write_seal_file: bool = True,
) -> HandoffSeal:
    """Scan `handoff_dir` and return a `HandoffSeal` (raising `HandoffViolationError` on any violation)."""
    pol = policy or StageGatePolicy()
    files_sha, total_bytes, st_checked, violations = scan_handoff_dir(handoff_dir, policy=pol)
    if violations:
        raise HandoffViolationError("; ".join(violations))
    composite = canonical_sha256({"stage_name": stage_name, "files_sha256": files_sha})
    seal = HandoffSeal(
        stage_name=stage_name,
        file_count=len(files_sha),
        total_bytes=total_bytes,
        files_sha256=files_sha,
        composite_sha256=composite,
        merkle_root=merkle_root,
        merkle_size=merkle_size,
        decision_state=decision_state,
        approval_nonce=approval_nonce,
        safetensors_checked=tuple(st_checked),
    )
    if write_seal_file:
        atomic_write_json(Path(handoff_dir) / SEAL_FILENAME, seal)
    return seal


def load_handoff_seal(seal_path: str | Path) -> HandoffSeal:
    """Load and validate a persisted `handoff_seal.json`."""
    data = json.loads(Path(seal_path).read_text(encoding="utf-8"))
    return HandoffSeal.model_validate(data)


def verify_handoff_dir(
    handoff_dir: str | Path,
    seal: HandoffSeal,
    *,
    policy: StageGatePolicy | None = None,
) -> list[str]:
    """Verify `handoff_dir` matches `seal` byte-for-byte. Returns empty list iff valid."""
    pol = policy or StageGatePolicy(require_non_empty_handoff=(seal.file_count > 0))
    files_sha, total_bytes, _st, violations = scan_handoff_dir(handoff_dir, policy=pol)
    errors = list(violations)
    expected = seal.files_sha256
    for rel in sorted(set(expected) - set(files_sha)):
        errors.append(f"Missing sealed file: {rel}")
    for rel in sorted(set(files_sha) - set(expected)):
        errors.append(f"Unexpected unsealed file added: {rel}")
    for rel in sorted(set(expected) & set(files_sha)):
        if files_sha[rel] != expected[rel]:
            errors.append(
                f"SHA-256 mismatch for {rel}: expected {expected[rel][:12]}..., got {files_sha[rel][:12]}..."
            )
    if total_bytes != seal.total_bytes:
        errors.append(f"Total byte count mismatch: expected {seal.total_bytes}, got {total_bytes}")
    recomputed = canonical_sha256({"stage_name": seal.stage_name, "files_sha256": files_sha})
    if recomputed != seal.composite_sha256:
        errors.append("Composite SHA-256 mismatch.")
    return errors


def _normalize_tarinfo(member: tarfile.TarInfo) -> tarfile.TarInfo | None:
    if Path(member.name).name == SEAL_FILENAME and member.name.strip("./") == SEAL_FILENAME:
        return None
    if member.issym() or member.islnk():
        raise HandoffViolationError(f"Refusing to pack symlink into handoff.tar: {member.name}")
    member.uid = 0
    member.gid = 0
    member.uname = "root"
    member.gname = "root"
    member.mtime = 0
    return member


def pack_handoff_tar(handoff_dir: str | Path, tar_path: str | Path, seal: HandoffSeal) -> Path:
    """Verify `handoff_dir` against `seal`, then write a reproducible `handoff.tar`."""
    errs = verify_handoff_dir(handoff_dir, seal)
    if errs:
        raise HandoffViolationError("Cannot pack tampered handoff: " + "; ".join(errs))
    dest = Path(tar_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dest, "w") as archive:
        for rel in sorted(seal.files_sha256.keys()):
            src = Path(handoff_dir) / rel
            archive.add(src, arcname=rel, recursive=False, filter=_normalize_tarinfo)
    return dest


def prepare_harbor_task_copy(
    task_dir: str | Path,
    dest_dir: str | Path,
    *,
    handoff_dir: str | Path | None = None,
    seal: HandoffSeal | None = None,
) -> Path:
    """Copy a Harbor task folder without editing the original, injecting verified `handoff.tar`."""
    src = Path(task_dir)
    dest = Path(dest_dir)
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest, symlinks=False, ignore=shutil.ignore_patterns("__pycache__", "solution_frontier"))
    if handoff_dir is not None:
        if seal is None:
            raise HandoffViolationError("Refusing to inject unsealed handoff into Harbor task copy.")
        dockerfile = dest / "environment" / "Dockerfile"
        if not dockerfile.is_file():
            raise FileNotFoundError(f"Harbor chain task requires environment/Dockerfile: {src}")
        pack_handoff_tar(handoff_dir, dest / "environment" / "handoff.tar", seal)
        dockerfile.write_text(dockerfile.read_text(encoding="utf-8").rstrip("\n") + "\n" + _DOCKERFILE_HANDOFF_SNIPPET, encoding="utf-8")
    return dest


def read_notes_preview(handoff_dir: str | Path, *, max_bytes: int = 262_144) -> str:
    """Read optional `notes.md` / `RECIPE.md` from `handoff_dir` bounded by `max_bytes`."""
    root = Path(handoff_dir)
    chunks: list[str] = []
    remaining = max_bytes
    for name in ("notes.md", "RECIPE.md", "recipe.md"):
        p = root / name
        if p.is_file() and not p.is_symlink() and remaining > 0:
            raw = p.read_bytes()[:remaining]
            chunks.append(raw.decode("utf-8", errors="replace"))
            remaining -= len(raw)
    return "\n".join(chunks)


def read_json_optional(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file() or p.is_symlink():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


__all__ = [
    "HandoffSeal",
    "HandoffViolationError",
    "SEAL_FILENAME",
    "load_handoff_seal",
    "pack_handoff_tar",
    "prepare_harbor_task_copy",
    "read_json_optional",
    "read_notes_preview",
    "scan_handoff_dir",
    "seal_handoff_dir",
    "verify_handoff_dir",
]
