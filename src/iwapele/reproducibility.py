"""Deterministic seeding, environment manifest capture, and atomic fsync writers."""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import random
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


def seed_everything(seed: int = 42, deterministic: bool = True) -> dict[str, Any]:
    """Deterministically seed Python `random`, `numpy`, and optional `torch`."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)

    torch_seeded = False
    cuda_available = False
    try:
        import torch  # type: ignore[import-not-found]

        torch.manual_seed(seed)
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.use_deterministic_algorithms(True, warn_only=True)
            if hasattr(torch.backends, "cudnn"):
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
        torch_seeded = True
    except ImportError:
        pass

    return {
        "seed": seed,
        "deterministic": deterministic,
        "torch_seeded": torch_seeded,
        "cuda_available": cuda_available,
    }


def _safe_pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git_head_sha(cwd: Path | None = None) -> str | None:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if res.returncode == 0:
            sha = res.stdout.strip()
            return sha or None
    except (OSError, subprocess.SubprocessError):
        pass
    return None


class EnvironmentManifest(BaseModel):
    """Serializable snapshot of hardware, OS, library versions, and config hash."""

    model_config = ConfigDict(extra="forbid")

    created_utc: str
    seed: int
    profile: str
    config_sha256: str | None = None
    python_version: str
    platform: str
    machine: str
    cpu_count: int | None
    cuda_available: bool
    cuda_device_count: int
    cuda_device_names: list[str] = Field(default_factory=list)
    git_commit: str | None = None
    packages: dict[str, str | None] = Field(default_factory=dict)


def capture_environment_manifest(
    seed: int = 42,
    config_sha256: str | None = None,
    repo_root: str | Path | None = None,
) -> EnvironmentManifest:
    """Capture runtime environment metadata for reproducibility manifests."""
    cuda_available = False
    cuda_count = 0
    cuda_names: list[str] = []
    try:
        import torch  # type: ignore[import-not-found]

        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            cuda_count = int(torch.cuda.device_count())
            cuda_names = [torch.cuda.get_device_name(i) for i in range(cuda_count)]
    except ImportError:
        pass

    tracked_pkgs = (
        "pydantic",
        "pyyaml",
        "cryptography",
        "jsonschema",
        "numpy",
        "scipy",
        "scikit-learn",
        "torch",
        "transformers",
        "accelerate",
        "peft",
        "datasets",
        "safetensors",
        "pymc",
        "arviz",
    )
    pkg_versions = {pkg: _safe_pkg_version(pkg) for pkg in tracked_pkgs}

    return EnvironmentManifest(
        created_utc=datetime.now(UTC).isoformat(),
        seed=seed,
        profile="profile_a_gpu" if cuda_available else "profile_b_cpu",
        config_sha256=config_sha256,
        python_version=sys.version.split()[0],
        platform=platform.platform(),
        machine=platform.machine(),
        cpu_count=os.cpu_count(),
        cuda_available=cuda_available,
        cuda_device_count=cuda_count,
        cuda_device_names=cuda_names,
        git_commit=_git_head_sha(Path(repo_root) if repo_root else None),
        packages=pkg_versions,
    )


def atomic_write_bytes(path: str | Path, data: bytes) -> Path:
    """Atomically write bytes to `path` with `flush()` + `os.fsync()` + `os.replace()`."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(target.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def atomic_write_json(path: str | Path, payload: Any, indent: int = 2) -> Path:
    """Serialize `payload` (dict or Pydantic BaseModel) and write atomically with fsync."""
    obj = payload.model_dump(mode="json") if isinstance(payload, BaseModel) else payload
    encoded = (
        json.dumps(obj, indent=indent, ensure_ascii=False, sort_keys=True, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    return atomic_write_bytes(path, encoded)


def atomic_append_jsonl(path: str | Path, record: Any) -> Path:
    """Append a single JSONL record and fsync the file descriptor before returning."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    obj = record.model_dump(mode="json") if isinstance(record, BaseModel) else record
    line = (
        json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    with open(target, "ab") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())
    return target


__all__ = [
    "EnvironmentManifest",
    "atomic_append_jsonl",
    "atomic_write_bytes",
    "atomic_write_json",
    "capture_environment_manifest",
    "seed_everything",
]
