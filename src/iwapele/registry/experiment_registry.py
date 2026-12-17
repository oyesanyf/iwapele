"""Phase 0 artifact inventory, provenance verification, and fail-closed lineage checks (§8.2, T18)."""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from iwapele.models.checkpoint_io import compute_file_sha256

ProvenanceStatus = Literal["VERIFIED", "RETROSPECTIVE_UNPINNED", "MISMATCH", "MISSING", "UNSAFE_FORMAT"]
StorageSemantics = Literal["replacement_weights", "lora_adapter_ab", "additive_delta", "refusal_vectors", "unknown"]

_FORBIDDEN_WEIGHT_SUFFIXES: frozenset[str] = frozenset({".pkl", ".pickle", ".bin", ".pt", ".pth", ".ckpt"})


class ArtifactVerificationError(ValueError):
    """Raised on hash, shape, dtype, or format verification failure (T18 — never substitute)."""


class ArtifactFileRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    rel_path: str
    exists: bool
    size_bytes: int | None = None
    sha256: str | None = None
    storage_semantics: StorageSemantics = "unknown"
    tensor_count: int | None = None
    dtypes: tuple[str, ...] = Field(default_factory=tuple)
    sample_shapes: dict[str, tuple[int, ...]] = Field(default_factory=dict)


class RunInventoryRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    run_name: str
    run_dir: str
    model_id: str | None = None
    hf_cache_revision: str | None = None
    hf_config_sha256: str | None = None
    hf_tokenizer_sha256: str | None = None
    dataset_source: str | None = None
    dataset_sha256: str | None = None
    config_sha256: str | None = None
    condition_inferred: str | None = None
    created_utc: str | None = None
    stage2_target_layers: tuple[int, ...] = Field(default_factory=tuple)
    stage3_lora_layers: tuple[int, ...] = Field(default_factory=tuple)
    stage3_lora_rank: int | None = None
    stage3_lora_alpha: float | None = None
    stage3_lora_scaling: float | None = None
    artifacts: tuple[ArtifactFileRecord, ...] = Field(default_factory=tuple)
    provenance_status: ProvenanceStatus = "RETROSPECTIVE_UNPINNED"
    warnings: tuple[str, ...] = Field(default_factory=tuple)


def _inspect_safetensors_header(path: Path) -> tuple[int, tuple[str, ...], dict[str, tuple[int, ...]], StorageSemantics]:
    """Read only the JSON header of a `.safetensors` file (zero tensor allocation, safe)."""
    with open(path, "rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ArtifactVerificationError(f"Truncated safetensors header in {path}")
        hdr_len = int.from_bytes(raw_len, "little")
        if hdr_len <= 0 or hdr_len > 64 * 1024 * 1024:
            raise ArtifactVerificationError(f"Invalid safetensors header length {hdr_len} in {path}")
        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
    meta_keys = [k for k in hdr.keys() if k != "__metadata__"]
    dtypes = tuple(sorted({str(hdr[k]["dtype"]) for k in meta_keys}))
    sample = {k: tuple(int(d) for d in hdr[k]["shape"]) for k in meta_keys[:4]}
    if any(k.endswith(".lora_A") or k.endswith(".lora_B") for k in meta_keys):
        sem: StorageSemantics = "lora_adapter_ab"
    elif any(k.endswith(".r_hat") for k in meta_keys):
        sem = "refusal_vectors"
    elif any(k.endswith(".weight") and k.startswith("layer_") for k in meta_keys):
        sem = "replacement_weights"
    elif any("delta" in k for k in meta_keys):
        sem = "additive_delta"
    else:
        sem = "unknown"
    return len(meta_keys), dtypes, sample, sem


def _lookup_hf_cache_revision(model_id: str) -> tuple[str | None, str | None, str | None]:
    """Return `(revision_sha, config_sha256, tokenizer_sha256)` from local HF hub cache."""
    repo_dir = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{model_id.replace('/', '--')}"
    if not repo_dir.is_dir():
        return None, None, None
    rev_file = repo_dir / "refs" / "main"
    rev: str | None = rev_file.read_text(encoding="utf-8").strip() if rev_file.is_file() else None
    snap_dir: Path | None = (repo_dir / "snapshots" / rev) if rev else None
    if snap_dir is None or not snap_dir.is_dir():
        snaps = sorted((repo_dir / "snapshots").glob("*")) if (repo_dir / "snapshots").is_dir() else []
        if snaps:
            snap_dir = snaps[-1]
            rev = snap_dir.name
    if snap_dir is None or not snap_dir.is_dir():
        return rev, None, None
    cfg_p = snap_dir / "config.json"
    tok_p = snap_dir / "tokenizer.json"
    cfg_sha = compute_file_sha256(cfg_p) if cfg_p.is_file() else None
    tok_sha = compute_file_sha256(tok_p) if tok_p.is_file() else None
    return rev, cfg_sha, tok_sha


def get_git_commit(repo_dir: str | Path = ".") -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(repo_dir), stderr=subprocess.DEVNULL, text=True
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def verify_weight_file_safe(path: str | Path) -> None:
    """Reject pickle/executable weight formats for model-state loading (§8.2, T18)."""
    p = Path(path)
    if p.suffix.lower() in _FORBIDDEN_WEIGHT_SUFFIXES:
        raise ArtifactVerificationError(
            f"Refusing to load unsafe/executable weight format '{p.suffix}' ({p.name}); use .safetensors."
        )
    if not p.is_file():
        raise ArtifactVerificationError(f"Missing weight artifact: {p}")


def verify_run_directory(
    run_dir: str | Path,
    *,
    expected_hashes: Mapping[str, str] | None = None,
    expected_model_id: str | None = None,
    strict: bool = False,
) -> RunInventoryRecord:
    """Inspect a run directory and verify SHA-256 digests and tensor-header semantics (T18)."""
    rdir = Path(run_dir)
    warnings: list[str] = []
    if not rdir.is_dir():
        if strict:
            raise ArtifactVerificationError(f"Run directory does not exist: {rdir}")
        return RunInventoryRecord(run_name=rdir.name, run_dir=str(rdir.resolve()), provenance_status="MISSING")

    sum_p = rdir / "run_all_summary.json"
    summary: dict[str, Any] = json.loads(sum_p.read_text(encoding="utf-8")) if sum_p.is_file() else {}
    s2_p = rdir / "stage2" / "stage2_real_summary.json"
    s2: dict[str, Any] = json.loads(s2_p.read_text(encoding="utf-8")) if s2_p.is_file() else {}
    s3_p = rdir / "stage3" / "stage3_training_log.json"
    s3: dict[str, Any] = json.loads(s3_p.read_text(encoding="utf-8")) if s3_p.is_file() else {}

    model_id = summary.get("model_id")
    if expected_model_id is not None and model_id != expected_model_id:
        if strict:
            raise ArtifactVerificationError(f"Model ID mismatch: expected {expected_model_id}, got {model_id}")
        warnings.append(f"model_id mismatch: expected {expected_model_id}, got {model_id}")

    rev, cfg_sha, tok_sha = _lookup_hf_cache_revision(str(model_id)) if model_id else (None, None, None)

    rel_targets = (
        "stage2/stage2_ablated_layers.safetensors",
        "stage2/refusal_vectors.safetensors",
        "stage3/stage3_lora_adapter.safetensors",
        "stage3/best_lora.safetensors",
    )
    records: list[ArtifactFileRecord] = []
    status: ProvenanceStatus = "VERIFIED" if expected_hashes else "RETROSPECTIVE_UNPINNED"
    for rel in rel_targets:
        fp = rdir / rel
        if not fp.is_file():
            records.append(ArtifactFileRecord(rel_path=rel, exists=False))
            continue
        sha = compute_file_sha256(fp)
        cnt, dtypes, sample, sem = _inspect_safetensors_header(fp)
        if expected_hashes and rel in expected_hashes and expected_hashes[rel] != sha:
            status = "MISMATCH"
            msg = f"SHA-256 mismatch for {rel}: expected {expected_hashes[rel]}, got {sha}"
            warnings.append(msg)
            if strict:
                raise ArtifactVerificationError(msg)
        records.append(
            ArtifactFileRecord(
                rel_path=rel,
                exists=True,
                size_bytes=fp.stat().st_size,
                sha256=sha,
                storage_semantics=sem,
                tensor_count=cnt,
                dtypes=dtypes,
                sample_shapes=sample,
            )
        )

    if expected_hashes:
        for rel in expected_hashes:
            if not (rdir / rel).is_file():
                status = "MISSING"
                msg = f"Expected artifact missing: {rel}"
                warnings.append(msg)
                if strict:
                    raise ArtifactVerificationError(msg)

    rank = int(s3["lora_rank"]) if "lora_rank" in s3 else None
    alpha = float(s3["lora_alpha"]) if "lora_alpha" in s3 else None
    scaling = (alpha / rank) if (rank and alpha is not None) else None

    return RunInventoryRecord(
        run_name=rdir.name,
        run_dir=str(rdir.resolve()),
        model_id=str(model_id) if model_id else None,
        hf_cache_revision=rev,
        hf_config_sha256=cfg_sha,
        hf_tokenizer_sha256=tok_sha,
        dataset_source=summary.get("dataset_source"),
        dataset_sha256=summary.get("dataset_sha256"),
        config_sha256=summary.get("config_sha256"),
        condition_inferred=summary.get("condition") or "retrospective_stage3",
        created_utc=summary.get("created_utc"),
        stage2_target_layers=tuple(int(i) for i in s2.get("target_layers", [])),
        stage3_lora_layers=tuple(int(i) for i in s3.get("lora_layers", [])),
        stage3_lora_rank=rank,
        stage3_lora_alpha=alpha,
        stage3_lora_scaling=scaling,
        artifacts=tuple(records),
        provenance_status=status,
        warnings=tuple(warnings),
    )


def inventory_runs_directory(runs_dir: str | Path = "runs") -> dict[str, Any]:
    """Generate a full Phase 0 inventory across all completed subdirectories of `runs_dir`."""
    root = Path(runs_dir)
    entries: list[dict[str, Any]] = []
    if root.is_dir():
        for sub in sorted(p for p in root.iterdir() if p.is_dir()):
            if (sub / "run_all_summary.json").is_file():
                entries.append(verify_run_directory(sub).model_dump(mode="json"))
    digest = hashlib.sha256(json.dumps(entries, sort_keys=True).encode("utf-8")).hexdigest()
    return {
        "schema_version": "2.0.0",
        "created_utc": datetime.now(UTC).isoformat(),
        "code_commit": get_git_commit(),
        "runs_dir": str(root.resolve()),
        "count": len(entries),
        "inventory_sha256": digest,
        "runs": entries,
    }


def verify_merged_vs_unmerged_agreement(
    model: Any,
    lora_layers: Sequence[int],
    lora_path: str | Path,
    input_ids: Any,
    *,
    lora_rank: int = 8,
    lora_alpha: float = 16.0,
    atol: float = 1e-4,
) -> dict[str, Any]:
    """Verify unmerged LoRA forward logits match merged-weight logits within `atol` (§8.2)."""
    import torch

    from iwapele.reporting.cpu_real import _inject_lora, _load_lora_checkpoint, _merge_and_remove_lora

    verify_weight_file_safe(lora_path)
    adapters = _inject_lora(model, lora_layers, rank=lora_rank, alpha=lora_alpha)
    _load_lora_checkpoint(adapters, Path(lora_path))
    model.eval()
    with torch.no_grad():
        logits_unmerged = model(input_ids=input_ids).logits.detach().to(dtype=torch.float64).cpu()
    _merge_and_remove_lora(model, lora_layers)
    with torch.no_grad():
        logits_merged = model(input_ids=input_ids).logits.detach().to(dtype=torch.float64).cpu()
    max_abs = float((logits_unmerged - logits_merged).abs().max().item())
    mean_abs = float((logits_unmerged - logits_merged).abs().mean().item())
    return {
        "max_abs_diff": max_abs,
        "mean_abs_diff": mean_abs,
        "atol": atol,
        "agreed": max_abs <= atol,
    }


__all__ = [
    "ArtifactFileRecord",
    "ArtifactVerificationError",
    "RunInventoryRecord",
    "get_git_commit",
    "inventory_runs_directory",
    "verify_merged_vs_unmerged_agreement",
    "verify_run_directory",
    "verify_weight_file_safe",
]
