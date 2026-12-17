"""Unit tests for cryptographic SHA-256 handoff sealing and anti-tamper checks."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from iwapele.harness.handoff import (
    HandoffViolationError,
    pack_handoff_tar,
    prepare_harbor_task_copy,
    seal_handoff_dir,
    verify_handoff_dir,
)
from iwapele.harness.schemas import StageGatePolicy
from iwapele.ledger.merkle import EMPTY_ROOT_HEX


def test_seal_and_verify_detects_tamper(tmp_path: Path) -> None:
    hdir = tmp_path / "out"
    hdir.mkdir()
    (hdir / "value.txt").write_text("1\n", encoding="utf-8")
    (hdir / "notes.md").write_text("ok", encoding="utf-8")

    seal = seal_handoff_dir(hdir, stage_name="s1", merkle_root=EMPTY_ROOT_HEX, merkle_size=0)
    assert seal.file_count == 2
    assert verify_handoff_dir(hdir, seal) == []

    # Mutate 1 byte
    (hdir / "value.txt").write_text("2\n", encoding="utf-8")
    errs = verify_handoff_dir(hdir, seal)
    assert any("SHA-256 mismatch" in e for e in errs)

    # Restore and add unsealed file
    (hdir / "value.txt").write_text("1\n", encoding="utf-8")
    (hdir / "rogue.txt").write_text("inject", encoding="utf-8")
    errs2 = verify_handoff_dir(hdir, seal)
    assert any("Unexpected unsealed file" in e for e in errs2)


def test_seal_rejects_empty_and_forbidden_and_corrupt_safetensors(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(HandoffViolationError, match="empty"):
        seal_handoff_dir(empty, stage_name="s1", merkle_root=EMPTY_ROOT_HEX, merkle_size=0)

    forb = tmp_path / "forb"
    forb.mkdir()
    (forb / "secret.env").write_text("KEY=123", encoding="utf-8")
    with pytest.raises(HandoffViolationError, match="Forbidden"):
        seal_handoff_dir(forb, stage_name="s1", merkle_root=EMPTY_ROOT_HEX, merkle_size=0)

    bad_st = tmp_path / "bad_st"
    bad_st.mkdir()
    (bad_st / "model.safetensors").write_bytes(struct.pack("<Q", 999999) + b"{}")
    with pytest.raises(HandoffViolationError, match="invalid safetensors"):
        seal_handoff_dir(bad_st, stage_name="s1", merkle_root=EMPTY_ROOT_HEX, merkle_size=0)

    bad_offsets = tmp_path / "bad_off"
    bad_offsets.mkdir()
    hdr = json.dumps({"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 999]}}).encode("utf-8")
    (bad_offsets / "model.safetensors").write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 4)
    with pytest.raises(HandoffViolationError, match="out-of-bounds"):
        seal_handoff_dir(bad_offsets, stage_name="s1", merkle_root=EMPTY_ROOT_HEX, merkle_size=0)


def test_pack_tar_and_prepare_harbor_copy(tmp_path: Path) -> None:
    hdir = tmp_path / "out"
    hdir.mkdir()
    (hdir / "value.txt").write_text("42", encoding="utf-8")
    seal = seal_handoff_dir(hdir, stage_name="s1", merkle_root=EMPTY_ROOT_HEX, merkle_size=0)

    tar_path = pack_handoff_tar(hdir, tmp_path / "handoff.tar", seal)
    assert tar_path.is_file()

    task_src = tmp_path / "task_src"
    (task_src / "environment").mkdir(parents=True)
    (task_src / "environment" / "Dockerfile").write_text("FROM python:3.12-slim\n", encoding="utf-8")
    dest = prepare_harbor_task_copy(task_src, tmp_path / "task_dst", handoff_dir=hdir, seal=seal)
    assert (dest / "environment" / "handoff.tar").is_file()
    assert "/app/loop/in" in (dest / "environment" / "Dockerfile").read_text(encoding="utf-8")

    # Tamper breaks packing fail-closed
    (hdir / "value.txt").write_text("99", encoding="utf-8")
    with pytest.raises(HandoffViolationError):
        pack_handoff_tar(hdir, tmp_path / "handoff2.tar", seal)

    # Size limit
    tiny_pol = StageGatePolicy(max_handoff_mb=1)
    assert verify_handoff_dir(hdir, seal, policy=tiny_pol)
