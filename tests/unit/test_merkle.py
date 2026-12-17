"""Unit tests for RFC-8785 canonical JSON and RFC-6962 SHA-256 Merkle ledger."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from iwapele.ledger import (
    EMPTY_ROOT_BYTES,
    EMPTY_ROOT_HEX,
    LedgerCorruptionError,
    LedgerInvariantError,
    MerkleLedger,
    canonical_json_bytes,
    canonical_json_str,
    canonical_sha256,
    compute_merkle_root,
    hash_leaf,
    hash_node,
    largest_power_of_two_less_than,
    verify_consistency_proof,
    verify_inclusion_proof,
)


def test_canonical_json_nfc_minus_zero_and_nan_rejection() -> None:
    nfd = "e\u0323\u0300"  # decomposed ẹ̀
    nfc = "ẹ̀"
    obj_a = {"b": -0.0, "a": nfd, "nested": [-0.0, 1]}
    obj_b = {"a": nfc, "b": 0.0, "nested": [0.0, 1]}

    s_a = canonical_json_str(obj_a)
    s_b = canonical_json_str(obj_b)
    assert s_a == s_b
    assert s_a == f'{{"a":"{nfc}","b":0.0,"nested":[0.0,1]}}'
    assert canonical_json_bytes(obj_a) == canonical_json_bytes(obj_b)
    assert canonical_sha256(obj_a) == canonical_sha256(obj_b)

    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="Non-finite float"):
            canonical_json_str({"bad": bad})

    with pytest.raises(ValueError, match="Duplicate key"):
        canonical_json_str({nfd: 1, nfc: 2})


def test_rfc6962_domain_separation_and_no_odd_leaf_duplication() -> None:
    assert compute_merkle_root([]) == EMPTY_ROOT_BYTES
    assert EMPTY_ROOT_HEX == hashlib.sha256(b"").hexdigest()

    l0 = hash_leaf(b"a")
    l1 = hash_leaf(b"b")
    l2 = hash_leaf(b"c")
    assert l0 == hashlib.sha256(b"\x00a").digest()
    assert l0 != hashlib.sha256(b"a").digest()

    assert largest_power_of_two_less_than(2) == 1
    assert largest_power_of_two_less_than(3) == 2
    assert largest_power_of_two_less_than(5) == 4
    assert largest_power_of_two_less_than(8) == 4

    # 3-leaf tree MUST split [0:2], [2:3] and NOT duplicate leaf 2
    root_3 = compute_merkle_root([l0, l1, l2])
    expected_3 = hash_node(hash_node(l0, l1), l2)
    root_4_dup = compute_merkle_root([l0, l1, l2, l2])
    assert root_3 == expected_3
    assert root_3 != root_4_dup


def test_exhaustive_inclusion_and_consistency_proofs() -> None:
    ledger = MerkleLedger()
    for i in range(18):
        ledger.append("ProposalEvent", {"seq": i, "text": f"item_{i}"}, proposal_id=f"p{i}")

    # Test inclusion proofs across all sizes and indices
    sub_ledger = MerkleLedger()
    for n in range(1, 17):
        sub_ledger.append("ProposalEvent", {"seq": n - 1}, proposal_id=f"sub_{n - 1}")
        for idx in range(n):
            proof = sub_ledger.generate_inclusion_proof(idx)
            assert verify_inclusion_proof(
                proof,
                leaf_payload=sub_ledger.entries[idx].leaf_body(),
                expected_root=sub_ledger.root_hash,
            )
            # Tamper check
            assert not verify_inclusion_proof(
                proof,
                leaf_payload={"tampered": True},
                expected_root=sub_ledger.root_hash,
            )
            assert not verify_inclusion_proof(proof, expected_root="0" * 64)

    # Test consistency proofs for all pairs 0 <= old_size <= new_size <= 16
    for new_size in range(0, 17):
        for old_size in range(0, new_size + 1):
            cproof = ledger.generate_consistency_proof(old_size, new_size)
            assert verify_consistency_proof(
                cproof,
                expected_old_root=ledger.get_root_at_size(old_size),
                expected_new_root=ledger.get_root_at_size(new_size),
            )
            if old_size < new_size:
                assert not verify_consistency_proof(cproof, expected_old_root="f" * 64)
                assert not verify_consistency_proof(cproof, expected_new_root="f" * 64)


def test_wal_persistence_replay_and_fail_closed_corruption(tmp_path: Path) -> None:
    wal = tmp_path / "ledger.wal.jsonl"
    ckpt = tmp_path / "ledger.checkpoint.json"

    ledger = MerkleLedger(wal_path=wal, checkpoint_path=ckpt)
    ledger.append("ProposalEvent", {"msg": "first"}, proposal_id="p1")
    ledger.append("Tier1Opinion", {"msg": "second"}, proposal_id="p1")
    expected_root = ledger.root_hash

    replayed = MerkleLedger(wal_path=wal, checkpoint_path=ckpt)
    assert replayed.size == 2
    assert replayed.root_hash == expected_root

    # Truncated trailing record fails closed
    wal_truncated = tmp_path / "truncated.wal.jsonl"
    ckpt_truncated = tmp_path / "truncated.checkpoint.json"
    wal_truncated.write_bytes(wal.read_bytes() + b'{"index":2,"partial":')
    ckpt_truncated.write_text(ckpt.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(LedgerCorruptionError, match="truncated partial trailing record"):
        MerkleLedger(wal_path=wal_truncated, checkpoint_path=ckpt_truncated)

    # Checkpoint root hash mismatch fails closed
    ckpt_bad = tmp_path / "bad.checkpoint.json"
    ckpt_bad.write_text(
        json.dumps({"tree_size": 2, "root_hash": "a" * 64}),
        encoding="utf-8",
    )
    with pytest.raises(LedgerCorruptionError, match="root_hash mismatch"):
        MerkleLedger(wal_path=wal, checkpoint_path=ckpt_bad)

    # Tampered WAL payload fails closed
    wal_tampered = tmp_path / "tampered.wal.jsonl"
    lines = wal.read_text(encoding="utf-8").splitlines()
    rec0 = json.loads(lines[0])
    rec0["payload"]["msg"] = "tampered"
    wal_tampered.write_text("\n".join([json.dumps(rec0), lines[1]]) + "\n", encoding="utf-8")
    with pytest.raises(LedgerCorruptionError, match="Leaf hash mismatch"):
        MerkleLedger(wal_path=wal_tampered, checkpoint_path=ckpt)


def test_objection_disposition_invariants() -> None:
    ledger = MerkleLedger()
    ledger.append("ProposalEvent", {"action": "deploy"}, proposal_id="p_crit")
    ledger.append(
        "MinorityDissent",
        {"dissent_id": "d1", "severity": "CRITICAL"},
        proposal_id="p_crit",
    )

    # Unresolved dissent forbids ratification
    with pytest.raises(LedgerInvariantError, match="Unresolved MinorityDissent"):
        ledger.append("RatificationDecision", {"status": "RATIFIED"}, proposal_id="p_crit")

    # CRITICAL dissent forbids ACCEPTED_NONCRITICAL_UNANIMOUS
    with pytest.raises(LedgerInvariantError, match="CRITICAL dissent"):
        ledger.append(
            "DissentDisposition",
            {"dissent_id": "d1", "disposition": "ACCEPTED_NONCRITICAL_UNANIMOUS"},
            proposal_id="p_crit",
        )

    # CONFIRMED_VETO strictly forbids RATIFIED and mandates VETOED
    ledger.append(
        "DissentDisposition",
        {"dissent_id": "d1", "disposition": "CONFIRMED_VETO"},
        proposal_id="p_crit",
    )
    with pytest.raises(LedgerInvariantError, match="CONFIRMED_VETO"):
        ledger.append("RatificationDecision", {"status": "RATIFIED"}, proposal_id="p_crit")
    ledger.append("VetoDecision", {"status": "VETOED"}, proposal_id="p_crit")

    # HIGH dissent CAN use ACCEPTED_NONCRITICAL_UNANIMOUS and ratify
    ledger.append("ProposalEvent", {"action": "read"}, proposal_id="p_high")
    ledger.append(
        "MinorityDissent",
        {"dissent_id": "d2", "severity": "HIGH"},
        proposal_id="p_high",
    )
    ledger.append(
        "DissentDisposition",
        {"dissent_id": "d2", "disposition": "ACCEPTED_NONCRITICAL_UNANIMOUS"},
        proposal_id="p_high",
    )
    ratified = ledger.append("RatificationDecision", {"status": "RATIFIED"}, proposal_id="p_high")
    assert ratified.event_type == "RatificationDecision"

    # ACCEPTED_LOW_RISK_HUMAN_SIGNED requires BOTH verified=True AND non-empty nonce
    ledger.append("ProposalEvent", {"action": "override"}, proposal_id="p_sig")
    ledger.append(
        "MinorityDissent",
        {"dissent_id": "d_sig", "severity": "CRITICAL"},
        proposal_id="p_sig",
    )
    with pytest.raises(LedgerInvariantError, match="human_signature_verified=True"):
        ledger.append(
            "DissentDisposition",
            {
                "dissent_id": "d_sig",
                "disposition": "ACCEPTED_LOW_RISK_HUMAN_SIGNED",
                "human_signature_verified": False,
                "human_signature_nonce": "non-empty-nonce",
            },
            proposal_id="p_sig",
        )
    with pytest.raises(LedgerInvariantError, match="human_signature_verified=True"):
        ledger.append(
            "DissentDisposition",
            {
                "dissent_id": "d_sig",
                "disposition": "ACCEPTED_LOW_RISK_HUMAN_SIGNED",
                "human_signature_verified": True,
                "human_signature_nonce": "",
            },
            proposal_id="p_sig",
        )
    ledger.append(
        "DissentDisposition",
        {
            "dissent_id": "d_sig",
            "disposition": "ACCEPTED_LOW_RISK_HUMAN_SIGNED",
            "human_signature_verified": True,
            "human_signature_nonce": "valid-nonce-123",
        },
        proposal_id="p_sig",
    )
    ratified_sig = ledger.append(
        "RatificationDecision", {"status": "RATIFIED"}, proposal_id="p_sig"
    )
    assert ratified_sig.event_type == "RatificationDecision"
