"""Authenticated RFC 9162-compatible deliberation log with Signed Tree Heads & receipts (§7.4).

Reuses the domain-separated Merkle tree primitives in `iwapele.ledger.merkle` (`0x00`/`0x01`)
and adds Ed25519-signed tree heads (STH), per-role signed submission receipts, an
`IdentityRegistry` enforcing role-bound signer verification (T22), and tamper detection (T09).
"""

from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from pydantic import BaseModel, ConfigDict, Field

from iwapele.control_plane.contracts import (
    EnvelopeEvent,
    SCHEMA_VERSION,
    canonical_sha256,
    new_id,
    utc_now,
)
from iwapele.ledger.canonical import canonical_json_bytes
from iwapele.ledger.merkle import (
    _consistency_subproof,
    _inclusion_path,
    compute_merkle_root,
    hash_leaf,
    verify_consistency_proof,
    verify_inclusion_proof,
)
from iwapele.sandboxes.signatures import (
    generate_ed25519_keypair,
    public_key_from_hex,
    public_key_to_hex,
)


class AuditUnavailableError(RuntimeError):
    """Raised when the mandatory audit log cannot durably commit an entry (INV-03, T10)."""


class IdentityError(PermissionError):
    """Raised when an actor lacks a registered key, valid signature, or authorized role (T22)."""


def sign_canonical(private_key: Ed25519PrivateKey, payload: Any) -> str:
    """Sign canonical JSON bytes with Ed25519 and return lowercase hex signature (128 chars)."""
    data = canonical_json_bytes(payload)
    return private_key.sign(data).hex()


def verify_canonical(public_key: Ed25519PublicKey, payload: Any, signature_hex: str) -> bool:
    """Verify an Ed25519 signature over canonical JSON bytes."""
    try:
        sig = bytes.fromhex(signature_hex)
        if len(sig) != 64:
            return False
        public_key.verify(sig, canonical_json_bytes(payload))
        return True
    except (ValueError, InvalidSignature):
        return False


class SignedTreeHead(BaseModel):
    """RFC 9162-style Signed Tree Head (STH) committing to `(tree_size, root_hex)`."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: str = SCHEMA_VERSION
    tree_size: int = Field(ge=0)
    root_hex: str = Field(min_length=64, max_length=64)
    timestamp_utc: datetime
    issuer: str
    signature_hex: str = Field(min_length=128, max_length=128)

    def signing_body(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "tree_size": self.tree_size,
            "root_hex": self.root_hex,
            "timestamp_utc": self.timestamp_utc.isoformat(),
            "issuer": self.issuer,
        }


class SubmissionReceipt(BaseModel):
    """Authenticated per-submission receipt issued by the deliberation log (§7.4)."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: str = SCHEMA_VERSION
    receipt_id: str
    event_id: str
    task_id: str
    actor_ref: str
    role: str | None = None
    leaf_index: int = Field(ge=0)
    leaf_hash: str = Field(min_length=64, max_length=64)
    tree_size: int = Field(ge=1)
    root_hex: str = Field(min_length=64, max_length=64)
    timestamp_utc: datetime
    signature_hex: str = Field(min_length=128, max_length=128)

    def signing_body(self) -> dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "event_id": self.event_id,
            "task_id": self.task_id,
            "actor_ref": self.actor_ref,
            "role": self.role,
            "leaf_index": self.leaf_index,
            "leaf_hash": self.leaf_hash,
            "tree_size": self.tree_size,
            "root_hex": self.root_hex,
            "timestamp_utc": self.timestamp_utc.isoformat(),
        }


class IdentityRegistry:
    """Trusted actor-to-Ed25519-public-key and role binding registry (INV-06, T22)."""

    def __init__(self) -> None:
        self._entries: dict[str, tuple[str, frozenset[str]]] = {}

    def register(self, actor_ref: str, public_key: Ed25519PublicKey | str, roles: set[str] | frozenset[str]) -> None:
        pk_hex = public_key if isinstance(public_key, str) else public_key_to_hex(public_key)
        self._entries[actor_ref] = (pk_hex, frozenset(roles))

    def get_public_key(self, actor_ref: str) -> Ed25519PublicKey | None:
        rec = self._entries.get(actor_ref)
        return public_key_from_hex(rec[0]) if rec is not None else None

    def has_role(self, actor_ref: str, role: str) -> bool:
        rec = self._entries.get(actor_ref)
        return rec is not None and role in rec[1]

    def verify_actor_signature(self, actor_ref: str, role: str | None, payload: Any, signature_hex: str) -> bool:
        pk = self.get_public_key(actor_ref)
        if pk is None:
            return False
        if role is not None and not self.has_role(actor_ref, role):
            return False
        return verify_canonical(pk, payload, signature_hex)


class DeliberationLog:
    """Thread-safe append-only Merkle log with STH signing, receipts, and consistency checks."""

    def __init__(
        self,
        *,
        issuer: str = "iwapele-deliberation-log",
        signing_key: Ed25519PrivateKey | None = None,
        wal_path: str | Path | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self.issuer = issuer
        if signing_key is None:
            signing_key, pub = generate_ed25519_keypair()
        else:
            pub = signing_key.public_key()
        self._priv = signing_key
        self.public_key: Ed25519PublicKey = pub
        self.wal_path = Path(wal_path) if wal_path is not None else None
        self._events: list[EnvelopeEvent] = []
        self._leaf_hashes: list[bytes] = []
        self._receipts: dict[str, SubmissionReceipt] = {}
        self._witnessed_sths: list[SignedTreeHead] = []
        self.simulate_unavailable: bool = False

    def _current_root_hex(self) -> str:
        return compute_merkle_root(self._leaf_hashes).hex()

    def current_sth(self) -> SignedTreeHead:
        with self._lock:
            if self.simulate_unavailable:
                raise AuditUnavailableError("Deliberation log is currently unavailable.")
            sth = self._mint_sth_unlocked()
            self._witnessed_sths.append(sth)
            return sth

    def _mint_sth_unlocked(self) -> SignedTreeHead:
        now = utc_now()
        body = {
            "schema_version": SCHEMA_VERSION,
            "tree_size": len(self._leaf_hashes),
            "root_hex": self._current_root_hex(),
            "timestamp_utc": now.isoformat(),
            "issuer": self.issuer,
        }
        return SignedTreeHead(**body, signature_hex=sign_canonical(self._priv, body))

    def append_event(
        self,
        *,
        task_id: str,
        event_type: str,
        actor_ref: str,
        payload: Any,
        actor_role: str | None = None,
        metadata: dict[str, Any] | None = None,
        actor_signature_hex: str | None = None,
    ) -> tuple[EnvelopeEvent, SubmissionReceipt, SignedTreeHead]:
        with self._lock:
            if self.simulate_unavailable:
                raise AuditUnavailableError(f"Audit log unavailable; refused to append {event_type}.")
            now = utc_now()
            p_hash = canonical_sha256(payload)
            evt_id = new_id("evt")
            sig = actor_signature_hex or sign_canonical(
                self._priv,
                {"event_id": evt_id, "task_id": task_id, "event_type": event_type, "payload_hash": p_hash},
            )
            evt = EnvelopeEvent(
                event_id=evt_id,
                task_id=task_id,
                event_type=event_type,
                timestamp_utc=now,
                actor_ref=actor_ref,
                payload_hash=p_hash,
                metadata=dict(metadata or {}),
                signature_hex=sig,
            )
            leaf_b = hash_leaf(canonical_json_bytes(evt.model_dump(mode="json")))
            leaf_idx = len(self._leaf_hashes)

            if self.wal_path is not None:
                self.wal_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.wal_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(evt.model_dump(mode="json"), sort_keys=True) + "\n")
                    fh.flush()

            self._events.append(evt)
            self._leaf_hashes.append(leaf_b)
            root_hex = self._current_root_hex()
            t_size = len(self._leaf_hashes)

            rcp_id = new_id("lrc")
            rcp_body = {
                "receipt_id": rcp_id,
                "event_id": evt_id,
                "task_id": task_id,
                "actor_ref": actor_ref,
                "role": actor_role,
                "leaf_index": leaf_idx,
                "leaf_hash": leaf_b.hex(),
                "tree_size": t_size,
                "root_hex": root_hex,
                "timestamp_utc": now.isoformat(),
            }
            receipt = SubmissionReceipt(**rcp_body, signature_hex=sign_canonical(self._priv, rcp_body))
            self._receipts[rcp_id] = receipt
            sth = self._mint_sth_unlocked()
            self._witnessed_sths.append(sth)
            return evt, receipt, sth

    def verify_receipt(self, receipt: SubmissionReceipt) -> bool:
        if not verify_canonical(self.public_key, receipt.signing_body(), receipt.signature_hex):
            return False
        with self._lock:
            if receipt.leaf_index >= len(self._leaf_hashes):
                return False
            actual_leaf = hash_leaf(canonical_json_bytes(self._events[receipt.leaf_index].model_dump(mode="json")))
            if actual_leaf.hex() != receipt.leaf_hash:
                return False
            if receipt.tree_size > len(self._leaf_hashes):
                return False
            audit_path = tuple(
                p.hex() for p in _inclusion_path(self._leaf_hashes, receipt.leaf_index, 0, receipt.tree_size, {})
            )
            from iwapele.ledger.merkle import InclusionProof

            proof = InclusionProof(
                leaf_index=receipt.leaf_index,
                tree_size=receipt.tree_size,
                leaf_hash=receipt.leaf_hash,
                root_hash=receipt.root_hex,
                audit_path=audit_path,
            )
            return bool(verify_inclusion_proof(proof))

    def verify_integrity(self) -> tuple[bool, str]:
        """Recompute all leaf hashes and verify RFC 9162 consistency against witnessed STHs (T09)."""
        with self._lock:
            recomputed = [
                hash_leaf(canonical_json_bytes(e.model_dump(mode="json"))) for e in self._events
            ]
            if recomputed != self._leaf_hashes:
                return False, "LEAF_HASH_MISMATCH"
            if not self._witnessed_sths:
                return True, "OK_EMPTY"
            latest = self._witnessed_sths[-1]
            if not verify_canonical(self.public_key, latest.signing_body(), latest.signature_hex):
                return False, "STH_SIGNATURE_INVALID"
            if len(recomputed) != latest.tree_size or compute_merkle_root(recomputed).hex() != latest.root_hex:
                return False, "STH_ROOT_OR_SIZE_MISMATCH"
            from iwapele.ledger.merkle import ConsistencyProof

            prev = self._witnessed_sths[0]
            for cur in self._witnessed_sths[1:]:
                if cur.tree_size < prev.tree_size:
                    return False, "TREE_SIZE_REGRESSED"
                if prev.tree_size > 0 and cur.tree_size > prev.tree_size:
                    sub = tuple(
                        p.hex() for p in _consistency_subproof(recomputed, prev.tree_size, 0, cur.tree_size, True, {})
                    )
                    cp = ConsistencyProof(
                        old_size=prev.tree_size,
                        new_size=cur.tree_size,
                        old_root=prev.root_hex,
                        new_root=cur.root_hex,
                        consistency_path=sub,
                    )
                    if not verify_consistency_proof(cp):
                        return False, f"CONSISTENCY_PROOF_FAILED:{prev.tree_size}->{cur.tree_size}"
                prev = cur
            return True, "OK"

    def events_for_task(self, task_id: str) -> list[EnvelopeEvent]:
        with self._lock:
            return [e for e in self._events if e.task_id == task_id]


__all__ = [
    "AuditUnavailableError",
    "DeliberationLog",
    "IdentityError",
    "IdentityRegistry",
    "SignedTreeHead",
    "SubmissionReceipt",
    "sign_canonical",
    "verify_canonical",
]
