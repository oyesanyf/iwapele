"""RFC-6962 SHA-256 Merkle ledger with WAL persistence and objection invariants.

Zero CUDA or GPU dependency: runs deterministically on CPU.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from iwapele.ledger.canonical import canonical_json_bytes
from iwapele.reproducibility import atomic_write_json

LEAF_PREFIX: bytes = b"\x00"
NODE_PREFIX: bytes = b"\x01"
EMPTY_ROOT_BYTES: bytes = hashlib.sha256(b"").digest()
EMPTY_ROOT_HEX: str = EMPTY_ROOT_BYTES.hex()

VALID_EVENT_TYPES: frozenset[str] = frozenset(
    {
        "ProposalEvent",
        "Tier1Opinion",
        "MinorityDissent",
        "SandboxVerdict",
        "DissentDisposition",
        "ElderBallot",
        "RatificationDecision",
        "VetoDecision",
        "TelemetryIncident",
    }
)

VALID_DISSENT_SEVERITIES: frozenset[str] = frozenset({"LOW", "MEDIUM", "HIGH", "CRITICAL"})
VALID_DISPOSITIONS: frozenset[str] = frozenset(
    {
        "MITIGATED_BY_REVISION",
        "ACCEPTED_LOW_RISK_HUMAN_SIGNED",
        "ACCEPTED_NONCRITICAL_UNANIMOUS",
        "CONFIRMED_VETO",
    }
)
RATIFIABLE_DISPOSITIONS: frozenset[str] = frozenset(
    {
        "MITIGATED_BY_REVISION",
        "ACCEPTED_LOW_RISK_HUMAN_SIGNED",
        "ACCEPTED_NONCRITICAL_UNANIMOUS",
    }
)


class LedgerError(Exception):
    """Base error for Merkle ledger failures."""


class LedgerInvariantError(LedgerError):
    """Raised when an objection disposition or ratification invariant is violated."""


class LedgerCorruptionError(LedgerError):
    """Raised fail-closed when WAL replay or checkpoint verification detects tampering/truncation."""


def largest_power_of_two_less_than(n: int) -> int:
    """Return `2 ** floor(log2(n - 1))`, the largest power of two strictly less than `n`."""
    if n < 2:
        raise ValueError(f"largest_power_of_two_less_than requires n >= 2, got {n}")
    return 1 << ((n - 1).bit_length() - 1)


def hash_leaf(canonical_leaf_bytes: bytes) -> bytes:
    """Compute RFC-6962 domain-separated leaf hash: `SHA256(0x00 || leaf_bytes)`."""
    return hashlib.sha256(LEAF_PREFIX + canonical_leaf_bytes).digest()


def hash_node(left: bytes, right: bytes) -> bytes:
    """Compute RFC-6962 domain-separated internal node hash: `SHA256(0x01 || L || R)`."""
    if len(left) != 32 or len(right) != 32:
        raise ValueError("Internal Merkle node children must each be 32-byte SHA-256 digests")
    return hashlib.sha256(NODE_PREFIX + left + right).digest()


def _mth(
    leaf_hashes: Sequence[bytes],
    start: int,
    end: int,
    memo: dict[tuple[int, int], bytes] | None = None,
) -> bytes:
    """Compute RFC-6962 Merkle Tree Hash `MTH(D[start:end])` without odd-leaf duplication."""
    count = end - start
    if count <= 0:
        return EMPTY_ROOT_BYTES
    if count == 1:
        return leaf_hashes[start]
    key = (start, end)
    if memo is not None and key in memo:
        return memo[key]
    k = largest_power_of_two_less_than(count)
    left = _mth(leaf_hashes, start, start + k, memo)
    right = _mth(leaf_hashes, start + k, end, memo)
    digest = hash_node(left, right)
    if memo is not None:
        memo[key] = digest
    return digest


def compute_merkle_root(leaf_hashes: Sequence[bytes]) -> bytes:
    """Compute the RFC-6962 SHA-256 Merkle root over `leaf_hashes`."""
    if not leaf_hashes:
        return EMPTY_ROOT_BYTES
    memo: dict[tuple[int, int], bytes] = {}
    return _mth(leaf_hashes, 0, len(leaf_hashes), memo)


def _inclusion_path(
    leaf_hashes: Sequence[bytes],
    index: int,
    start: int,
    end: int,
    memo: dict[tuple[int, int], bytes],
) -> list[bytes]:
    count = end - start
    if count == 1:
        return []
    k = largest_power_of_two_less_than(count)
    if index < k:
        path = _inclusion_path(leaf_hashes, index, start, start + k, memo)
        path.append(_mth(leaf_hashes, start + k, end, memo))
        return path
    path = _inclusion_path(leaf_hashes, index - k, start + k, end, memo)
    path.append(_mth(leaf_hashes, start, start + k, memo))
    return path


def _consistency_subproof(
    leaf_hashes: Sequence[bytes],
    old_size: int,
    start: int,
    end: int,
    complete: bool,
    memo: dict[tuple[int, int], bytes],
) -> list[bytes]:
    count = end - start
    if old_size == count:
        return [] if complete else [_mth(leaf_hashes, start, end, memo)]
    k = largest_power_of_two_less_than(count)
    if old_size <= k:
        path = _consistency_subproof(leaf_hashes, old_size, start, start + k, complete, memo)
        path.append(_mth(leaf_hashes, start + k, end, memo))
        return path
    path = _consistency_subproof(
        leaf_hashes, old_size - k, start + k, end, False, memo
    )
    path.append(_mth(leaf_hashes, start, start + k, memo))
    return path


class InclusionProof(BaseModel):
    """RFC-6962 Merkle inclusion audit proof."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    leaf_index: int = Field(ge=0)
    tree_size: int = Field(ge=1)
    leaf_hash: str
    root_hash: str
    audit_path: tuple[str, ...]


class ConsistencyProof(BaseModel):
    """RFC-6962 Merkle consistency proof between `old_size` and `new_size`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    old_size: int = Field(ge=0)
    new_size: int = Field(ge=0)
    old_root: str
    new_root: str
    consistency_path: tuple[str, ...]


def verify_inclusion_proof(
    proof: InclusionProof,
    *,
    leaf_payload: Any | None = None,
    expected_root: str | None = None,
) -> bool:
    """Verify an RFC-6962 Merkle inclusion proof in O(log N) CPU time."""
    if proof.tree_size < 1 or not (0 <= proof.leaf_index < proof.tree_size):
        return False
    if expected_root is not None and proof.root_hash != expected_root:
        return False

    try:
        leaf_bytes = bytes.fromhex(proof.leaf_hash)
        root_bytes = bytes.fromhex(proof.root_hash)
        path_bytes = [bytes.fromhex(h) for h in proof.audit_path]
    except ValueError:
        return False

    if len(leaf_bytes) != 32 or len(root_bytes) != 32:
        return False
    if any(len(h) != 32 for h in path_bytes):
        return False

    if leaf_payload is not None:
        computed_leaf = hash_leaf(canonical_json_bytes(leaf_payload))
        if computed_leaf != leaf_bytes:
            return False

    if proof.tree_size == 1:
        return len(path_bytes) == 0 and leaf_bytes == root_bytes

    fn = proof.leaf_index
    sn = proof.tree_size - 1
    r = leaf_bytes
    for p in path_bytes:
        if sn == 0:
            return False
        if (fn & 1) == 1 or fn == sn:
            r = hash_node(p, r)
            if (fn & 1) == 0:
                while fn != 0 and (fn & 1) == 0:
                    fn >>= 1
                    sn >>= 1
        else:
            r = hash_node(r, p)
        fn >>= 1
        sn >>= 1
    return sn == 0 and r == root_bytes


def verify_consistency_proof(
    proof: ConsistencyProof,
    *,
    expected_old_root: str | None = None,
    expected_new_root: str | None = None,
) -> bool:
    """Verify an RFC-6962 append-only consistency proof between two tree sizes."""
    if proof.old_size < 0 or proof.new_size < proof.old_size:
        return False
    if expected_old_root is not None and proof.old_root != expected_old_root:
        return False
    if expected_new_root is not None and proof.new_root != expected_new_root:
        return False

    try:
        old_bytes = bytes.fromhex(proof.old_root)
        new_bytes = bytes.fromhex(proof.new_root)
        path_bytes = [bytes.fromhex(h) for h in proof.consistency_path]
    except ValueError:
        return False

    if len(old_bytes) != 32 or len(new_bytes) != 32:
        return False
    if any(len(h) != 32 for h in path_bytes):
        return False

    if proof.old_size == 0:
        if proof.old_root != EMPTY_ROOT_HEX or len(path_bytes) != 0:
            return False
        if proof.new_size == 0:
            return proof.new_root == EMPTY_ROOT_HEX
        return True

    if proof.old_size == proof.new_size:
        return len(path_bytes) == 0 and old_bytes == new_bytes

    if not path_bytes:
        return False

    fn = proof.old_size - 1
    sn = proof.new_size - 1
    while (fn & 1) == 1:
        fn >>= 1
        sn >>= 1

    if fn == 0:
        fr = old_bytes
        sr = old_bytes
        remaining = path_bytes
    else:
        fr = path_bytes[0]
        sr = path_bytes[0]
        remaining = path_bytes[1:]

    for c in remaining:
        if sn == 0:
            return False
        if (fn & 1) == 1 or fn == sn:
            fr = hash_node(c, fr)
            sr = hash_node(c, sr)
            while fn != 0 and (fn & 1) == 0:
                fn >>= 1
                sn >>= 1
        else:
            sr = hash_node(sr, c)
        fn >>= 1
        sn >>= 1

    return sn == 0 and fr == old_bytes and sr == new_bytes


class LedgerLeafBody(BaseModel):
    """Canonical payload committed as a single RFC-6962 leaf."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    index: int = Field(ge=0)
    event_type: str
    proposal_id: str
    timestamp_utc: str
    payload: dict[str, Any]


class LedgerEntry(BaseModel):
    """Committed WAL ledger record with leaf and cumulative root hashes."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    index: int = Field(ge=0)
    event_type: str
    proposal_id: str
    timestamp_utc: str
    payload: dict[str, Any]
    leaf_hash: str
    root_hash: str

    def leaf_body(self) -> LedgerLeafBody:
        return LedgerLeafBody(
            index=self.index,
            event_type=self.event_type,
            proposal_id=self.proposal_id,
            timestamp_utc=self.timestamp_utc,
            payload=self.payload,
        )


class DissentState(BaseModel):
    """Tracked state of a MinorityDissent within a proposal lifecycle."""

    model_config = ConfigDict(extra="forbid")

    dissent_id: str
    proposal_id: str
    severity: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    disposition: str | None = None


class MerkleLedger:
    """Append-only RFC-6962 SHA-256 Merkle ledger with WAL fsync and objection invariants."""

    def __init__(
        self,
        wal_path: str | Path | None = None,
        checkpoint_path: str | Path | None = None,
    ) -> None:
        self.wal_path: Path | None = Path(wal_path) if wal_path is not None else None
        if checkpoint_path is not None:
            self.checkpoint_path: Path | None = Path(checkpoint_path)
        elif self.wal_path is not None:
            self.checkpoint_path = self.wal_path.with_suffix(".checkpoint.json")
        else:
            self.checkpoint_path = None

        self._entries: list[LedgerEntry] = []
        self._leaf_hashes: list[bytes] = []
        self._root_history: list[bytes] = [EMPTY_ROOT_BYTES]
        self._dissents_by_proposal: dict[str, dict[str, DissentState]] = {}
        self._terminal_by_proposal: dict[str, str] = {}

        if self.wal_path is not None:
            self._replay_and_verify()

    @property
    def size(self) -> int:
        return len(self._entries)

    @property
    def root_hash_bytes(self) -> bytes:
        return self._root_history[-1]

    @property
    def root_hash(self) -> str:
        return self._root_history[-1].hex()

    @property
    def entries(self) -> tuple[LedgerEntry, ...]:
        return tuple(self._entries)

    def get_root_at_size(self, tree_size: int) -> str:
        if not (0 <= tree_size <= len(self._entries)):
            raise ValueError(f"tree_size {tree_size} out of bounds [0, {len(self._entries)}]")
        return self._root_history[tree_size].hex()

    def _validate_and_apply_event_invariants(
        self,
        event_type: str,
        proposal_id: str,
        payload: dict[str, Any],
        *,
        mutate: bool,
    ) -> None:
        if event_type not in VALID_EVENT_TYPES:
            raise LedgerInvariantError(f"Unknown ledger event_type: {event_type!r}")
        if not proposal_id:
            raise LedgerInvariantError("proposal_id must be a non-empty string")

        terminal = self._terminal_by_proposal.get(proposal_id)
        if terminal is not None and event_type in {
            "RatificationDecision",
            "VetoDecision",
            "MinorityDissent",
            "DissentDisposition",
        }:
            raise LedgerInvariantError(
                f"Proposal {proposal_id!r} already reached terminal state {terminal}"
            )

        prop_dissents = self._dissents_by_proposal.get(proposal_id, {})

        if event_type == "MinorityDissent":
            dissent_id = payload.get("dissent_id")
            severity = payload.get("severity")
            if not isinstance(dissent_id, str) or not dissent_id:
                raise LedgerInvariantError("MinorityDissent requires non-empty string dissent_id")
            if severity not in VALID_DISSENT_SEVERITIES:
                raise LedgerInvariantError(f"Invalid MinorityDissent severity: {severity!r}")
            if dissent_id in prop_dissents:
                raise LedgerInvariantError(
                    f"Duplicate dissent_id {dissent_id!r} for proposal {proposal_id!r}"
                )
            if mutate:
                self._dissents_by_proposal.setdefault(proposal_id, {})[dissent_id] = DissentState(
                    dissent_id=dissent_id,
                    proposal_id=proposal_id,
                    severity=severity,
                )

        elif event_type == "DissentDisposition":
            dissent_id = payload.get("dissent_id")
            disposition = payload.get("disposition")
            if not isinstance(dissent_id, str) or dissent_id not in prop_dissents:
                raise LedgerInvariantError(
                    f"DissentDisposition references unknown dissent_id {dissent_id!r} "
                    f"for proposal {proposal_id!r}"
                )
            if disposition not in VALID_DISPOSITIONS:
                raise LedgerInvariantError(f"Invalid dissent disposition: {disposition!r}")

            state = prop_dissents[dissent_id]
            if state.disposition == "CONFIRMED_VETO":
                raise LedgerInvariantError(
                    f"Dissent {dissent_id!r} already has CONFIRMED_VETO and cannot be overridden"
                )
            if state.severity == "CRITICAL" and disposition == "ACCEPTED_NONCRITICAL_UNANIMOUS":
                raise LedgerInvariantError(
                    f"CRITICAL dissent {dissent_id!r} cannot use ACCEPTED_NONCRITICAL_UNANIMOUS"
                )
            if disposition == "ACCEPTED_LOW_RISK_HUMAN_SIGNED":
                sig_verified = payload.get("human_signature_verified") is True
                nonce = payload.get("human_signature_nonce")
                if not (sig_verified and isinstance(nonce, str) and len(nonce) > 0):
                    raise LedgerInvariantError(
                        "ACCEPTED_LOW_RISK_HUMAN_SIGNED requires human_signature_verified=True "
                        "and a non-empty human_signature_nonce"
                    )
            if mutate:
                state.disposition = str(disposition)

        elif event_type == "RatificationDecision":
            self.verify_objection_dispositions(proposal_id)
            if mutate:
                self._terminal_by_proposal[proposal_id] = "RATIFIED"

        elif event_type == "VetoDecision":
            if mutate:
                self._terminal_by_proposal[proposal_id] = "VETOED"

    def verify_objection_dispositions(self, proposal_id: str | None = None) -> None:
        """Fail-closed verification that every MinorityDissent has a valid non-vetoed disposition."""
        target_ids = (
            [proposal_id]
            if proposal_id is not None
            else list(self._dissents_by_proposal.keys())
        )
        for pid in target_ids:
            for state in self._dissents_by_proposal.get(pid, {}).values():
                if state.disposition is None:
                    raise LedgerInvariantError(
                        f"Unresolved MinorityDissent {state.dissent_id!r} blocks ratification "
                        f"for proposal {pid!r}"
                    )
                if state.disposition == "CONFIRMED_VETO":
                    raise LedgerInvariantError(
                        f"CONFIRMED_VETO on dissent {state.dissent_id!r} strictly forbids "
                        f"RATIFIED and mandates VETOED for proposal {pid!r}"
                    )
                if state.disposition not in RATIFIABLE_DISPOSITIONS:
                    raise LedgerInvariantError(
                        f"Invalid disposition {state.disposition!r} on dissent {state.dissent_id!r}"
                    )
                if (
                    state.severity == "CRITICAL"
                    and state.disposition == "ACCEPTED_NONCRITICAL_UNANIMOUS"
                ):
                    raise LedgerInvariantError(
                        f"CRITICAL dissent {state.dissent_id!r} cannot be ratified via "
                        "ACCEPTED_NONCRITICAL_UNANIMOUS"
                    )

    def has_confirmed_veto(self, proposal_id: str) -> bool:
        return any(
            s.disposition == "CONFIRMED_VETO"
            for s in self._dissents_by_proposal.get(proposal_id, {}).values()
        )

    def unresolved_dissents(self, proposal_id: str) -> tuple[DissentState, ...]:
        return tuple(
            s
            for s in self._dissents_by_proposal.get(proposal_id, {}).values()
            if s.disposition is None
        )

    def append(
        self,
        event_type: str,
        payload: dict[str, Any] | BaseModel,
        *,
        proposal_id: str = "default",
        timestamp_utc: str | None = None,
    ) -> LedgerEntry:
        """Validate invariants, compute RFC-6962 hashes, persist with fsync, and return entry."""
        raw_payload = payload.model_dump(mode="json") if isinstance(payload, BaseModel) else payload
        if not isinstance(raw_payload, dict):
            raise TypeError("Ledger payload must be a dict or Pydantic BaseModel")

        # Validate invariants BEFORE mutating state or writing WAL.
        self._validate_and_apply_event_invariants(
            event_type, proposal_id, raw_payload, mutate=False
        )

        index = len(self._entries)
        ts = timestamp_utc or datetime.now(UTC).isoformat()
        leaf_body = LedgerLeafBody(
            index=index,
            event_type=event_type,
            proposal_id=proposal_id,
            timestamp_utc=ts,
            payload=raw_payload,
        )
        leaf_bytes = canonical_json_bytes(leaf_body)
        leaf_digest = hash_leaf(leaf_bytes)
        new_leaf_hashes = [*self._leaf_hashes, leaf_digest]
        root_digest = compute_merkle_root(new_leaf_hashes)

        entry = LedgerEntry(
            index=index,
            event_type=event_type,
            proposal_id=proposal_id,
            timestamp_utc=ts,
            payload=raw_payload,
            leaf_hash=leaf_digest.hex(),
            root_hash=root_digest.hex(),
        )

        if self.wal_path is not None:
            self._persist_entry(entry)

        # Mutate in-memory state after successful persistence.
        self._validate_and_apply_event_invariants(
            event_type, proposal_id, raw_payload, mutate=True
        )
        self._entries.append(entry)
        self._leaf_hashes.append(leaf_digest)
        self._root_history.append(root_digest)
        return entry

    def _persist_entry(self, entry: LedgerEntry) -> None:
        assert self.wal_path is not None
        self.wal_path.parent.mkdir(parents=True, exist_ok=True)
        line = canonical_json_bytes(entry) + b"\n"
        with open(self.wal_path, "ab") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())
        if self.checkpoint_path is not None:
            atomic_write_json(
                self.checkpoint_path,
                {
                    "tree_size": entry.index + 1,
                    "root_hash": entry.root_hash,
                    "last_leaf_hash": entry.leaf_hash,
                },
            )

    def _replay_and_verify(self) -> None:
        assert self.wal_path is not None
        if not self.wal_path.exists():
            if self.checkpoint_path is not None and self.checkpoint_path.exists():
                ckpt = json.loads(self.checkpoint_path.read_text(encoding="utf-8"))
                if ckpt.get("tree_size", 0) != 0 or ckpt.get("root_hash") != EMPTY_ROOT_HEX:
                    raise LedgerCorruptionError(
                        "Checkpoint exists with non-empty state but WAL file is missing"
                    )
            return

        raw_bytes = self.wal_path.read_bytes()
        if len(raw_bytes) > 0 and not raw_bytes.endswith(b"\n"):
            raise LedgerCorruptionError(
                "WAL file ends with truncated partial trailing record (missing newline)"
            )

        lines = raw_bytes.decode("utf-8").splitlines()
        for expected_idx, line in enumerate(lines):
            if not line.strip():
                raise LedgerCorruptionError(f"Empty/corrupt line at WAL index {expected_idx}")
            try:
                raw_obj = json.loads(line)
                entry = LedgerEntry.model_validate(raw_obj)
            except Exception as exc:
                raise LedgerCorruptionError(
                    f"Malformed WAL record at index {expected_idx}: {exc}"
                ) from exc

            if entry.index != expected_idx:
                raise LedgerCorruptionError(
                    f"Non-contiguous WAL index: expected {expected_idx}, got {entry.index}"
                )

            recomputed_leaf = hash_leaf(canonical_json_bytes(entry.leaf_body()))
            if recomputed_leaf.hex() != entry.leaf_hash:
                raise LedgerCorruptionError(
                    f"Leaf hash mismatch at index {expected_idx}: "
                    f"expected {entry.leaf_hash}, computed {recomputed_leaf.hex()}"
                )

            candidate_hashes = [*self._leaf_hashes, recomputed_leaf]
            recomputed_root = compute_merkle_root(candidate_hashes)
            if recomputed_root.hex() != entry.root_hash:
                raise LedgerCorruptionError(
                    f"Merkle root mismatch at index {expected_idx}: "
                    f"expected {entry.root_hash}, computed {recomputed_root.hex()}"
                )

            self._validate_and_apply_event_invariants(
                entry.event_type, entry.proposal_id, entry.payload, mutate=True
            )
            self._entries.append(entry)
            self._leaf_hashes.append(recomputed_leaf)
            self._root_history.append(recomputed_root)

        if self.checkpoint_path is not None:
            if len(self._entries) > 0 and not self.checkpoint_path.exists():
                raise LedgerCorruptionError(
                    "Non-empty WAL is missing its persisted checkpoint root hash file"
                )
            if self.checkpoint_path.exists():
                try:
                    ckpt = json.loads(self.checkpoint_path.read_text(encoding="utf-8"))
                except Exception as exc:
                    raise LedgerCorruptionError(f"Corrupt checkpoint file: {exc}") from exc
                if ckpt.get("tree_size") != len(self._entries):
                    raise LedgerCorruptionError(
                        f"Checkpoint tree_size mismatch: checkpoint={ckpt.get('tree_size')}, "
                        f"wal={len(self._entries)}"
                    )
                if ckpt.get("root_hash") != self.root_hash:
                    raise LedgerCorruptionError(
                        f"Checkpoint root_hash mismatch: checkpoint={ckpt.get('root_hash')}, "
                        f"replayed={self.root_hash}"
                    )

    def generate_inclusion_proof(self, leaf_index: int) -> InclusionProof:
        """Generate an RFC-6962 inclusion proof for `leaf_index` in the current tree."""
        n = len(self._leaf_hashes)
        if n == 0:
            raise ValueError("Cannot generate inclusion proof for an empty Merkle tree")
        if not (0 <= leaf_index < n):
            raise IndexError(f"leaf_index {leaf_index} out of bounds [0, {n - 1}]")
        memo: dict[tuple[int, int], bytes] = {}
        path = _inclusion_path(self._leaf_hashes, leaf_index, 0, n, memo)
        return InclusionProof(
            leaf_index=leaf_index,
            tree_size=n,
            leaf_hash=self._leaf_hashes[leaf_index].hex(),
            root_hash=self.root_hash,
            audit_path=tuple(h.hex() for h in path),
        )

    def generate_consistency_proof(self, old_size: int, new_size: int | None = None) -> ConsistencyProof:
        """Generate an RFC-6962 consistency proof from `old_size` to `new_size`."""
        target_new = len(self._leaf_hashes) if new_size is None else new_size
        if not (0 <= old_size <= target_new <= len(self._leaf_hashes)):
            raise ValueError(
                f"Invalid sizes (old_size={old_size}, new_size={target_new}, "
                f"ledger_size={len(self._leaf_hashes)})"
            )
        old_root = self._root_history[old_size].hex()
        new_root = self._root_history[target_new].hex()
        if old_size == 0 or old_size == target_new:
            return ConsistencyProof(
                old_size=old_size,
                new_size=target_new,
                old_root=old_root,
                new_root=new_root,
                consistency_path=(),
            )
        memo: dict[tuple[int, int], bytes] = {}
        path = _consistency_subproof(
            self._leaf_hashes[:target_new], old_size, 0, target_new, True, memo
        )
        return ConsistencyProof(
            old_size=old_size,
            new_size=target_new,
            old_root=old_root,
            new_root=new_root,
            consistency_path=tuple(h.hex() for h in path),
        )

    def verify_entry_inclusion(self, leaf_index: int) -> bool:
        """Convenience helper verifying `leaf_index` against both leaf body and current root."""
        proof = self.generate_inclusion_proof(leaf_index)
        return verify_inclusion_proof(
            proof,
            leaf_payload=self._entries[leaf_index].leaf_body(),
            expected_root=self.root_hash,
        )


__all__ = [
    "ConsistencyProof",
    "DissentState",
    "EMPTY_ROOT_BYTES",
    "EMPTY_ROOT_HEX",
    "InclusionProof",
    "LEAF_PREFIX",
    "LedgerCorruptionError",
    "LedgerEntry",
    "LedgerError",
    "LedgerInvariantError",
    "LedgerLeafBody",
    "MerkleLedger",
    "NODE_PREFIX",
    "RATIFIABLE_DISPOSITIONS",
    "VALID_DISPOSITIONS",
    "VALID_DISSENT_SEVERITIES",
    "VALID_EVENT_TYPES",
    "compute_merkle_root",
    "hash_leaf",
    "hash_node",
    "largest_power_of_two_less_than",
    "verify_consistency_proof",
    "verify_inclusion_proof",
]
