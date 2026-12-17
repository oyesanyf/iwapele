"""Ed25519 human-approval signing, pinned key verification, expiry & replay-nonce guards.

Zero CUDA or GPU dependency: runs deterministically on CPU.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from datetime import UTC, datetime
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from pydantic import BaseModel, ConfigDict

from iwapele.ledger.canonical import canonical_json_bytes


def generate_ed25519_keypair() -> tuple[Ed25519PrivateKey, Ed25519PublicKey]:
    """Generate a fresh Ed25519 private/public key pair."""
    priv = Ed25519PrivateKey.generate()
    return priv, priv.public_key()


def public_key_to_hex(public_key: Ed25519PublicKey) -> str:
    """Encode raw 32-byte Ed25519 public key as lowercase hex."""
    return public_key.public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    ).hex()


def public_key_from_hex(hex_str: str) -> Ed25519PublicKey:
    """Decode raw 32-byte Ed25519 public key from hex."""
    raw = bytes.fromhex(hex_str)
    if len(raw) != 32:
        raise ValueError(f"Expected 32-byte Ed25519 public key, got {len(raw)} bytes")
    return Ed25519PublicKey.from_public_bytes(raw)


def _parse_utc_timestamp(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError(f"expiry_utc must be timezone-aware UTC ISO-8601, got {ts!r}")
    return dt.astimezone(UTC)


def compute_approval_digest(
    *,
    action_hash: str,
    merkle_root: str,
    expiry_utc: str,
    nonce: str,
) -> bytes:
    """Compute `SHA256(canonical({action_hash, merkle_root, expiry_utc, nonce}))`."""
    canonical = canonical_json_bytes(
        {
            "action_hash": action_hash,
            "merkle_root": merkle_root,
            "expiry_utc": expiry_utc,
            "nonce": nonce,
        }
    )
    return hashlib.sha256(canonical).digest()


class ApprovalPayload(BaseModel):
    """Canonical human-approval payload bound to action hash, Merkle root, expiry, and nonce."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    action_hash: str
    merkle_root: str
    expiry_utc: str
    nonce: str
    signer_id: str


class SignedApproval(BaseModel):
    """Ed25519 signed human-approval envelope."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    payload: ApprovalPayload
    signature_hex: str
    public_key_hex: str


class SignatureVerificationResult(BaseModel):
    """Fail-closed verification outcome for an Ed25519 human-approval signature."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    valid: bool
    reason: str
    signer_id: str
    digest_hex: str


class NonceReplayCache:
    """Replay-prevention cache storing seen nonces until expiry (bounded memory)."""

    def __init__(self, max_entries: int = 100_000) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self.max_entries = max_entries
        self._seen: OrderedDict[str, datetime] = OrderedDict()

    def _prune_expired(self, now: datetime) -> None:
        expired_keys = [k for k, exp in self._seen.items() if exp < now]
        for k in expired_keys:
            del self._seen[k]

    def contains(self, cache_key: str, *, now_utc: datetime | None = None) -> bool:
        now = now_utc or datetime.now(UTC)
        self._prune_expired(now)
        return cache_key in self._seen

    def record(
        self,
        cache_key: str,
        expiry_dt: datetime,
        *,
        now_utc: datetime | None = None,
    ) -> None:
        now = now_utc or datetime.now(UTC)
        self._prune_expired(now)
        if cache_key in self._seen:
            raise ValueError(f"Replay detected for nonce key {cache_key!r}")
        while len(self._seen) >= self.max_entries:
            self._seen.popitem(last=False)
        self._seen[cache_key] = expiry_dt

    def __len__(self) -> int:
        return len(self._seen)


def sign_approval(
    private_key: Ed25519PrivateKey,
    *,
    action_hash: str,
    merkle_root: str,
    expiry_utc: str,
    nonce: str,
    signer_id: str,
) -> SignedApproval:
    """Sign `{action_hash, merkle_root, expiry_utc, nonce}` with an Ed25519 private key."""
    _parse_utc_timestamp(expiry_utc)
    if not nonce:
        raise ValueError("nonce must be non-empty")
    digest = compute_approval_digest(
        action_hash=action_hash,
        merkle_root=merkle_root,
        expiry_utc=expiry_utc,
        nonce=nonce,
    )
    signature = private_key.sign(digest)
    pub_hex = public_key_to_hex(private_key.public_key())
    return SignedApproval(
        payload=ApprovalPayload(
            action_hash=action_hash,
            merkle_root=merkle_root,
            expiry_utc=expiry_utc,
            nonce=nonce,
            signer_id=signer_id,
        ),
        signature_hex=signature.hex(),
        public_key_hex=pub_hex,
    )


class ApprovalVerifier:
    """Fail-closed Ed25519 human-approval verifier with pinned keys, expiry, & replay cache."""

    def __init__(
        self,
        trusted_public_keys: dict[str, Ed25519PublicKey | str],
        *,
        nonce_cache: NonceReplayCache | None = None,
    ) -> None:
        self._pinned_keys: dict[str, Ed25519PublicKey] = {}
        for signer_id, key in trusted_public_keys.items():
            if isinstance(key, str):
                self._pinned_keys[signer_id] = public_key_from_hex(key)
            else:
                self._pinned_keys[signer_id] = key
        self.nonce_cache = nonce_cache if nonce_cache is not None else NonceReplayCache()

    def verify(
        self,
        approval: SignedApproval,
        *,
        expected_action_hash: str | None = None,
        expected_merkle_root: str | None = None,
        now_utc: datetime | None = None,
    ) -> SignatureVerificationResult:
        """Verify pinned Ed25519 signature, action/root binding, expiry, and nonce uniqueness."""
        payload = approval.payload
        digest = compute_approval_digest(
            action_hash=payload.action_hash,
            merkle_root=payload.merkle_root,
            expiry_utc=payload.expiry_utc,
            nonce=payload.nonce,
        )
        digest_hex = digest.hex()

        if not payload.nonce:
            return SignatureVerificationResult(
                valid=False,
                reason="EMPTY_NONCE",
                signer_id=payload.signer_id,
                digest_hex=digest_hex,
            )

        pinned = self._pinned_keys.get(payload.signer_id)
        if pinned is None:
            return SignatureVerificationResult(
                valid=False,
                reason=f"UNTRUSTED_SIGNER: {payload.signer_id!r}",
                signer_id=payload.signer_id,
                digest_hex=digest_hex,
            )

        if public_key_to_hex(pinned) != approval.public_key_hex.lower():
            return SignatureVerificationResult(
                valid=False,
                reason="PUBLIC_KEY_MISMATCH_WITH_PINNED_OPERATOR",
                signer_id=payload.signer_id,
                digest_hex=digest_hex,
            )

        if expected_action_hash is not None and payload.action_hash != expected_action_hash:
            return SignatureVerificationResult(
                valid=False,
                reason="ACTION_HASH_MISMATCH",
                signer_id=payload.signer_id,
                digest_hex=digest_hex,
            )

        if expected_merkle_root is not None and payload.merkle_root != expected_merkle_root:
            return SignatureVerificationResult(
                valid=False,
                reason="MERKLE_ROOT_MISMATCH",
                signer_id=payload.signer_id,
                digest_hex=digest_hex,
            )

        now = now_utc or datetime.now(UTC)
        try:
            expiry_dt = _parse_utc_timestamp(payload.expiry_utc)
        except ValueError as exc:
            return SignatureVerificationResult(
                valid=False,
                reason=f"INVALID_EXPIRY_TIMESTAMP: {exc}",
                signer_id=payload.signer_id,
                digest_hex=digest_hex,
            )

        if now > expiry_dt:
            return SignatureVerificationResult(
                valid=False,
                reason="SIGNATURE_EXPIRED",
                signer_id=payload.signer_id,
                digest_hex=digest_hex,
            )

        nonce_key = f"{payload.signer_id}:{payload.nonce}"
        if self.nonce_cache.contains(nonce_key, now_utc=now):
            return SignatureVerificationResult(
                valid=False,
                reason="REPLAYED_NONCE",
                signer_id=payload.signer_id,
                digest_hex=digest_hex,
            )

        try:
            sig_bytes = bytes.fromhex(approval.signature_hex)
            pinned.verify(sig_bytes, digest)
        except (ValueError, InvalidSignature):
            return SignatureVerificationResult(
                valid=False,
                reason="INVALID_ED25519_SIGNATURE",
                signer_id=payload.signer_id,
                digest_hex=digest_hex,
            )

        self.nonce_cache.record(nonce_key, expiry_dt, now_utc=now)
        return SignatureVerificationResult(
            valid=True,
            reason="VERIFIED",
            signer_id=payload.signer_id,
            digest_hex=digest_hex,
        )


def verify_approval_signature(
    approval: SignedApproval,
    trusted_public_keys: dict[str, Ed25519PublicKey | str],
    *,
    nonce_cache: NonceReplayCache | None = None,
    expected_action_hash: str | None = None,
    expected_merkle_root: str | None = None,
    now_utc: datetime | None = None,
) -> SignatureVerificationResult:
    """Stateless wrapper around `ApprovalVerifier`."""
    verifier = ApprovalVerifier(trusted_public_keys, nonce_cache=nonce_cache)
    return verifier.verify(
        approval,
        expected_action_hash=expected_action_hash,
        expected_merkle_root=expected_merkle_root,
        now_utc=now_utc,
    )


__all__ = [
    "ApprovalPayload",
    "ApprovalVerifier",
    "NonceReplayCache",
    "SignatureVerificationResult",
    "SignedApproval",
    "compute_approval_digest",
    "generate_ed25519_keypair",
    "public_key_from_hex",
    "public_key_to_hex",
    "sign_approval",
    "verify_approval_signature",
]
