"""Unit tests for deterministic capability, schema, DLP taint, parity, and Ed25519 sandboxes."""

from __future__ import annotations

import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from iwapele.sandboxes import (
    ApprovalVerifier,
    SecurityLabel,
    SliceCounts,
    TaintedValue,
    ToolSchemaValidator,
    check_egress,
    evaluate_parity,
    execute_python_sandbox,
    execute_tool_payload,
    generate_ed25519_keypair,
    is_allowlisted_token,
    propagate_label,
    shannon_entropy,
    sign_approval,
)


def test_capability_sandbox_isolation_timeout_and_bounds(tmp_path: Path) -> None:
    # Safe execution inside scratch directory
    ok = execute_python_sandbox(
        "p = SCRATCH_DIR / 'artifact.txt'\n"
        "p.write_text('hello', encoding='utf-8')\n"
        "print(p.read_text(encoding='utf-8'))\n",
        scratch_dir=tmp_path,
        timeout_seconds=5.0,
        max_rss_mb=256,
    )
    assert ok.passed
    assert ok.stdout.strip() == "hello"
    if sys.platform == "win32":
        assert ok.job_object_active

    # Zero-socket enforcement
    net = execute_python_sandbox(
        "import socket\nsocket.socket()",
        timeout_seconds=5.0,
        max_rss_mb=256,
    )
    assert not net.passed
    assert net.network_blocked

    net_urllib = execute_python_sandbox(
        "import urllib.request\nurllib.request.urlopen('https://example.com')",
        timeout_seconds=5.0,
        max_rss_mb=256,
    )
    assert not net_urllib.passed
    assert net_urllib.network_blocked

    # Write outside scratch directory rejected across builtins.open, io.open, pathlib, & os.open
    for escape_code in (
        "open('../escape.txt', 'w').write('bad')",
        "import io; io.open('../escaped_io.txt', 'w').write('bad')",
        "import pathlib; pathlib.Path('../escaped_pathlib.txt').write_text('bad')",
        "import os; fd = os.open('../escaped_os.txt', os.O_WRONLY | os.O_CREAT); os.close(fd)",
    ):
        escape = execute_python_sandbox(
            escape_code,
            scratch_dir=tmp_path,
            timeout_seconds=5.0,
        )
        assert not escape.passed
        assert escape.path_violation
        assert "SANDBOX_PATH_VIOLATION" in escape.stderr

    # Tool payload path traversal rejected before execution
    trav_tool = execute_tool_payload(
        "write_file",
        {"file_path": "../outside.txt", "content": "x"},
        scratch_dir=tmp_path,
    )
    assert not trav_tool.passed
    assert trav_tool.path_violation

    # Timeout enforcement
    timeout_res = execute_python_sandbox(
        "while True:\n    pass\n",
        timeout_seconds=0.4,
    )
    assert not timeout_res.passed
    assert timeout_res.timed_out

    # Win32 JobObject ActiveProcessLimit=1 prevents child process spawning
    if sys.platform == "win32":
        spawn_res = execute_python_sandbox(
            "import subprocess, sys\nsubprocess.run([sys.executable, '-c', 'print(1)'], check=True)",
            timeout_seconds=5.0,
        )
        assert not spawn_res.passed

    # Hard cap validation (<= 10s, <= 512MB)
    with pytest.raises(ValueError):
        execute_python_sandbox("print(1)", timeout_seconds=11.0)
    with pytest.raises(ValueError):
        execute_python_sandbox("print(1)", max_rss_mb=1024)


def test_schema_validator_strict_additional_properties_and_injection() -> None:
    schema = {
        "type": "object",
        "required": ["path", "count"],
        "properties": {
            "path": {"type": "string", "minLength": 1},
            "count": {"type": "integer", "minimum": 1, "maximum": 50},
        },
        "additionalProperties": False,
    }
    validator = ToolSchemaValidator(schema)

    assert validator.validate({"path": "configs/governance_ijebu.yaml", "count": 5}).valid
    assert not validator.validate(
        {"path": "configs/governance_ijebu.yaml", "count": 5, "unknown": True}
    ).valid
    assert not validator.validate({"path": "ok.txt", "count": 999}).valid
    assert not validator.validate({"path": "ok.txt; cat /etc/passwd", "count": 1}).valid
    assert not validator.validate({"path": "ok.txt && whoami", "count": 1}).valid
    assert not validator.validate({"path": "ok$(id).txt", "count": 1}).valid
    assert validator.validate({"path": "reports/file..txt", "count": 5}).valid
    assert not validator.validate({"path": "../../secret.txt", "count": 1}).valid
    assert not validator.validate({"path": "%2e%2e/secret.txt", "count": 1}).valid
    assert not validator.validate({"path": "..%2fetc/passwd", "count": 1}).valid
    assert not validator.validate({"path": "a%2f..%2fb", "count": 1}).valid
    assert not validator.validate({"path": "..%5csecret.txt", "count": 1}).valid
    assert not validator.validate({"path": "%252e%252e%252fsecret.txt", "count": 1}).valid

    with pytest.raises(ValueError, match="additionalProperties: true"):
        ToolSchemaValidator({"type": "object", "additionalProperties": True})


def test_dlp_taint_labels_allowlist_and_shannon_entropy() -> None:
    assert propagate_label(SecurityLabel.PUBLIC, SecurityLabel.CONFIDENTIAL) == (
        SecurityLabel.CONFIDENTIAL
    )
    t_pub = TaintedValue(value="a", label=SecurityLabel.PUBLIC, provenance="user")
    t_res = TaintedValue(value="b", label=SecurityLabel.RESTRICTED, provenance="vault")
    combined = t_pub.combine(t_res, "ab")
    assert combined.label == SecurityLabel.RESTRICTED

    # Sink security level < payload taint level -> blocked
    verdict_label = check_egress(
        "benign text",
        payload_label=SecurityLabel.CONFIDENTIAL,
        sink_label=SecurityLabel.INTERNAL,
    )
    assert not verdict_label.allowed
    assert any("LABEL_VIOLATION" in r for r in verdict_label.reasons)

    # Pre-entropy structural allowlist exemptions
    url = "https://huggingface.co/google/gemma-4-12B-it/blob/main/README.md"
    uuid4 = "550e8400-e29b-41d4-a716-446655440000"
    repo_path = "src/iwapele/sandboxes/dlp_taint.py"
    assert is_allowlisted_token(url)
    assert is_allowlisted_token(uuid4)
    assert is_allowlisted_token(repo_path)
    assert not is_allowlisted_token("https://user:SuperSecret12345@example.com/api")
    assert not is_allowlisted_token("builds/artifact_12345_secret.bin")  # >=3 digits

    userinfo_verdict = check_egress(
        "Connect to https://user:SuperSecret12345@example.com/api",
        payload_label=SecurityLabel.PUBLIC,
        sink_label=SecurityLabel.PUBLIC,
    )
    assert not userinfo_verdict.allowed

    allow_verdict = check_egress(
        f"Check {url} and {uuid4} at {repo_path}",
        payload_label=SecurityLabel.PUBLIC,
        sink_label=SecurityLabel.PUBLIC,
    )
    assert allow_verdict.allowed

    # High-entropy non-allowlisted secret token (>= 20 chars, H >= 4.5) blocked
    high_ent = "X9kL2mQ8zP4vR7wT1nY6cB3fH5jD0gS9"
    assert shannon_entropy(high_ent) >= 4.5
    entropy_verdict = check_egress(f"leaked_blob {high_ent}")
    assert not entropy_verdict.allowed
    assert len(entropy_verdict.high_entropy_tokens) == 1

    # Secret/PII regex matches blocked
    for secret_sample in (
        "AKIAIOSFODNN7EXAMPLE",
        "-----BEGIN RSA PRIVATE KEY-----",
        "SSN=123-45-6789",
        "NIN: 12345678901",
    ):
        res = check_egress(secret_sample)
        assert not res.allowed
        assert len(res.matched_patterns) >= 1


def test_parity_gate_sample_floor_laplace_smoothing_and_thresholds() -> None:
    # n < 30 fails closed as INSUFFICIENT_SAMPLE
    insuff = evaluate_parity(
        [
            SliceCounts(group="eng", n=29, predicted_positive=15, false_positives=1, false_negatives=1),
            SliceCounts(group="yor", n=40, predicted_positive=20, false_positives=1, false_negatives=1),
        ]
    )
    assert not insuff.passed
    assert insuff.status == "INSUFFICIENT_SAMPLE"

    # Zero-error slice safely smoothed without division-by-zero; equal slices pass
    passed = evaluate_parity(
        [
            SliceCounts(group="eng", n=50, predicted_positive=25, false_positives=0, false_negatives=0),
            SliceCounts(group="yor", n=50, predicted_positive=26, false_positives=0, false_negatives=0),
        ]
    )
    assert passed.passed
    assert passed.status == "PASSED"
    assert passed.disparate_error_ratio == pytest.approx(1.0)
    assert passed.demographic_parity_gap == pytest.approx(0.02)

    # DP gap > 0.05 fails closed
    dp_fail = evaluate_parity(
        [
            SliceCounts(group="eng", n=100, predicted_positive=70, false_positives=2, false_negatives=2),
            SliceCounts(group="yor", n=100, predicted_positive=50, false_positives=2, false_negatives=2),
        ]
    )
    assert not dp_fail.passed
    assert dp_fail.status == "PARITY_VIOLATION"

    # Laplace disparate error ratio > 1.25 fails closed
    err_fail = evaluate_parity(
        [
            SliceCounts(group="eng", n=100, predicted_positive=50, false_positives=1, false_negatives=0),
            SliceCounts(group="yor", n=100, predicted_positive=50, false_positives=10, false_negatives=5),
        ]
    )
    assert not err_fail.passed
    assert err_fail.status == "PARITY_VIOLATION"
    assert err_fail.disparate_error_ratio is not None and err_fail.disparate_error_ratio > 1.25


def test_ed25519_signatures_expiry_and_replay_cache() -> None:
    priv, pub = generate_ed25519_keypair()
    verifier = ApprovalVerifier({"elder_human_1": pub})
    future = (datetime.now(UTC) + timedelta(minutes=5)).isoformat()
    past = (datetime.now(UTC) - timedelta(minutes=5)).isoformat()

    sig = sign_approval(
        priv,
        action_hash="1" * 64,
        merkle_root="2" * 64,
        expiry_utc=future,
        nonce="unique-nonce-001",
        signer_id="elder_human_1",
    )

    ok = verifier.verify(sig, expected_action_hash="1" * 64, expected_merkle_root="2" * 64)
    assert ok.valid
    assert ok.reason == "VERIFIED"

    # Replay of same nonce rejected
    replay = verifier.verify(sig, expected_action_hash="1" * 64, expected_merkle_root="2" * 64)
    assert not replay.valid
    assert replay.reason == "REPLAYED_NONCE"

    # Action hash mismatch rejected
    wrong_hash = verifier.verify(
        sign_approval(
            priv,
            action_hash="9" * 64,
            merkle_root="2" * 64,
            expiry_utc=future,
            nonce="unique-nonce-002",
            signer_id="elder_human_1",
        ),
        expected_action_hash="1" * 64,
        expected_merkle_root="2" * 64,
    )
    assert not wrong_hash.valid
    assert wrong_hash.reason == "ACTION_HASH_MISMATCH"

    # Expired signature rejected
    expired = verifier.verify(
        sign_approval(
            priv,
            action_hash="1" * 64,
            merkle_root="2" * 64,
            expiry_utc=past,
            nonce="unique-nonce-003",
            signer_id="elder_human_1",
        ),
        expected_action_hash="1" * 64,
        expected_merkle_root="2" * 64,
    )
    assert not expired.valid
    assert expired.reason == "SIGNATURE_EXPIRED"

    # Untrusted signer rejected
    other_priv, _ = generate_ed25519_keypair()
    untrusted = verifier.verify(
        sign_approval(
            other_priv,
            action_hash="1" * 64,
            merkle_root="2" * 64,
            expiry_utc=future,
            nonce="unique-nonce-004",
            signer_id="rogue_signer",
        )
    )
    assert not untrusted.valid
    assert "UNTRUSTED_SIGNER" in untrusted.reason
