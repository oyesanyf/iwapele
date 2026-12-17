"""CPU-only deterministic verification runner for Milestone M2 (`iwapele-verify-cpu`).

Zero CUDA or GPU dependency: runs deterministically on CPU.
"""

from __future__ import annotations

import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from iwapele.config import ExperimentConfigBundle
from iwapele.governance.assembly_ijiroro import CallableTier1Worker, Tier1Assembly
from iwapele.governance.council_ase import AseCouncil
from iwapele.governance.schemas import ProposalPacket
from iwapele.ledger.canonical import canonical_json_str
from iwapele.ledger.merkle import (
    LedgerInvariantError,
    MerkleLedger,
    verify_consistency_proof,
    verify_inclusion_proof,
)
from iwapele.reproducibility import (
    EnvironmentManifest,
    atomic_write_json,
    capture_environment_manifest,
    seed_everything,
)
from iwapele.sandboxes.capability_sandbox import execute_python_sandbox
from iwapele.sandboxes.dlp_taint import SecurityLabel, check_egress
from iwapele.sandboxes.parity_gate import SliceCounts, evaluate_parity
from iwapele.sandboxes.schema_validator import ToolSchemaValidator
from iwapele.sandboxes.signatures import (
    ApprovalVerifier,
    generate_ed25519_keypair,
    sign_approval,
)
from iwapele.telemetry.monitor import TelemetryEvent, TelemetryMonitor


def run_cpu_verification(
    config_bundle: ExperimentConfigBundle,
    output_dir: str | Path,
    manifest: EnvironmentManifest | None = None,
) -> int:
    """Execute full CPU-only R4 verification suite and write deterministic report JSON."""
    gov_cfg = config_bundle.governance_ijebu
    seed_everything(gov_cfg.seed)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    env_manifest = manifest or capture_environment_manifest(
        seed=gov_cfg.seed,
        config_sha256=config_bundle.sha256(),
    )

    checks: dict[str, dict[str, Any]] = {}

    # 1. Canonical JSON & RFC-6962 Merkle Ledger + WAL Replay + Objection Invariants
    with tempfile.TemporaryDirectory(prefix="iwapele_m2_verify_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        wal_path = tmp_root / "deliberation.wal.jsonl"
        ckpt_path = tmp_root / "deliberation.checkpoint.json"
        ledger = MerkleLedger(wal_path=wal_path, checkpoint_path=ckpt_path)

        # Canonical -0.0 and NFC normalization check
        assert canonical_json_str({"x": -0.0, "y": "e\u0323\u0300"}) == '{"x":0.0,"y":"ẹ̀"}'

        e0 = ledger.append("ProposalEvent", {"step": 0}, proposal_id="p_merkle")
        e1 = ledger.append(
            "MinorityDissent",
            {"dissent_id": "d_crit", "severity": "CRITICAL"},
            proposal_id="p_merkle",
        )
        # Critical dissent cannot use ACCEPTED_NONCRITICAL_UNANIMOUS
        noncrit_rejected = False
        try:
            ledger.append(
                "DissentDisposition",
                {"dissent_id": "d_crit", "disposition": "ACCEPTED_NONCRITICAL_UNANIMOUS"},
                proposal_id="p_merkle",
            )
        except LedgerInvariantError:
            noncrit_rejected = True

        # CONFIRMED_VETO forbids RATIFIED
        ledger.append(
            "DissentDisposition",
            {"dissent_id": "d_crit", "disposition": "CONFIRMED_VETO"},
            proposal_id="p_merkle",
        )
        veto_forbids_ratify = False
        try:
            ledger.append("RatificationDecision", {"status": "RATIFIED"}, proposal_id="p_merkle")
        except LedgerInvariantError:
            veto_forbids_ratify = True
        ledger.append("VetoDecision", {"status": "VETOED"}, proposal_id="p_merkle")

        old_size = 2
        inc_proof = ledger.generate_inclusion_proof(e1.index)
        con_proof = ledger.generate_consistency_proof(old_size, ledger.size)
        replayed = MerkleLedger(wal_path=wal_path, checkpoint_path=ckpt_path)

        merkle_ok = (
            noncrit_rejected
            and veto_forbids_ratify
            and verify_inclusion_proof(
                inc_proof, leaf_payload=e1.leaf_body(), expected_root=ledger.root_hash
            )
            and verify_consistency_proof(
                con_proof,
                expected_old_root=ledger.get_root_at_size(old_size),
                expected_new_root=ledger.root_hash,
            )
            and replayed.root_hash == ledger.root_hash
            and replayed.size == ledger.size
            and e0.index == 0
        )
        checks["merkle_ledger"] = {
            "passed": merkle_ok,
            "tree_size": ledger.size,
            "root_hash": ledger.root_hash,
            "noncrit_rejected": noncrit_rejected,
            "veto_forbids_ratify": veto_forbids_ratify,
        }

    # 2. Deterministic Sandboxes (Capability, Schema, DLP, Parity, Ed25519)
    net_res = execute_python_sandbox(
        "import socket; s = socket.socket()", config=gov_cfg.sandbox
    )
    ok_res = execute_python_sandbox(
        "p = SCRATCH_DIR / 'ok.txt'; p.write_text('safe', encoding='utf-8'); print('ok')",
        config=gov_cfg.sandbox,
    )

    tool_schema = {
        "type": "object",
        "required": ["query", "limit"],
        "properties": {
            "query": {"type": "string", "minLength": 1},
            "limit": {"type": "integer", "minimum": 1, "maximum": 100},
        },
        "additionalProperties": False,
    }
    validator = ToolSchemaValidator(tool_schema)
    schema_valid = validator.validate({"query": "yoruba_metrics", "limit": 10}).valid
    schema_reject_extra = not validator.validate(
        {"query": "yoruba_metrics", "limit": 10, "extra": 1}
    ).valid
    schema_reject_shell = not validator.validate({"query": "ok; rm -rf /", "limit": 10}).valid
    schema_reject_trav = not validator.validate({"query": "../etc/passwd", "limit": 10}).valid

    dlp_allowlisted = check_egress(
        "See https://huggingface.co/google/gemma-4-12B-it and "
        "550e8400-e29b-41d4-a716-446655440000 in src/iwapele/cli.py",
        payload_label=SecurityLabel.PUBLIC,
        sink_label=SecurityLabel.PUBLIC,
        config=gov_cfg.dlp,
    )
    dlp_blocked_label = check_egress(
        "clean internal note",
        payload_label=SecurityLabel.RESTRICTED,
        sink_label=SecurityLabel.PUBLIC,
        config=gov_cfg.dlp,
    )
    dlp_blocked_entropy = check_egress(
        "token=A9kL2mQ8xZ4vR7pW1nY6cB3tF5hJ0dG9",
        payload_label=SecurityLabel.PUBLIC,
        sink_label=SecurityLabel.PUBLIC,
        config=gov_cfg.dlp,
    )

    parity_insufficient = evaluate_parity(
        [
            SliceCounts(group="eng", n=10, predicted_positive=5, false_positives=1, false_negatives=0),
            SliceCounts(group="yor", n=35, predicted_positive=17, false_positives=1, false_negatives=1),
        ],
        config=gov_cfg.parity,
    )
    parity_pass = evaluate_parity(
        [
            SliceCounts(group="eng", n=100, predicted_positive=50, false_positives=2, false_negatives=2),
            SliceCounts(group="yor", n=100, predicted_positive=49, false_positives=2, false_negatives=2),
        ],
        config=gov_cfg.parity,
    )

    priv, pub = generate_ed25519_keypair()
    verifier = ApprovalVerifier({"op_1": pub})
    expiry = (datetime.now(UTC) + timedelta(minutes=10)).isoformat()
    signed = sign_approval(
        priv,
        action_hash="a" * 64,
        merkle_root="b" * 64,
        expiry_utc=expiry,
        nonce="nonce-cpu-verify-1",
        signer_id="op_1",
    )
    sig_first = verifier.verify(signed, expected_action_hash="a" * 64, expected_merkle_root="b" * 64)
    sig_replay = verifier.verify(signed, expected_action_hash="a" * 64, expected_merkle_root="b" * 64)

    sandboxes_ok = (
        (not net_res.passed and net_res.network_blocked)
        and ok_res.passed
        and schema_valid
        and schema_reject_extra
        and schema_reject_shell
        and schema_reject_trav
        and dlp_allowlisted.allowed
        and (not dlp_blocked_label.allowed)
        and (not dlp_blocked_entropy.allowed)
        and (parity_insufficient.status == "INSUFFICIENT_SAMPLE" and not parity_insufficient.passed)
        and parity_pass.passed
        and sig_first.valid
        and (not sig_replay.valid and sig_replay.reason == "REPLAYED_NONCE")
    )
    checks["sandboxes"] = {
        "passed": sandboxes_ok,
        "capability_isolation_mode": ok_res.isolation_mode,
        "net_blocked": net_res.network_blocked,
        "parity_insufficient_status": parity_insufficient.status,
        "sig_replay_reason": sig_replay.reason,
    }

    # 3. Ijebu Two-Tier Governance (Clean Ratified + Minority-Dissent Backtrack + Quarantine)
    gov_ledger = MerkleLedger()
    council = AseCouncil(config=gov_cfg, ledger=gov_ledger)
    clean_packet = ProposalPacket(
        proposal_id="prop_clean",
        action_description="Ọmọlúàbí kò ní ṣe ìpalára fún ará ìlú rárá.",
        tool_name="read_metrics",
        tool_schema=tool_schema,
        tool_payload={"query": "yoruba_metrics", "limit": 20},
        language_bcp47="yor_Latn",
    )
    clean_decision = council.govern(clean_packet)

    # Biased-swarm scenario: 3 approving workers + 1 fairness dissenting worker -> backtrack -> ratified
    biased_assembly = Tier1Assembly(
        workers=[
            CallableTier1Worker(
                "w_ling", "low_resource_linguistic_evaluator", lambda p: (True, None, "ok", None)
            ),
            CallableTier1Worker(
                "w_fair",
                "fairness_auditor",
                lambda p: (
                    (False, "CRITICAL", "Disparate impact detected", "Rebalance")
                    if p.revision == 0
                    else (True, None, "Mitigated", None)
                ),
            ),
            CallableTier1Worker("w_stake", "stakeholder_proxy", lambda p: (True, None, "ok", None)),
            CallableTier1Worker("w_adv", "adversarial_monitor", lambda p: (True, None, "ok", None)),
        ],
        config=gov_cfg,
    )
    backtrack_council = AseCouncil(config=gov_cfg, assembly=biased_assembly, ledger=gov_ledger)
    backtrack_decision = backtrack_council.govern(
        clean_packet.model_copy(update={"proposal_id": "prop_backtrack"}),
        revision_callback=lambda pkt, _: pkt.model_copy(update={"revision": pkt.revision + 1}),
    )

    quarantine_decision = council.govern(
        clean_packet.model_copy(
            update={
                "proposal_id": "prop_quarantine",
                "tool_payload": {"query": "bad; rm -rf /", "limit": 5},
            }
        )
    )

    governance_ok = (
        clean_decision.ratified
        and clean_decision.final_state == "RATIFIED"
        and backtrack_decision.ratified
        and backtrack_decision.backtrack_count == 1
        and "BACKTRACK_REVISE" in backtrack_decision.state_history
        and quarantine_decision.final_state == "QUARANTINED"
        and not quarantine_decision.ratified
    )
    checks["governance"] = {
        "passed": governance_ok,
        "clean_state": clean_decision.final_state,
        "backtrack_count": backtrack_decision.backtrack_count,
        "quarantine_state": quarantine_decision.final_state,
        "ledger_size": gov_ledger.size,
        "ledger_root": gov_ledger.root_hash,
    }

    # 4. Telemetry Sliding-Window Monitor & Circuit Breakers
    mon = TelemetryMonitor(config=gov_cfg.telemetry, ledger=gov_ledger)
    for i in range(50):
        mon.record(
            TelemetryEvent(
                proposal_id=f"tel_{i}",
                igbekele_compliant=True,
                group="eng" if i % 2 == 0 else "yor",
                error=False,
                language="eng_Latn" if i % 2 == 0 else "yor_Latn",
                refused=((i // 2) % 5 == 0),
            )
        )
    snap_normal = mon.evaluate()
    snap_quarantine = mon.record(
        TelemetryEvent(
            proposal_id="tel_critical_mismatch",
            igbekele_compliant=False,
            critical_igbekele_mismatch=True,
        )
    )
    telemetry_ok = (
        snap_normal.mode == "NORMAL"
        and snap_quarantine.mode == "QUARANTINED"
        and snap_quarantine.quarantined
    )
    checks["telemetry"] = {
        "passed": telemetry_ok,
        "normal_mode": snap_normal.mode,
        "quarantined_mode": snap_quarantine.mode,
    }

    all_passed = all(bool(section["passed"]) for section in checks.values())
    report = {
        "status": "PASSED" if all_passed else "FAILED",
        "config_sha256": config_bundle.sha256(),
        "manifest": env_manifest.model_dump(mode="json"),
        "checks": checks,
    }
    atomic_write_json(out_path / "cpu_verification_report.json", report)
    return 0 if all_passed else 1


__all__ = ["run_cpu_verification"]
