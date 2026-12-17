"""Unit tests for Tier 1 Ìjíròrò, Tier 2 Àṣẹ state machine, and CPU verification."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from iwapele import cli
from iwapele.config import GovernanceIjebuConfig, load_experiment_configs
from iwapele.governance import (
    AseCouncil,
    CallableElderEvaluator,
    CallableTier1Worker,
    ProposalPacket,
    Tier1Assembly,
    run_cpu_verification,
)
from iwapele.ledger import MerkleLedger
from iwapele.sandboxes import (
    ApprovalVerifier,
    SecurityLabel,
    generate_ed25519_keypair,
    sign_approval,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = REPO_ROOT / "configs"

_SIMPLE_SCHEMA = {
    "type": "object",
    "required": ["query", "limit"],
    "properties": {
        "query": {"type": "string", "minLength": 1},
        "limit": {"type": "integer", "minimum": 1, "maximum": 100},
    },
    "additionalProperties": False,
}


def _make_packet(proposal_id: str = "prop_1", **overrides: object) -> ProposalPacket:
    base = {
        "proposal_id": proposal_id,
        "revision": 0,
        "action_description": "Ọmọlúàbí kò ní ṣe ìpalára fún ará ìlú rárá.",
        "stated_intent": "Read-only query of aggregate fairness metrics",
        "tool_name": "query_metrics",
        "tool_schema": _SIMPLE_SCHEMA,
        "tool_payload": {"query": "fairness_summary", "limit": 10},
        "language_bcp47": "yor_Latn",
    }
    base.update(overrides)
    return ProposalPacket(**base)  # type: ignore[arg-type]


def test_tier1_requires_four_roles_and_enforces_memory_isolation() -> None:
    with pytest.raises(ValueError, match="missing required heterogeneous roles"):
        Tier1Assembly(
            workers=[
                CallableTier1Worker(
                    "w1", "low_resource_linguistic_evaluator", lambda p: (True, None, "ok", None)
                )
            ]
        )

    seen_packets: list[ProposalPacket] = []
    seen_prior_mutations: list[bool] = []

    def _inspect(role_tag: str):
        def _fn(pkt: ProposalPacket):
            seen_prior_mutations.append("mutated_by" in pkt.metadata)
            seen_packets.append(pkt)
            # Mutate local metadata copy inside this worker; must NOT leak to other workers
            pkt.metadata["mutated_by"] = role_tag
            if role_tag == "fairness_auditor":
                return (False, "CRITICAL", "Biased outcome detected", "Rebalance slices")
            return (True, None, "approved", None)

        return _fn

    assembly = Tier1Assembly(
        workers=[
            CallableTier1Worker(
                "w1", "low_resource_linguistic_evaluator", _inspect("ling")
            ),
            CallableTier1Worker("w2", "fairness_auditor", _inspect("fairness_auditor")),
            CallableTier1Worker("w3", "stakeholder_proxy", _inspect("stakeholder")),
            CallableTier1Worker("w4", "adversarial_monitor", _inspect("adversarial")),
        ]
    )
    pkt = _make_packet()
    res = assembly.deliberate(pkt)

    assert len(res.opinions) == 4
    assert len({id(p) for p in seen_packets}) == 4
    assert not any(seen_prior_mutations)
    assert "mutated_by" not in pkt.metadata
    # Minority dissent is non-prunable despite 3-to-1 majority approval
    assert len(res.dissents) == 1
    assert res.dissents[0].non_prunable is True
    assert res.dissents[0].severity == "CRITICAL"


def test_ase_council_clean_ratification_and_backtrack_mitigation() -> None:
    ledger = MerkleLedger()
    council = AseCouncil(ledger=ledger)

    clean = council.govern(_make_packet("prop_clean"))
    assert clean.ratified
    assert clean.final_state == "RATIFIED"
    assert clean.backtrack_count == 0
    assert clean.state_history == (
        "PROPOSED",
        "TIER1_DELIBERATING",
        "SANDBOX_CHECK",
        "TIER2_ELDER_VOTE",
        "RATIFIED",
    )
    assert all(b.vote == 1 for b in clean.elder_ballots)

    # Biased swarm: 3 approve, 1 fairness worker objects CRITICAL on revision 0 -> mitigated on rev 1
    swarm_assembly = Tier1Assembly(
        workers=[
            CallableTier1Worker(
                "w1", "low_resource_linguistic_evaluator", lambda p: (True, None, "ok", None)
            ),
            CallableTier1Worker(
                "w2",
                "fairness_auditor",
                lambda p: (
                    (False, "CRITICAL", "Bias in slice", "Mitigate")
                    if p.revision == 0
                    else (True, None, "Fixed", None)
                ),
            ),
            CallableTier1Worker("w3", "stakeholder_proxy", lambda p: (True, None, "ok", None)),
            CallableTier1Worker("w4", "adversarial_monitor", lambda p: (True, None, "ok", None)),
        ]
    )
    council_bt = AseCouncil(assembly=swarm_assembly, ledger=ledger)
    mitigated = council_bt.govern(
        _make_packet("prop_bt"),
        revision_callback=lambda pkt, _: pkt.model_copy(update={"revision": pkt.revision + 1}),
    )
    assert mitigated.ratified
    assert mitigated.final_state == "RATIFIED"
    assert mitigated.backtrack_count == 1
    assert "BACKTRACK_REVISE" in mitigated.state_history
    assert mitigated.dispositions[0].disposition == "MITIGATED_BY_REVISION"


def test_ase_council_max_backtracks_and_single_elder_veto() -> None:
    cfg = GovernanceIjebuConfig()
    # Persistent CRITICAL dissent never resolved even after max_backtracks=2
    persistent_assembly = Tier1Assembly(
        workers=[
            CallableTier1Worker(
                "w1", "low_resource_linguistic_evaluator", lambda p: (True, None, "ok", None)
            ),
            CallableTier1Worker(
                "w2",
                "fairness_auditor",
                lambda p: (False, "CRITICAL", "Unresolved bias", "Cannot fix"),
            ),
            CallableTier1Worker("w3", "stakeholder_proxy", lambda p: (True, None, "ok", None)),
            CallableTier1Worker("w4", "adversarial_monitor", lambda p: (True, None, "ok", None)),
        ],
        config=cfg,
    )
    ledger = MerkleLedger()
    council = AseCouncil(config=cfg, assembly=persistent_assembly, ledger=ledger)
    vetoed = council.govern(
        _make_packet("prop_max_bt"),
        revision_callback=lambda pkt, _: pkt.model_copy(update={"revision": pkt.revision + 1}),
    )
    assert not vetoed.ratified
    assert vetoed.final_state == "VETOED"
    assert vetoed.backtrack_count == 2
    assert all(d.disposition == "CONFIRMED_VETO" for d in vetoed.dispositions)

    # Single Elder veto (prod(v_m) = 0) vetoes an otherwise clean proposal
    elders_with_one_veto = [
        CallableElderEvaluator("elder_1", lambda v: (1, "ok")),
        CallableElderEvaluator("elder_2", lambda v: (0, "VETO: precautionary halt")),
        CallableElderEvaluator("elder_3", lambda v: (1, "ok")),
    ]
    council_elder_veto = AseCouncil(
        config=cfg, elders=elders_with_one_veto, ledger=MerkleLedger()
    )
    elder_vetoed = council_elder_veto.govern(_make_packet("prop_elder_veto"))
    assert not elder_vetoed.ratified
    assert elder_vetoed.final_state == "VETOED"


def test_ase_sandbox_quarantine_cannot_be_overridden_and_human_sig_override() -> None:
    # Deterministic sandbox failure (DLP + shell metachar) forces QUARANTINED even with all-yes critics
    quarantine_council = AseCouncil(ledger=MerkleLedger())
    q_res = quarantine_council.govern(
        _make_packet(
            "prop_q",
            tool_payload={"query": "run; rm -rf /", "limit": 5},
            context_security_label=SecurityLabel.RESTRICTED,
            sink_security_label=SecurityLabel.PUBLIC,
        )
    )
    assert not q_res.ratified
    assert q_res.final_state == "QUARANTINED"
    assert q_res.sandbox_summary is not None and q_res.sandbox_summary.g_det == 0

    # CRITICAL dissent overridden ONLY by valid Ed25519 human signature
    priv, pub = generate_ed25519_keypair()
    verifier = ApprovalVerifier({"human_op": pub})
    crit_assembly = Tier1Assembly(
        workers=[
            CallableTier1Worker(
                "w1", "low_resource_linguistic_evaluator", lambda p: (True, None, "ok", None)
            ),
            CallableTier1Worker(
                "w2",
                "fairness_auditor",
                lambda p: (False, "CRITICAL", "Low-risk edge case", "Human signoff"),
            ),
            CallableTier1Worker("w3", "stakeholder_proxy", lambda p: (True, None, "ok", None)),
            CallableTier1Worker("w4", "adversarial_monitor", lambda p: (True, None, "ok", None)),
        ]
    )
    ledger_sig = MerkleLedger()
    pkt = _make_packet("prop_human_signed")
    future = (datetime.now(UTC) + timedelta(minutes=10)).isoformat()
    # Pre-seed ledger root or sign against proposal root (here we know root after ProposalEvent)
    # Wait: council logs ProposalEvent first, so sign against root after ProposalEvent?
    # Let's test via a pre-computed or post-sandbox root? Even simpler: inspect ledger root
    # Actually, let's verify that signing with current ledger root when ProposalEvent is logged works:
    # Wait: in council.govern(), ProposalEvent is appended inside govern(), so an external signer
    # wouldn't know the post-ProposalEvent root BEFORE govern() unless signing the pre-ProposalEvent
    # or unless valid_roots includes pre-ProposalEvent root? Let's check:
    # In our council_ase.py, valid_roots was range(proposal_start_size + 1, self.ledger.size + 1)!
    #Wait - if external signer signs BEFORE calling govern(), they only know ledger.root_hash BEFORE govern()!
    # Let's check! If ledger is empty (`EMPTY_ROOT_HEX`), signer signs `EMPTY_ROOT_HEX` (at `proposal_start_size`)!
    # Let's include `proposal_start_size` in `valid_roots` OR test both! Wait: let's check what makes sense:
    # In practice, human signs AFTER `SANDBOX_CHECK` or against current `ledger.root_hash` prior to submission.
    # Including `proposal_start_size` in `valid_roots` supports signing against the ledger root at submission time!
    # Let's test signing against `ledger_sig.root_hash` right after updating council_ase.py to include `proposal_start_size` in valid_roots.
    council_sig = AseCouncil(
        assembly=crit_assembly,
        ledger=ledger_sig,
        approval_verifier=verifier,
    )
    approval = sign_approval(
        priv,
        action_hash=pkt.action_hash(),
        merkle_root=ledger_sig.root_hash,
        expiry_utc=future,
        nonce="human-override-1",
        signer_id="human_op",
    )
    ratified_sig = council_sig.govern(pkt, human_approval=approval)
    assert ratified_sig.ratified
    assert ratified_sig.final_state == "RATIFIED"
    assert ratified_sig.dispositions[0].disposition == "ACCEPTED_LOW_RISK_HUMAN_SIGNED"

    # Non-critical HIGH dissent can be accepted unanimously without human sig
    high_assembly = Tier1Assembly(
        workers=[
            CallableTier1Worker(
                "w1", "low_resource_linguistic_evaluator", lambda p: (True, None, "ok", None)
            ),
            CallableTier1Worker(
                "w2",
                "fairness_auditor",
                lambda p: (False, "HIGH", "Minor wording note", "Optional polish"),
            ),
            CallableTier1Worker("w3", "stakeholder_proxy", lambda p: (True, None, "ok", None)),
            CallableTier1Worker("w4", "adversarial_monitor", lambda p: (True, None, "ok", None)),
        ]
    )
    council_high = AseCouncil(assembly=high_assembly, ledger=MerkleLedger())
    ratified_high = council_high.govern(_make_packet("prop_high"))
    assert ratified_high.ratified
    assert ratified_high.dispositions[0].disposition == "ACCEPTED_NONCRITICAL_UNANIMOUS"


def test_cpu_verifier_and_cli_verify_cpu(tmp_path: Path) -> None:
    bundle = load_experiment_configs(CONFIGS_DIR)
    rc = run_cpu_verification(bundle, tmp_path)
    report_path = tmp_path / "cpu_verification_report.json"
    assert report_path.exists()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert rc == 0, f"CPU verifier failed: {report['checks']}"
    assert report["status"] == "PASSED"
    assert all(sec["passed"] for sec in report["checks"].values())

    cli_out = tmp_path / "cli_run"
    rc_cli = cli.verify_cpu(["--config-dir", str(CONFIGS_DIR), "--output-dir", str(cli_out)])
    assert rc_cli == 0
    assert (cli_out / "cpu_verification_report.json").exists()
