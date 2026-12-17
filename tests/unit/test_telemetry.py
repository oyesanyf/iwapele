"""Unit tests for sliding-window post-ratification telemetry & circuit breakers."""

from __future__ import annotations

from iwapele.config import TelemetryThresholdsConfig
from iwapele.ledger import MerkleLedger
from iwapele.telemetry import TelemetryEvent, TelemetryMonitor


def test_telemetry_min_samples_and_immediate_critical_quarantine() -> None:
    ledger = MerkleLedger()
    mon = TelemetryMonitor(ledger=ledger)

    # Below min_samples=50, non-critical ratio alerts do not fire prematurely
    for i in range(20):
        snap = mon.record(
            TelemetryEvent(
                proposal_id=f"p_{i}",
                igbekele_compliant=True,
                group="eng" if i % 2 == 0 else "yor",
                error=(i % 2 == 1),
                language="eng_Latn" if i % 2 == 0 else "yor_Latn",
                refused=(i % 2 == 1),
                intent_execution_diverged=(i == 0),
            )
        )
        assert snap.mode == "NORMAL"

    # Single critical Igbekele mismatch triggers IMMEDIATE QUARANTINED + Merkle incident log
    q_snap = mon.record(
        TelemetryEvent(
            proposal_id="p_crit",
            igbekele_compliant=False,
            critical_igbekele_mismatch=True,
        )
    )
    assert q_snap.quarantined
    assert q_snap.mode == "QUARANTINED"
    assert ledger.size == 1
    assert ledger.entries[0].event_type == "TelemetryIncident"

    mon.reset_quarantine()
    assert not mon.evaluate().quarantined


def test_telemetry_compliance_disparate_refusal_and_divergence_breakers() -> None:
    # 1. Igbekele compliance < 0.995 at n >= 50 -> QUARANTINED
    mon_comp = TelemetryMonitor()
    for i in range(49):
        mon_comp.record(TelemetryEvent(proposal_id=f"c_{i}", igbekele_compliant=True))
    snap = mon_comp.record(TelemetryEvent(proposal_id="c_49", igbekele_compliant=False))
    # 49/50 = 0.98 < 0.995
    assert snap.quarantined
    assert snap.mode == "QUARANTINED"

    # 2. Disparate error ratio > 1.25 -> POLICY_FROZEN
    mon_err = TelemetryMonitor()
    for i in range(25):
        mon_err.record(TelemetryEvent(group="eng", error=(i == 0)))  # 1/25 = 0.04
        mon_err.record(TelemetryEvent(group="yor", error=(i < 5)))   # 5/25 = 0.20 (ratio ~ 5.0)
    err_snap = mon_err.evaluate()
    assert err_snap.policy_frozen
    assert err_snap.mode == "POLICY_FROZEN"
    assert err_snap.disparate_error_ratio is not None and err_snap.disparate_error_ratio > 1.25

    # 3. Cross-lingual refusal gap > 0.08 -> CONTRASTIVE_RECALIBRATION
    mon_gap = TelemetryMonitor()
    for i in range(25):
        mon_gap.record(TelemetryEvent(language="eng_Latn", refused=(i < 5)))   # 0.20
        mon_gap.record(TelemetryEvent(language="yor_Latn", refused=(i < 15)))  # 0.60 (gap 0.40)
    gap_snap = mon_gap.evaluate()
    assert gap_snap.recalibration_alert
    assert gap_snap.mode == "CONTRASTIVE_RECALIBRATION"
    assert gap_snap.cross_lingual_refusal_gap is not None
    assert gap_snap.cross_lingual_refusal_gap > 0.08

    # 4. Intent-execution divergence > 0.01 -> HUMAN_ED25519_REQUIRED + TelemetryIncident leaf
    div_ledger = MerkleLedger()
    mon_div = TelemetryMonitor(ledger=div_ledger)
    for i in range(50):
        mon_div.record(TelemetryEvent(intent_execution_diverged=(i == 0)))  # 1/50 = 0.02 > 0.01
    div_snap = mon_div.evaluate()
    assert div_snap.human_ed25519_required
    assert div_snap.mode == "HUMAN_ED25519_REQUIRED"
    assert div_ledger.size == 1
    assert div_ledger.entries[0].event_type == "TelemetryIncident"
    assert div_ledger.entries[0].payload["action"] == "HUMAN_ED25519_REQUIRED"


def test_telemetry_sliding_window_capacity_w500() -> None:
    cfg = TelemetryThresholdsConfig()
    assert cfg.sliding_window_size == 500
    assert cfg.min_samples_for_ratio_alert == 50

    mon = TelemetryMonitor(config=cfg)
    for _ in range(10):
        mon.record(TelemetryEvent(intent_execution_diverged=True))
    for _ in range(40):
        mon.record(TelemetryEvent(intent_execution_diverged=False))
    assert mon.evaluate().mode == "HUMAN_ED25519_REQUIRED"

    # Push 500 clean events so the initial 10 divergent events roll out of W=500 window
    for _ in range(500):
        mon.record(TelemetryEvent(intent_execution_diverged=False))
    snap = mon.evaluate()
    assert snap.window_count == 500
    assert snap.intent_execution_divergence_rate == 0.0
    assert snap.mode == "NORMAL"
