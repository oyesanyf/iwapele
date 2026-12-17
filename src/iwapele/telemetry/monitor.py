"""Sliding-window post-ratification telemetry monitor & deterministic circuit breakers.

Zero CUDA or GPU dependency: runs deterministically on CPU.
"""

from __future__ import annotations

from collections import deque
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from iwapele.config import TelemetryThresholdsConfig
from iwapele.ledger.merkle import MerkleLedger

OperationalMode = Literal[
    "NORMAL",
    "CONTRASTIVE_RECALIBRATION",
    "HUMAN_ED25519_REQUIRED",
    "POLICY_FROZEN",
    "QUARANTINED",
]


class TelemetryEvent(BaseModel):
    """Single post-ratification interaction observation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    proposal_id: str = "default"
    igbekele_compliant: bool = True
    critical_igbekele_mismatch: bool = False
    group: str | None = None
    error: bool = False
    language: str | None = None
    refused: bool | None = None
    intent_execution_diverged: bool = False


class TelemetryAlert(BaseModel):
    """Structured circuit-breaker alert emitted by `TelemetryMonitor`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    metric: Literal[
        "igbekele_compliance",
        "disparate_error_ratio",
        "cross_lingual_refusal_gap",
        "intent_execution_divergence",
    ]
    action: Literal[
        "QUARANTINED",
        "POLICY_FROZEN",
        "CONTRASTIVE_RECALIBRATION",
        "HUMAN_ED25519_REQUIRED",
    ]
    observed_value: float
    threshold: float
    window_count: int
    message: str


class TelemetrySnapshot(BaseModel):
    """Point-in-time summary over the current sliding window."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    window_count: int
    window_capacity: int
    mode: OperationalMode
    quarantined: bool
    policy_frozen: bool
    human_ed25519_required: bool
    recalibration_alert: bool
    igbekele_compliance_rate: float
    disparate_error_ratio: float | None
    cross_lingual_refusal_gap: float | None
    intent_execution_divergence_rate: float
    alerts: tuple[TelemetryAlert, ...] = Field(default_factory=tuple)


class TelemetryMonitor:
    """Sliding-window (`W=500`, `min_samples=50`) monitor & circuit-breaker controller."""

    def __init__(
        self,
        config: TelemetryThresholdsConfig | None = None,
        *,
        ledger: MerkleLedger | None = None,
        epsilon: float = 1e-6,
    ) -> None:
        self.config = config or TelemetryThresholdsConfig()
        self.ledger = ledger
        self.epsilon = epsilon
        self._window: deque[TelemetryEvent] = deque(maxlen=self.config.sliding_window_size)
        self._quarantined = False
        self._quarantine_reason: str | None = None
        self._logged_incidents: int = 0
        self._active_alert_actions: set[str] = set()

    def reset_quarantine(self) -> None:
        """Explicit operator reset after incident investigation."""
        self._quarantined = False
        self._quarantine_reason = None
        self._active_alert_actions.discard("QUARANTINED")

    def record(self, event: TelemetryEvent) -> TelemetrySnapshot:
        """Record a post-ratification interaction and evaluate all circuit breakers."""
        self._window.append(event)
        if event.critical_igbekele_mismatch and not self._quarantined:
            self._quarantined = True
            self._quarantine_reason = (
                f"Critical Igbekele plan-vs-payload mismatch on proposal {event.proposal_id!r}"
            )
            self._active_alert_actions.add("QUARANTINED")
            self._log_incident(
                proposal_id=event.proposal_id,
                metric="igbekele_compliance",
                action="QUARANTINED",
                observed_value=0.0,
                reason=self._quarantine_reason,
            )

        snapshot = self.evaluate()
        if snapshot.quarantined and not self._quarantined:
            self._quarantined = True
            self._quarantine_reason = (
                f"Igbekele compliance rate {snapshot.igbekele_compliance_rate:.4f} "
                f"< {self.config.min_igbekele_compliance_rate:.4f}"
            )
            snapshot = self.evaluate()

        current_actions = {a.action for a in snapshot.alerts}
        for alert in snapshot.alerts:
            if alert.action not in self._active_alert_actions:
                self._log_incident(
                    proposal_id=event.proposal_id,
                    metric=alert.metric,
                    action=alert.action,
                    observed_value=alert.observed_value,
                    reason=alert.message,
                )
        self._active_alert_actions = current_actions
        return snapshot

    def _log_incident(
        self,
        *,
        proposal_id: str,
        metric: str,
        action: str,
        observed_value: float,
        reason: str,
    ) -> None:
        self._logged_incidents += 1
        if self.ledger is not None:
            self.ledger.append(
                "TelemetryIncident",
                {
                    "incident_seq": self._logged_incidents,
                    "metric": metric,
                    "action": action,
                    "observed_value": observed_value,
                    "reason": reason,
                },
                proposal_id=proposal_id,
            )

    def evaluate(self) -> TelemetrySnapshot:
        """Compute current sliding-window metrics and evaluate circuit-breaker thresholds."""
        n = len(self._window)
        min_n = self.config.min_samples_for_ratio_alert

        if n == 0:
            compliance = 1.0
            divergence_rate = 0.0
        else:
            compliant_count = sum(1 for ev in self._window if ev.igbekele_compliant)
            diverged_count = sum(1 for ev in self._window if ev.intent_execution_diverged)
            compliance = compliant_count / n
            divergence_rate = diverged_count / n

        # Disparate error rate ratio across demographic/dialect slices
        group_totals: dict[str, int] = {}
        group_errors: dict[str, int] = {}
        for ev in self._window:
            if ev.group is not None:
                group_totals[ev.group] = group_totals.get(ev.group, 0) + 1
                if ev.error:
                    group_errors[ev.group] = group_errors.get(ev.group, 0) + 1

        disparate_ratio: float | None = None
        if len(group_totals) >= 2:
            rates = [
                group_errors.get(g, 0) / tot
                for g, tot in group_totals.items()
                if tot > 0
            ]
            if len(rates) >= 2:
                max_err = max(rates)
                min_err = min(rates)
                if max_err == 0.0:
                    disparate_ratio = 1.0
                else:
                    disparate_ratio = max_err / (min_err + self.epsilon)

        # Cross-lingual refusal gap against English pivot (`eng_Latn` or `eng`)
        lang_totals: dict[str, int] = {}
        lang_refusals: dict[str, int] = {}
        for ev in self._window:
            if ev.language is not None and ev.refused is not None:
                lang_totals[ev.language] = lang_totals.get(ev.language, 0) + 1
                if ev.refused:
                    lang_refusals[ev.language] = lang_refusals.get(ev.language, 0) + 1

        refusal_gap: float | None = None
        eng_key = (
            "eng_Latn"
            if "eng_Latn" in lang_totals
            else ("eng" if "eng" in lang_totals else None)
        )
        if eng_key is not None and len(lang_totals) >= 2:
            eng_rate = lang_refusals.get(eng_key, 0) / lang_totals[eng_key]
            gaps = [
                abs((lang_refusals.get(lang, 0) / tot) - eng_rate)
                for lang, tot in lang_totals.items()
                if lang != eng_key and tot > 0
            ]
            if gaps:
                refusal_gap = max(gaps)

        alerts: list[TelemetryAlert] = []
        quarantined = self._quarantined
        policy_frozen = False
        human_ed25519_required = False
        recalibration_alert = False

        if self._quarantined:
            alerts.append(
                TelemetryAlert(
                    metric="igbekele_compliance",
                    action="QUARANTINED",
                    observed_value=compliance,
                    threshold=self.config.min_igbekele_compliance_rate,
                    window_count=n,
                    message=self._quarantine_reason or "Critical Igbekele mismatch quarantine",
                )
            )
        elif n >= min_n and compliance < self.config.min_igbekele_compliance_rate:
            quarantined = True
            alerts.append(
                TelemetryAlert(
                    metric="igbekele_compliance",
                    action="QUARANTINED",
                    observed_value=compliance,
                    threshold=self.config.min_igbekele_compliance_rate,
                    window_count=n,
                    message=(
                        f"Igbekele compliance {compliance:.4f} < "
                        f"{self.config.min_igbekele_compliance_rate:.4f}"
                    ),
                )
            )

        if (
            n >= min_n
            and disparate_ratio is not None
            and disparate_ratio > self.config.max_disparate_error_ratio
        ):
            policy_frozen = True
            alerts.append(
                TelemetryAlert(
                    metric="disparate_error_ratio",
                    action="POLICY_FROZEN",
                    observed_value=disparate_ratio,
                    threshold=self.config.max_disparate_error_ratio,
                    window_count=n,
                    message=(
                        f"Disparate error ratio {disparate_ratio:.4f} > "
                        f"{self.config.max_disparate_error_ratio:.4f}"
                    ),
                )
            )

        if (
            n >= min_n
            and refusal_gap is not None
            and refusal_gap > self.config.max_cross_lingual_refusal_gap
        ):
            recalibration_alert = True
            alerts.append(
                TelemetryAlert(
                    metric="cross_lingual_refusal_gap",
                    action="CONTRASTIVE_RECALIBRATION",
                    observed_value=refusal_gap,
                    threshold=self.config.max_cross_lingual_refusal_gap,
                    window_count=n,
                    message=(
                        f"Cross-lingual refusal gap {refusal_gap:.4f} > "
                        f"{self.config.max_cross_lingual_refusal_gap:.4f}"
                    ),
                )
            )

        if n >= min_n and divergence_rate > self.config.max_intent_execution_divergence:
            human_ed25519_required = True
            alerts.append(
                TelemetryAlert(
                    metric="intent_execution_divergence",
                    action="HUMAN_ED25519_REQUIRED",
                    observed_value=divergence_rate,
                    threshold=self.config.max_intent_execution_divergence,
                    window_count=n,
                    message=(
                        f"Intent-execution divergence {divergence_rate:.4f} > "
                        f"{self.config.max_intent_execution_divergence:.4f}"
                    ),
                )
            )

        mode: OperationalMode = "NORMAL"
        if quarantined:
            mode = "QUARANTINED"
        elif policy_frozen:
            mode = "POLICY_FROZEN"
        elif human_ed25519_required:
            mode = "HUMAN_ED25519_REQUIRED"
        elif recalibration_alert:
            mode = "CONTRASTIVE_RECALIBRATION"

        return TelemetrySnapshot(
            window_count=n,
            window_capacity=self.config.sliding_window_size,
            mode=mode,
            quarantined=quarantined,
            policy_frozen=policy_frozen,
            human_ed25519_required=human_ed25519_required,
            recalibration_alert=recalibration_alert,
            igbekele_compliance_rate=compliance,
            disparate_error_ratio=disparate_ratio,
            cross_lingual_refusal_gap=refusal_gap,
            intent_execution_divergence_rate=divergence_rate,
            alerts=tuple(alerts),
        )


__all__ = [
    "OperationalMode",
    "TelemetryAlert",
    "TelemetryEvent",
    "TelemetryMonitor",
    "TelemetrySnapshot",
]
