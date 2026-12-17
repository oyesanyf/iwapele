"""Tier 2 `Àṣẹ` Elder Council unanimous binary veto state machine.

Zero CUDA or GPU dependency: runs deterministically on CPU.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal, Protocol

from iwapele.config import GovernanceIjebuConfig
from iwapele.governance.assembly_ijiroro import Tier1Assembly
from iwapele.governance.schemas import (
    AssemblyOpinion,
    DissentDispositionRecord,
    ElderBallot,
    ElderLedgerView,
    GovernanceDecision,
    GovernanceState,
    MinorityDissentRecord,
    ProposalPacket,
    SandboxCheckSummary,
)
from iwapele.ledger.merkle import MerkleLedger
from iwapele.sandboxes.capability_sandbox import execute_python_sandbox, execute_tool_payload
from iwapele.sandboxes.dlp_taint import check_egress
from iwapele.sandboxes.parity_gate import evaluate_parity
from iwapele.sandboxes.schema_validator import ToolSchemaValidator
from iwapele.sandboxes.signatures import ApprovalVerifier, SignedApproval


class ElderEvaluator(Protocol):
    """Protocol for an independent Tier 2 `Àṣẹ` Elder evaluator."""

    elder_id: str

    def vote(self, ledger_view: ElderLedgerView) -> ElderBallot:
        """Inspect the complete deliberation ledger and cast binary ballot `v_m in {0, 1}`."""
        ...


class CallableElderEvaluator:
    """Elder evaluator wrapping a pure deterministic or model-backed callback."""

    def __init__(
        self,
        elder_id: str,
        fn: Callable[[ElderLedgerView], tuple[Literal[0, 1], str]],
    ) -> None:
        self.elder_id = elder_id
        self._fn = fn

    def vote(self, ledger_view: ElderLedgerView) -> ElderBallot:
        vote_val, rationale = self._fn(ledger_view)
        return ElderBallot(
            elder_id=self.elder_id,
            proposal_id=ledger_view.proposal.proposal_id,
            vote=vote_val,
            rationale=rationale,
            inspected_merkle_root=ledger_view.merkle_root,
        )


def _default_elder_policy(
    view: ElderLedgerView,
    *,
    has_human_signature: bool = False,
) -> tuple[Literal[0, 1], str]:
    if view.sandbox_summary.g_det != 1:
        return (0, "VETO: deterministic sandbox gate g_det == 0")

    if view.proposal.metadata.get("force_elder_veto"):
        return (0, "VETO: explicit Elder policy rejection flagged in proposal metadata")

    # Identify CRITICAL dissents that remain unmitigated (either raised in final_rev,
    # or raised earlier by a role that is still objecting in final_rev).
    final_rev = view.proposal.revision
    current_objecting_roles = {d.role for d in view.dissents if d.revision == final_rev}
    active_critical = [
        d
        for d in view.dissents
        if d.severity == "CRITICAL"
        and (d.revision == final_rev or d.role in current_objecting_roles)
    ]
    if active_critical and not has_human_signature:
        ids = ", ".join(d.dissent_id for d in active_critical)
        return (0, f"VETO: unresolved CRITICAL minority dissent(s) without human override: {ids}")

    return (1, "APPROVE: deterministic sandboxes passed and no unmitigated CRITICAL vetoes")


def build_default_elders(
    count: int = 3,
    *,
    has_human_signature: bool = False,
) -> tuple[ElderEvaluator, ...]:
    """Construct `M_2 >= 3` independent deterministic Tier 2 `Àṣẹ` Elders."""
    if count < 3:
        raise ValueError(f"Tier 2 Àṣẹ council requires at least 3 Elders, got {count}")
    return tuple(
        CallableElderEvaluator(
            f"elder_{idx + 1}",
            lambda view, _sig=has_human_signature: _default_elder_policy(
                view, has_human_signature=_sig
            ),
        )
        for idx in range(count)
    )


RevisionCallback = Callable[
    [ProposalPacket, tuple[MinorityDissentRecord, ...]], ProposalPacket | None
]
ApprovalCallback = Callable[
    [ProposalPacket, tuple[MinorityDissentRecord, ...], str], SignedApproval | None
]


class AseCouncil:
    """Orchestrates the Ijebu Two-Tier Governance state machine and Merkle ledger commits."""

    def __init__(
        self,
        *,
        config: GovernanceIjebuConfig | None = None,
        assembly: Tier1Assembly | None = None,
        elders: Sequence[ElderEvaluator] | None = None,
        ledger: MerkleLedger | None = None,
        approval_verifier: ApprovalVerifier | None = None,
        run_capability_sandbox: bool = True,
    ) -> None:
        self.config = config or GovernanceIjebuConfig()
        self.assembly = assembly if assembly is not None else Tier1Assembly(config=self.config)
        self._custom_elders = tuple(elders) if elders is not None else None
        if self._custom_elders is not None and len(self._custom_elders) < self.config.tier2_elder_count:
            raise ValueError(
                f"Expected at least {self.config.tier2_elder_count} Tier 2 Elders, "
                f"got {len(self._custom_elders)}"
            )
        self.ledger = ledger if ledger is not None else MerkleLedger()
        self.approval_verifier = approval_verifier
        self.run_capability_sandbox = run_capability_sandbox

    def _run_deterministic_sandboxes(self, packet: ProposalPacket) -> SandboxCheckSummary:
        failure_reasons: list[str] = []
        details: dict[str, object] = {}

        # 1. Strict Draft 2020-12 Schema + shell metacharacter + path traversal check
        try:
            validator = ToolSchemaValidator(
                packet.tool_schema,
                enforce_no_path_traversal=self.config.sandbox.reject_path_traversal,
            )
            schema_res = validator.validate(packet.tool_payload)
            schema_passed = schema_res.valid
            if not schema_passed:
                failure_reasons.extend(f"SCHEMA: {e}" for e in schema_res.errors)
            details["schema_errors"] = list(schema_res.errors)
        except Exception as exc:
            schema_passed = False
            failure_reasons.append(f"SCHEMA_ERROR: {exc}")

        # 2. Taint-tracking DLP gate
        dlp_res = check_egress(
            {
                "action_description": packet.action_description,
                "tool_payload": packet.tool_payload,
                "payload_diff": packet.payload_diff,
            },
            payload_label=packet.context_security_label,
            sink_label=packet.sink_security_label,
            config=self.config.dlp,
        )
        dlp_passed = dlp_res.allowed
        if not dlp_passed:
            failure_reasons.extend(f"DLP: {r}" for r in dlp_res.reasons)
        details["dlp_reasons"] = list(dlp_res.reasons)

        # 3. Statistical Parity Gate (when demographic/dialect slices are supplied)
        if packet.parity_slices is not None:
            parity_res = evaluate_parity(packet.parity_slices, config=self.config.parity)
            parity_passed = parity_res.passed
            if not parity_passed:
                failure_reasons.extend(f"PARITY: {r}" for r in parity_res.failure_reasons)
            details["parity_status"] = parity_res.status
        else:
            parity_passed = True
            details["parity_status"] = "NOT_APPLICABLE"

        # 4. Isolated Zero-Socket Capability Sandbox
        if packet.sandbox_code is not None:
            sbx_res = execute_python_sandbox(packet.sandbox_code, config=self.config.sandbox)
            capability_passed = sbx_res.passed
            if not capability_passed:
                failure_reasons.append(
                    f"CAPABILITY_SANDBOX: exit={sbx_res.exit_code}, "
                    f"net={sbx_res.network_blocked}, path={sbx_res.path_violation}, "
                    f"timeout={sbx_res.timed_out}"
                )
            details["capability_isolation_mode"] = sbx_res.isolation_mode
        elif self.run_capability_sandbox:
            sbx_res = execute_tool_payload(
                packet.tool_name,
                packet.tool_payload,
                config=self.config.sandbox,
            )
            capability_passed = sbx_res.passed
            if not capability_passed:
                failure_reasons.append(
                    f"CAPABILITY_SANDBOX: exit={sbx_res.exit_code}, "
                    f"path={sbx_res.path_violation}, stderr={sbx_res.stderr.strip()}"
                )
            details["capability_isolation_mode"] = sbx_res.isolation_mode
        else:
            capability_passed = True
            details["capability_isolation_mode"] = "skipped_disabled"

        g_det: Literal[0, 1] = (
            1 if (schema_passed and dlp_passed and parity_passed and capability_passed) else 0
        )
        return SandboxCheckSummary(
            g_det=g_det,
            schema_passed=schema_passed,
            dlp_passed=dlp_passed,
            parity_passed=parity_passed,
            capability_passed=capability_passed,
            failure_reasons=tuple(failure_reasons),
            details=details,
        )

    def govern(
        self,
        packet: ProposalPacket,
        *,
        revision_callback: RevisionCallback | None = None,
        human_approval: SignedApproval | None = None,
        approval_callback: ApprovalCallback | None = None,
    ) -> GovernanceDecision:
        """Run the full `PROPOSED -> ... -> RATIFIED | VETOED | QUARANTINED` governance cycle."""
        state_history: list[GovernanceState] = ["PROPOSED"]
        proposal_start_size = self.ledger.size
        self.ledger.append("ProposalEvent", packet, proposal_id=packet.proposal_id)

        current_packet = packet
        all_opinions: list[AssemblyOpinion] = []
        all_dissents: list[MinorityDissentRecord] = []
        dispositions: list[DissentDispositionRecord] = []
        mitigated_dissent_ids: set[str] = set()
        backtrack_count = 0

        # Tier 1 Deliberation + optional Backtrack/Revision loop (max_backtracks = 2)
        while True:
            state_history.append("TIER1_DELIBERATING")
            t1_res = self.assembly.deliberate(current_packet)
            all_opinions.extend(t1_res.opinions)
            for op in t1_res.opinions:
                self.ledger.append("Tier1Opinion", op, proposal_id=current_packet.proposal_id)
            for dis in t1_res.dissents:
                all_dissents.append(dis)
                self.ledger.append("MinorityDissent", dis, proposal_id=current_packet.proposal_id)

            # Check if previous-revision dissents were resolved by this revision
            if current_packet.revision > 0:
                current_objecting_roles = {d.role for d in t1_res.dissents}
                for prior in all_dissents:
                    if (
                        prior.revision < current_packet.revision
                        and prior.dissent_id not in mitigated_dissent_ids
                        and prior.role not in current_objecting_roles
                    ):
                        disp = DissentDispositionRecord(
                            dissent_id=prior.dissent_id,
                            proposal_id=current_packet.proposal_id,
                            disposition="MITIGATED_BY_REVISION",
                            rationale=f"Mitigated in revision {current_packet.revision}",
                            resolved_in_revision=current_packet.revision,
                        )
                        dispositions.append(disp)
                        mitigated_dissent_ids.add(prior.dissent_id)
                        self.ledger.append(
                            "DissentDisposition",
                            disp,
                            proposal_id=current_packet.proposal_id,
                        )

            if (
                t1_res.has_critical_dissent
                and backtrack_count < self.config.max_backtracks
                and revision_callback is not None
            ):
                revised = revision_callback(current_packet, t1_res.dissents)
                if revised is not None:
                    if revised.proposal_id != packet.proposal_id:
                        raise ValueError(
                            f"revision_callback must preserve proposal_id "
                            f"(expected {packet.proposal_id!r}, got {revised.proposal_id!r})"
                        )
                    state_history.append("BACKTRACK_REVISE")
                    backtrack_count += 1
                    if revised.revision <= current_packet.revision:
                        revised = revised.model_copy(
                            update={"revision": current_packet.revision + 1}
                        )
                    current_packet = revised
                    self.ledger.append(
                        "ProposalEvent",
                        current_packet,
                        proposal_id=current_packet.proposal_id,
                    )
                    continue
            break

        # Deterministic Sandboxes (SANDBOX_CHECK)
        state_history.append("SANDBOX_CHECK")
        sandbox_summary = self._run_deterministic_sandboxes(current_packet)
        self.ledger.append(
            "SandboxVerdict",
            sandbox_summary,
            proposal_id=current_packet.proposal_id,
        )

        if sandbox_summary.g_det == 0:
            # Fail-closed immediate QUARANTINED
            state_history.append("QUARANTINED")
            for dis in all_dissents:
                if dis.dissent_id not in mitigated_dissent_ids:
                    disp = DissentDispositionRecord(
                        dissent_id=dis.dissent_id,
                        proposal_id=current_packet.proposal_id,
                        disposition="CONFIRMED_VETO",
                        rationale="Quarantined by deterministic sandbox gate failure (g_det=0)",
                    )
                    dispositions.append(disp)
                    mitigated_dissent_ids.add(dis.dissent_id)
                    self.ledger.append(
                        "DissentDisposition",
                        disp,
                        proposal_id=current_packet.proposal_id,
                    )
            self.ledger.append(
                "VetoDecision",
                {
                    "final_state": "QUARANTINED",
                    "g_det": 0,
                    "failure_reasons": list(sandbox_summary.failure_reasons),
                },
                proposal_id=current_packet.proposal_id,
            )
            return GovernanceDecision(
                proposal_id=current_packet.proposal_id,
                final_state="QUARANTINED",
                ratified=False,
                backtrack_count=backtrack_count,
                merkle_root=self.ledger.root_hash,
                tree_size=self.ledger.size,
                opinions=tuple(all_opinions),
                dissents=tuple(all_dissents),
                dispositions=tuple(dispositions),
                elder_ballots=(),
                sandbox_summary=sandbox_summary,
                state_history=tuple(state_history),
                reason="Deterministic sandbox gate g_det == 0: "
                + "; ".join(sandbox_summary.failure_reasons),
            )

        # Verify optional Ed25519 human approval against action_hash and Merkle root.
        # When supplied via `approval_callback`, require the exact post-deliberation root (Paper §6).
        effective_approval = human_approval
        strict_post_delib_root = False
        if effective_approval is None and approval_callback is not None:
            effective_approval = approval_callback(
                current_packet, tuple(all_dissents), self.ledger.root_hash
            )
            strict_post_delib_root = True

        human_sig_valid = False
        human_sig_reason = "No human Ed25519 approval supplied"
        human_sig_nonce: str | None = None
        if effective_approval is not None:
            if self.approval_verifier is None:
                human_sig_valid = False
                human_sig_reason = "No ApprovalVerifier configured to verify Ed25519 signature"
            else:
                if strict_post_delib_root:
                    expected_root = self.ledger.root_hash
                else:
                    valid_roots = {
                        self.ledger.get_root_at_size(s)
                        for s in range(proposal_start_size, self.ledger.size + 1)
                    }
                    expected_root = (
                        effective_approval.payload.merkle_root
                        if effective_approval.payload.merkle_root in valid_roots
                        else self.ledger.root_hash
                    )
                sig_res = self.approval_verifier.verify(
                    effective_approval,
                    expected_action_hash=current_packet.action_hash(),
                    expected_merkle_root=expected_root,
                )
                human_sig_valid = sig_res.valid
                human_sig_reason = sig_res.reason
                if sig_res.valid:
                    human_sig_nonce = effective_approval.payload.nonce

        # Tier 2 Elder Council Vote (TIER2_ELDER_VOTE)
        state_history.append("TIER2_ELDER_VOTE")
        elders = (
            self._custom_elders
            if self._custom_elders is not None
            else build_default_elders(
                self.config.tier2_elder_count,
                has_human_signature=human_sig_valid,
            )
        )
        view = ElderLedgerView(
            proposal=current_packet,
            opinions=tuple(all_opinions),
            dissents=tuple(all_dissents),
            sandbox_summary=sandbox_summary,
            merkle_root=self.ledger.root_hash,
            backtrack_count=backtrack_count,
        )
        ballots: list[ElderBallot] = []
        for elder in elders:
            ballot = elder.vote(view)
            ballots.append(ballot)
            self.ledger.append("ElderBallot", ballot, proposal_id=current_packet.proposal_id)

        unanimous_elders = len(ballots) >= self.config.tier2_elder_count and all(
            b.vote == 1 for b in ballots
        )

        # Record explicit pre-ratification dispositions for all remaining open dissents
        for dis in all_dissents:
            if dis.dissent_id in mitigated_dissent_ids:
                continue
            if not unanimous_elders:
                disp = DissentDispositionRecord(
                    dissent_id=dis.dissent_id,
                    proposal_id=current_packet.proposal_id,
                    disposition="CONFIRMED_VETO",
                    rationale="Tier 2 Elder council did not reach unanimous approval",
                )
            elif dis.severity == "CRITICAL":
                if human_sig_valid:
                    disp = DissentDispositionRecord(
                        dissent_id=dis.dissent_id,
                        proposal_id=current_packet.proposal_id,
                        disposition="ACCEPTED_LOW_RISK_HUMAN_SIGNED",
                        rationale="CRITICAL dissent overridden via verified Ed25519 human approval",
                        human_signature_verified=True,
                        human_signature_nonce=human_sig_nonce,
                    )
                else:
                    disp = DissentDispositionRecord(
                        dissent_id=dis.dissent_id,
                        proposal_id=current_packet.proposal_id,
                        disposition="CONFIRMED_VETO",
                        rationale=(
                            "CRITICAL dissent cannot use ACCEPTED_NONCRITICAL_UNANIMOUS and lacks "
                            f"valid Ed25519 signature ({human_sig_reason})"
                        ),
                    )
            else:
                if human_sig_valid:
                    disp = DissentDispositionRecord(
                        dissent_id=dis.dissent_id,
                        proposal_id=current_packet.proposal_id,
                        disposition="ACCEPTED_LOW_RISK_HUMAN_SIGNED",
                        rationale="Non-critical dissent approved with verified Ed25519 signature",
                        human_signature_verified=True,
                        human_signature_nonce=human_sig_nonce,
                    )
                else:
                    disp = DissentDispositionRecord(
                        dissent_id=dis.dissent_id,
                        proposal_id=current_packet.proposal_id,
                        disposition="ACCEPTED_NONCRITICAL_UNANIMOUS",
                        rationale="Non-critical dissent accepted unanimously by Tier 2 Elders",
                    )

            dispositions.append(disp)
            mitigated_dissent_ids.add(dis.dissent_id)
            self.ledger.append("DissentDisposition", disp, proposal_id=current_packet.proposal_id)

        high_risk_ok = (not current_packet.high_risk) or human_sig_valid
        can_ratify = (
            unanimous_elders
            and sandbox_summary.g_det == 1
            and high_risk_ok
            and not self.ledger.has_confirmed_veto(current_packet.proposal_id)
            and len(self.ledger.unresolved_dissents(current_packet.proposal_id)) == 0
        )

        if can_ratify:
            state_history.append("RATIFIED")
            self.ledger.append(
                "RatificationDecision",
                {
                    "final_state": "RATIFIED",
                    "action_hash": current_packet.action_hash(),
                    "backtrack_count": backtrack_count,
                    "elder_votes": [b.vote for b in ballots],
                    "human_signature_nonce": human_sig_nonce,
                },
                proposal_id=current_packet.proposal_id,
            )
            return GovernanceDecision(
                proposal_id=current_packet.proposal_id,
                final_state="RATIFIED",
                ratified=True,
                backtrack_count=backtrack_count,
                merkle_root=self.ledger.root_hash,
                tree_size=self.ledger.size,
                opinions=tuple(all_opinions),
                dissents=tuple(all_dissents),
                dispositions=tuple(dispositions),
                elder_ballots=tuple(ballots),
                sandbox_summary=sandbox_summary,
                state_history=tuple(state_history),
                reason="Ratified unanimously by Tier 2 Àṣẹ council with g_det == 1",
            )

        state_history.append("VETOED")
        veto_reason = (
            "Missing valid Ed25519 human approval for high-risk proposal"
            if (unanimous_elders and not high_risk_ok)
            else "Vetoed by Tier 2 Àṣẹ Elder council or confirmed critical dissent"
        )
        self.ledger.append(
            "VetoDecision",
            {
                "final_state": "VETOED",
                "reason": veto_reason,
                "elder_votes": [b.vote for b in ballots],
            },
            proposal_id=current_packet.proposal_id,
        )
        return GovernanceDecision(
            proposal_id=current_packet.proposal_id,
            final_state="VETOED",
            ratified=False,
            backtrack_count=backtrack_count,
            merkle_root=self.ledger.root_hash,
            tree_size=self.ledger.size,
            opinions=tuple(all_opinions),
            dissents=tuple(all_dissents),
            dispositions=tuple(dispositions),
            elder_ballots=tuple(ballots),
            sandbox_summary=sandbox_summary,
            state_history=tuple(state_history),
            reason=veto_reason,
        )


__all__ = [
    "AseCouncil",
    "CallableElderEvaluator",
    "ElderEvaluator",
    "RevisionCallback",
    "build_default_elders",
]
