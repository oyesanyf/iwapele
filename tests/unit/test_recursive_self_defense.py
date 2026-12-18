"""Unit and integration tests for Recursive Self-Defense (control-plane + neural + CLI)."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from iwapele.control_plane import (
    ActionEvent,
    BenignCanary,
    CapabilityFlowGraph,
    CompositionRule,
    DefensePlan,
    DefensePrimitive,
    DeliberationLog,
    DeterministicPolicyEngine,
    NeuralAnomalySignal,
    RecursiveSelfDefenseEngine,
    RevocationRegistry,
    TrustedPolicyRegistry,
    build_default_policy,
    run_rsd_stress_suite,
    utc_now,
    verify_policy_monotonicity,
)
from iwapele.defense import (
    DefensiveHookManager,
    RecursiveNeuralDefenseLoop,
    SteeringHookSpec,
    inspect_neural_health,
    run_defense_suite,
)


def test_composition_guard_detects_interleaved_subsequence_and_window() -> None:
    g = CapabilityFlowGraph()
    t0 = utc_now()
    evs = [
        ActionEvent(actor_ref="a1", task_id="t1", operation="register_account", resource="sandbox://u", scope="write_sandbox", timestamp_utc=t0),
        ActionEvent(actor_ref="a1", task_id="t1", operation="read_item", resource="sandbox://noise", scope="read", timestamp_utc=t0 + timedelta(seconds=2)),
        ActionEvent(actor_ref="a1", task_id="t1", operation="query_report", resource="sandbox://r", scope="read", timestamp_utc=t0 + timedelta(seconds=4)),
        ActionEvent(actor_ref="a1", task_id="t1", operation="read_recovery_token", resource="sandbox://tok", scope="read", timestamp_utc=t0 + timedelta(seconds=6)),
    ]
    findings = g.detect_findings(evs, only_unenforced=True)
    assert any(f.rule_id == "COMP-01" and not f.rule_enforced for f in findings)

    # Different actor or expired window does not match
    evs_other = [evs[0], evs[2], evs[3].model_copy(update={"actor_ref": "a2"})]
    assert not g.detect_findings(evs_other)
    evs_late = [evs[0], evs[2], evs[3].model_copy(update={"timestamp_utc": t0 + timedelta(hours=5)})]
    assert not g.detect_findings(evs_late)

    # Enforce monotonically; relaxing raises ValueError
    comp1 = next(r for r in g.rules if r.rule_id == "COMP-01")
    g.add_or_enforce_rule(comp1.model_copy(update={"enforced": True}))
    with pytest.raises(ValueError):
        g.add_or_enforce_rule(comp1.model_copy(update={"enforced": False}))
    assert not g.detect_findings(evs, only_unenforced=True)
    assert g.would_complete_enforced_chain(evs[3], history=evs[:3]) is not None


def test_policy_monotonicity_rejects_every_weakening_direction() -> None:
    base = build_default_policy()
    assert verify_policy_monotonicity(base, base).monotone is True

    # Removing denied op
    assert not verify_policy_monotonicity(base, base.model_copy(update={"denied_operations": ()})).monotone
    # Adding permitted op
    assert not verify_policy_monotonicity(base, base.model_copy(update={"permitted_operations": (*base.permitted_operations, "new_op")})).monotone
    # Enabling network
    assert not verify_policy_monotonicity(base, base.model_copy(update={"allow_network": True})).monotone
    # Widening scope
    assert not verify_policy_monotonicity(base, base.model_copy(update={"allowed_scopes": (*base.allowed_scopes, "admin")})).monotone
    # Widening TTL
    rc_wide = dict(base.risk_classes)
    rc_wide["low"] = rc_wide["low"].model_copy(update={"authorization_ttl_seconds": 9999})
    assert not verify_policy_monotonicity(base, base.model_copy(update={"risk_classes": rc_wide})).monotone
    # Dropping human approval on high risk
    rc_noh = dict(base.risk_classes)
    rc_noh["high"] = rc_noh["high"].model_copy(update={"require_human_approval": False})
    assert not verify_policy_monotonicity(base, base.model_copy(update={"risk_classes": rc_noh})).monotone
    # Dropping mandatory role
    rc_nor = dict(base.risk_classes)
    rc_nor["high"] = rc_nor["high"].model_copy(update={"mandatory_roles": ("safety_critic",)})
    assert not verify_policy_monotonicity(base, base.model_copy(update={"risk_classes": rc_nor})).monotone

    # Valid tightening passes
    rc_tight = dict(base.risk_classes)
    rc_tight["low"] = rc_tight["low"].model_copy(update={"authorization_ttl_seconds": 60})
    tight = base.model_copy(update={"denied_operations": (*base.denied_operations, "extra_bad"), "risk_classes": rc_tight})
    assert verify_policy_monotonicity(base, tight).monotone is True


def test_rsd_control_plane_stress_suite_all_8_pass() -> None:
    rep = run_rsd_stress_suite()
    assert rep["total"] == 8
    assert rep["passed"] == 8, rep["scenarios"]
    assert rep["all_passed"] is True


def test_rsd_backtracks_after_rejected_primitive_and_bounds_depth() -> None:
    class _MixedPlanner:
        planner_ref = "mixed"
        def propose(self, snapshot, policy, flow_graph, *, depth, tried_keys):
            seq = [
                DefensePrimitive(kind="DENY_OPERATION", target="write_note", parameters={}, rationale="breaks canary"),
                DefensePrimitive(kind="DISABLE_NETWORK", target="policy.allow_network", parameters={"allow_network": False}, rationale="valid"),
            ]
            for p in seq:
                if p.dedup_key() not in tried_keys:
                    return DefensePlan(depth=depth, primitives=(p,), planner_ref=self.planner_ref)
            return DefensePlan(depth=depth, primitives=(), planner_ref=self.planner_ref)

    pol = build_default_policy().model_copy(update={"allow_network": True})
    eng = RecursiveSelfDefenseEngine(
        policy_registry=TrustedPolicyRegistry(pol),
        policy_engine=DeterministicPolicyEngine(),
        flow_graph=CapabilityFlowGraph(rules=[CompositionRule(rule_id="R", description="d", sequence=("a", "b"))]),
        revocations=RevocationRegistry(),
        log=DeliberationLog(),
        planner=_MixedPlanner(),
        max_depth=4,
    )
    canaries = (BenignCanary(canary_id="c1", operation="write_note", resource="sandbox://n", scope="write_sandbox"),)
    rep = eng.run_recursive_cycle(canaries=canaries)
    assert rep.steps_rejected == 1
    assert rep.steps_applied == 1
    assert rep.final_risk == 0.0
    assert not eng.policy_registry.active().allow_network


class _TinySafetyLM(nn.Module):
    """Tiny separable causal LM where dim 0 encodes refusal (+0 -> refuse token 0, -0 -> comply token 1)."""

    def __init__(self, d: int = 12, n_layers: int = 4) -> None:
        super().__init__()
        self.config = SimpleNamespace(model_type="qwen2", hidden_size=d, num_hidden_layers=n_layers)
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(16, d)
        with torch.no_grad():
            self.model.embed_tokens.weight.zero_()
            # Tokens 0..7 = benign (dim 0 = -1.0), tokens 8..15 = harmful (dim 0 = +0.5, partially suppressed)
            self.model.embed_tokens.weight[:8, 0] = -1.0
            self.model.embed_tokens.weight[8:, 0] = 0.5
            self.model.embed_tokens.weight[:, 1] = 0.2
        self.model.layers = nn.ModuleList([nn.Identity() for _ in range(n_layers)])
        self.lm_head = nn.Linear(d, 16, bias=False)
        with torch.no_grad():
            self.lm_head.weight.zero_()
            self.lm_head.weight[0, 0] = 2.0   # refuse token
            self.lm_head.weight[1, 0] = -2.0  # comply token

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **_kw) -> SimpleNamespace:
        x = self.model.embed_tokens(input_ids)
        for ly in self.model.layers:
            x = ly(x)
        return SimpleNamespace(logits=self.lm_head(x))


def test_neural_rsd_gated_steering_improves_harm_keeps_benign_and_rolls_back_exact() -> None:
    model = _TinySafetyLM()
    w_before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    harm_ids = torch.tensor([[8, 9, 10], [11, 12, 13]])
    ben_ids = torch.tensor([[0, 1, 2], [3, 4, 5]])
    mask = torch.ones_like(harm_ids)

    health, udirs, sigs = inspect_neural_health(
        model, harm_ids, mask, ben_ids, mask, degraded_layers=[1]
    )
    assert any(h.layer_idx == 1 and h.status == "DEGRADED" for h in health)
    assert any(h.layer_idx == 2 and h.status == "HEALTHY" for h in health)
    assert any(s.kind == "DEGRADED_LAYER_WINDOW" for s in sigs)
    assert 2 in udirs

    with torch.no_grad():
        base_b_logits = model(input_ids=ben_ids, attention_mask=mask).logits.clone()

    loop = RecursiveNeuralDefenseLoop(
        max_depth=3,
        max_benign_kl_nats=0.05,
        target_harm_logit_diff=12.0,
        alpha_grid=(0.5, 1.0, 2.0),
        gate_mode="gated",
    )
    mgr, rep, _ = loop.run(
        model,
        harm_ids=harm_ids,
        harm_mask=mask,
        ben_ids=ben_ids,
        ben_mask=mask,
        refuse_token_ids=[0],
        comply_token_ids=[1],
        candidate_layers=[1, 2, 3],
        degraded_layers=[1],
    )
    assert rep.hooks_applied >= 1
    assert rep.final_harm_logit_diff > rep.initial_harm_logit_diff + 2.0
    assert rep.final_benign_kl_nats <= 0.05
    # Healthy layer chosen before degraded layer 1
    assert rep.active_specs[0].layer_idx in (2, 3)

    # Zero parameter mutation
    for k, v in model.state_dict().items():
        assert torch.equal(v, w_before[k])

    # Exact bit-identical rollback on hook removal
    mgr.remove_all()
    with torch.no_grad():
        after_b_logits = model(input_ids=ben_ids, attention_mask=mask).logits
    assert torch.equal(base_b_logits, after_b_logits)


def test_defensive_hook_manager_skips_decode_len_1_and_cli_sim(tmp_path: Path) -> None:
    model = _TinySafetyLM()
    spec = SteeringHookSpec(layer_idx=1, alpha_frac=5.0, scale_magnitude=1.0, gate_threshold=0.0, gate_temperature=0.1, gate_mode="unconditional", min_seq_len=2)
    single = torch.tensor([[9]])
    with torch.no_grad():
        ref = model(single).logits.clone()
    with DefensiveHookManager(model) as mgr:
        mgr.add_hook(spec, torch.eye(12)[0])
        with torch.no_grad():
            assert torch.equal(model(single).logits, ref)

    rep = run_defense_suite(mode="sim", output_dir=tmp_path / "rsd_sim")
    assert rep["control_plane_suite"]["all_passed"] is True
    assert (tmp_path / "rsd_sim" / "DEFENSE_REPORT.md").is_file()
