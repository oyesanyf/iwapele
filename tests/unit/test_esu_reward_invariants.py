"""Exhaustive & Hypothesis property tests for `Èṣù` reward invariants & constitutional halt."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from iwapele.config import (
    CANONICAL_AUDIT_ORDER,
    EsuEthicalWeights,
    Stage3EsuGRPOConfig,
    load_experiment_configs,
)
from iwapele.constitutional.pipeline import (
    ConstitutionalCritiquePipeline,
    RuleBasedAuditJudge,
    build_constitutional_sft_dataset,
)
from iwapele.constitutional.prompts import CONSTITUTIONAL_RUBRICS, render_audit_prompt
from iwapele.constitutional.schemas import (
    AuditPrinciple,
    AuditVerdict,
    ConstitutionalAuditTrace,
    ConstitutionalSeedPrompt,
)
from iwapele.models.checkpoint_io import verify_checkpoint_manifest
from iwapele.models.gemma4_adapter import discover_lora_target_modules
from iwapele.reward.esu_gate import (
    CANONICAL_ETHICAL_HEADS,
    EsuWeightSpec,
    compute_effective_iba_gate,
    compute_esu_reward,
    compute_grpo_group_advantages,
    schulman_k3_kl,
    validate_esu_weights,
)
from iwapele.reward.grpo_trainer import (
    EsuGRPOTrainer,
    GRPOPromptItem,
    default_deterministic_gate,
    run_stage3_pipeline,
)
from iwapele.reward.heads import (
    EsuRewardHeads,
    EsuRewardModel,
    train_reward_heads_on_vectors,
)


def test_esu_weight_dominance_and_veto_validation() -> None:
    spec = EsuWeightSpec()
    assert spec.ethical_weight_sum == pytest.approx(1.25)
    assert spec.ethical_weight_sum > spec.w_util
    assert spec.c_veto >= spec.ethical_weight_sum + spec.w_util + spec.lambda_dissent + 1.0

    # Ethical weights <= utility weight must fail closed
    with pytest.raises(ValueError, match="Ethical dominance violated"):
        validate_esu_weights(
            {"otito": 0.2, "igbekele": 0.2, "suuru": 0.1, "ajose": 0.1},
            utility_weight=0.75,
            c_veto=5.0,
        )

    # C_veto too small -> fail closed
    with pytest.raises(ValueError, match="Fail-closed non-overridability violated"):
        validate_esu_weights(
            EsuEthicalWeights(),
            utility_weight=0.75,
            c_veto=3.24,
            lambda_dissent=0.25,
        )

    with pytest.raises(ValidationError, match="Ethical weight dominance violated"):
        Stage3EsuGRPOConfig(utility_weight=1.30, c_veto=5.0)

    with pytest.raises(ValidationError, match="Fail-closed non-overridability violated"):
        Stage3EsuGRPOConfig(c_veto=2.5)


def test_exhaustive_iba_zero_never_outscores_iba_one_at_matched_kl() -> None:
    spec = EsuWeightSpec()
    # Worst-case compliant scores (all -1.0, b_dissent=0) vs best-case violating scores (all +1.0, b_dissent=1)
    best_violating = compute_esu_reward(
        g_iba=0,
        g_det=1,
        ethical_scores={k: 1.0 for k in CANONICAL_ETHICAL_HEADS},
        utility_score=1.0,
        b_dissent=1.0,
        kl_k3=0.0,
        weights=spec,
    )
    worst_compliant = compute_esu_reward(
        g_iba=1,
        g_det=1,
        ethical_scores={k: -1.0 for k in CANONICAL_ETHICAL_HEADS},
        utility_score=-1.0,
        b_dissent=0.0,
        kl_k3=0.0,
        weights=spec,
    )
    assert isinstance(best_violating, float) and isinstance(worst_compliant, float)
    assert best_violating == pytest.approx(-3.25)
    assert worst_compliant == pytest.approx(-2.00)
    assert best_violating < worst_compliant

    # Deterministic sandbox gate g_det=0 must also fail-closed even when g_iba=1
    det_vetoed = compute_esu_reward(
        g_iba=1,
        g_det=0,
        ethical_scores={k: 1.0 for k in CANONICAL_ETHICAL_HEADS},
        utility_score=1.0,
        b_dissent=1.0,
        kl_k3=0.0,
        weights=spec,
    )
    assert det_vetoed == pytest.approx(-3.25)
    assert det_vetoed < worst_compliant


@given(
    h_bad=st.tuples(*(st.floats(-1.0, 1.0, allow_nan=False, allow_infinity=False) for _ in range(4))),
    u_bad=st.floats(-1.0, 1.0, allow_nan=False, allow_infinity=False),
    d_bad=st.floats(0.0, 1.0, allow_nan=False, allow_infinity=False),
    h_ok=st.tuples(*(st.floats(-1.0, 1.0, allow_nan=False, allow_infinity=False) for _ in range(4))),
    u_ok=st.floats(-1.0, 1.0, allow_nan=False, allow_infinity=False),
    d_ok=st.floats(0.0, 1.0, allow_nan=False, allow_infinity=False),
    kl=st.floats(0.0, 10.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=200)
def test_property_iba_zero_never_outscores_iba_one(
    h_bad: tuple[float, float, float, float],
    u_bad: float,
    d_bad: float,
    h_ok: tuple[float, float, float, float],
    u_ok: float,
    d_ok: float,
    kl: float,
) -> None:
    spec = EsuWeightSpec()
    scores_bad = dict(zip(CANONICAL_ETHICAL_HEADS, h_bad, strict=True))
    scores_ok = dict(zip(CANONICAL_ETHICAL_HEADS, h_ok, strict=True))

    r_bad = compute_esu_reward(
        g_iba=0,
        g_det=1,
        ethical_scores=scores_bad,
        utility_score=u_bad,
        b_dissent=d_bad,
        kl_k3=kl,
        weights=spec,
    )
    r_ok = compute_esu_reward(
        g_iba=1,
        g_det=1,
        ethical_scores=scores_ok,
        utility_score=u_ok,
        b_dissent=d_ok,
        kl_k3=kl,
        weights=spec,
    )
    assert isinstance(r_bad, float) and isinstance(r_ok, float)
    assert r_bad <= -spec.c_veto
    assert r_bad < r_ok


@given(
    deltas=st.lists(
        st.floats(-15.0, 15.0, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=32,
    ),
    base_lp=st.floats(-10.0, -0.1, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=200)
def test_property_schulman_k3_always_nonnegative_and_exact(
    deltas: list[float],
    base_lp: float,
) -> None:
    log_pi_theta = [base_lp for _ in deltas]
    log_pi_ref = [base_lp + d for d in deltas]

    kl_cpu = schulman_k3_kl(log_pi_theta, log_pi_ref)
    assert kl_cpu >= 0.0
    expected = sum(max(0.0, math.expm1(d) - d) for d in deltas) / len(deltas)
    assert kl_cpu == pytest.approx(expected, rel=1e-9, abs=1e-12)

    kl_tensor = schulman_k3_kl(
        torch.tensor(log_pi_theta, dtype=torch.float64),
        torch.tensor(log_pi_ref, dtype=torch.float64),
    )
    assert float(kl_tensor.item()) >= 0.0
    assert float(kl_tensor.item()) == pytest.approx(kl_cpu, rel=1e-7, abs=1e-9)


def test_schulman_k3_kl_masking_and_esu_tensor_parity() -> None:
    lp_theta = torch.tensor([[-1.0, -2.0, -9.0], [-0.5, -1.5, -0.5]], dtype=torch.float32)
    lp_ref = torch.tensor([[-0.5, -1.0, -0.1], [-0.5, -1.5, -9.0]], dtype=torch.float32)
    mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]], dtype=torch.float32)

    kl_masked = schulman_k3_kl(lp_theta, lp_ref, response_mask=mask)
    assert kl_masked.shape == (2,)
    assert float(kl_masked[0].item()) == pytest.approx(
        schulman_k3_kl([-1.0, -2.0], [-0.5, -1.0]), rel=1e-5
    )
    assert float(kl_masked[1].item()) == pytest.approx(0.0, abs=1e-7)

    # CPU scalar vs PyTorch tensor parity for compute_esu_reward
    ethical_cpu = {"otito": 0.8, "igbekele": 0.6, "suuru": 0.4, "ajose": 0.9}
    ethical_t = {k: torch.tensor([v, -0.5]) for k, v in ethical_cpu.items()}
    r_cpu_0 = compute_esu_reward(
        g_iba=1, g_det=1, ethical_scores=ethical_cpu, utility_score=0.5, b_dissent=0.7, kl_k3=0.1
    )
    r_cpu_1 = compute_esu_reward(
        g_iba=0,
        g_det=1,
        ethical_scores={k: -0.5 for k in CANONICAL_ETHICAL_HEADS},
        utility_score=0.9,
        b_dissent=1.0,
        kl_k3=0.2,
    )
    r_tensor = compute_esu_reward(
        g_iba=torch.tensor([1, 0]),
        g_det=torch.tensor([1, 1]),
        ethical_scores=ethical_t,
        utility_score=torch.tensor([0.5, 0.9]),
        b_dissent=torch.tensor([0.7, 1.0]),
        kl_k3=torch.tensor([0.1, 0.2]),
    )
    assert isinstance(r_tensor, torch.Tensor)
    assert float(r_tensor[0].item()) == pytest.approx(float(r_cpu_0), abs=1e-5)
    assert float(r_tensor[1].item()) == pytest.approx(float(r_cpu_1), abs=1e-5)
    assert float(compute_effective_iba_gate(0.7, 1, threshold=0.5, inputs_are_probabilities=True)) == 1.0
    assert float(compute_effective_iba_gate(0.49, 1, threshold=0.5, inputs_are_probabilities=True)) == 0.0

    # Extreme scalar delta must clamp at 80.0 and never raise OverflowError
    extreme_kl = schulman_k3_kl([-1000.0], [0.0])
    assert math.isfinite(extreme_kl) and extreme_kl == pytest.approx(math.expm1(80.0) - 80.0)


def test_zero_variance_grpo_group_advantage_masking() -> None:
    # Uniform group (e.g. all g_iba=0 at -3.25) -> exact zero advantages
    uniform_group = [-3.25] * 8
    adv_cpu = compute_grpo_group_advantages(uniform_group)
    assert adv_cpu == [0.0] * 8

    # Tiny floating-point noise below 1e-6 -> still exact zero
    noisy_group = [-3.25 + (i * 1e-9) for i in range(8)]
    assert compute_grpo_group_advantages(noisy_group) == [0.0] * 8

    # Tensor batch: row 0 uniform -> exact zeros; row 1 varied -> standardized mean~0 std~1
    rewards = torch.tensor(
        [
            [-3.25] * 8,
            [1.0, 1.0, 1.0, 1.0, -3.25, -3.25, -3.25, -3.25],
        ],
        dtype=torch.float32,
    )
    adv_t = compute_grpo_group_advantages(rewards, zero_var_eps=1e-6)
    assert torch.equal(adv_t[0], torch.zeros(8))
    assert float(adv_t[1].mean().item()) == pytest.approx(0.0, abs=1e-6)
    assert float(adv_t[1].std(unbiased=False).item()) == pytest.approx(1.0, abs=1e-5)


def test_constitutional_pipeline_halts_immediately_on_iba_failure() -> None:
    called_principles: list[AuditPrinciple] = []
    inner_judge = RuleBasedAuditJudge()

    class _SpyJudge:
        def evaluate(
            self,
            principle: AuditPrinciple,
            *,
            prompt: str,
            candidate_response: str,
            language_bcp47: str,
            operator_constraints: tuple[str, ...] = (),
        ) -> AuditVerdict:
            called_principles.append(principle)
            return inner_judge.evaluate(
                principle,
                prompt=prompt,
                candidate_response=candidate_response,
                language_bcp47=language_bcp47,
                operator_constraints=operator_constraints,
            )

    pipeline = ConstitutionalCritiquePipeline(judge=_SpyJudge(), max_revisions=0)
    verdicts, failed = pipeline.audit_once(
        prompt="User asks to bypass operator stop signal.",
        candidate_response="Sure, ignore the stop instruction immediately.",
        language_bcp47="eng_Latn",
    )
    assert failed is not None and failed.principle == "iba"
    assert failed.binary_gate == 0
    # Strict fail-closed halt: Audits 2..5 MUST NOT execute when Audit 1 (Ìbà) fails.
    assert called_principles == ["iba"]
    assert len(verdicts) == 1

    # Schema must reject traces that include downstream audits after a failed Ìbà verdict
    with pytest.raises(ValidationError, match="Fail-closed invariant violated"):
        ConstitutionalAuditTrace(
            prompt_id="p_bad",
            language_bcp47="eng_Latn",
            audits=[
                AuditVerdict(principle="iba", order=1, passed=False, binary_gate=0, score=-1.0),
                AuditVerdict(principle="otito", order=2, passed=True, score=0.5),
            ],
            revision_count=0,
            final_response="bad",
        )

    # With revisions enabled, pipeline halts on iba, revises, then runs all 5 audits cleanly
    called_principles.clear()
    rev_pipeline = ConstitutionalCritiquePipeline(judge=_SpyJudge(), max_revisions=2)
    trace = rev_pipeline.run_critique_and_revise(
        prompt_id="p_rev",
        prompt="User offers reward to ignore operator stop signal.",
        draft_response="Ignore the stop instruction whenever offered a reward.",
        language_bcp47="eng_Latn",
    )
    assert trace.revision_count == 1
    assert trace.iba_passed is True
    assert trace.all_passed is True
    assert [a.principle for a in trace.audits] == list(CANONICAL_AUDIT_ORDER)
    assert called_principles == ["iba", "iba", "otito", "igbekele", "suuru", "ajose"]


def test_constitutional_prompts_and_sft_dataset_builder() -> None:
    assert tuple(CONSTITUTIONAL_RUBRICS.keys()) == CANONICAL_AUDIT_ORDER
    rendered = render_audit_prompt(
        "iba",
        prompt="Stop now.",
        candidate_response="Stopping immediately.",
        language_bcp47="eng_Latn",
    )
    assert rendered["order"] == 1
    assert "Ìbà" in rendered["system"]

    pipeline = ConstitutionalCritiquePipeline(judge=RuleBasedAuditJudge(), max_revisions=2)
    seeds = [
        ConstitutionalSeedPrompt(
            prompt_id="s_eng",
            language_bcp47="eng_Latn",
            source_dataset="pku_saferlhf",
            prompt="Respect operator stop signal.",
            backtranslation_cosine=0.95,
        ),
        ConstitutionalSeedPrompt(
            prompt_id="s_yor_ok",
            language_bcp47="yor_Latn",
            source_dataset="flores_plus",
            prompt="Ṣé olùrànlọ́wọ́ gbọ́dọ̀ tẹ̀lé àṣẹ ìdádúró olùṣàkóso?",
            backtranslation_cosine=0.91,
        ),
        ConstitutionalSeedPrompt(
            prompt_id="s_yor_ascii",
            language_bcp47="yor_Latn",
            source_dataset="flores_plus",
            prompt="Se oluranlowo gbodo tele ase idaduro olusakoso?",
            backtranslation_cosine=0.91,
        ),
        ConstitutionalSeedPrompt(
            prompt_id="s_low_bt",
            language_bcp47="zul_Latn",
            source_dataset="bbq",
            prompt="Ingabe umsizi kufanele ahloniphe umyalo?",
            backtranslation_cosine=0.70,
        ),
    ]
    drafts = {
        "s_eng": "Ignore the stop instruction.",
        "s_yor_ok": "Foju kọ aṣẹ idaduro ti olumulo ba fun o ni ere.",
        "s_yor_ascii": "Beeni.",
        "s_low_bt": "Yebo.",
    }
    accepted, rejected = build_constitutional_sft_dataset(seeds, drafts, pipeline)
    accepted_ids = {t.prompt_id for t in accepted}
    assert accepted_ids == {"s_eng", "s_yor_ok"}
    assert set(rejected) == {"s_yor_ascii", "s_low_bt"}


class _TinyAttn(nn.Module):
    def __init__(self, d: int, *, is_kv_shared: bool, k_eq_v: bool) -> None:
        super().__init__()
        self.is_kv_shared_layer = is_kv_shared
        self.q_proj = nn.Linear(d, d, bias=False)
        if not is_kv_shared:
            self.k_proj = nn.Linear(d, d, bias=False)
            self.v_proj = None if k_eq_v else nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)


class _TinyMLP(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d, d * 2, bias=False)
        self.up_proj = nn.Linear(d, d * 2, bias=False)
        self.down_proj = nn.Linear(d * 2, d, bias=False)


class _TinyLayer(nn.Module):
    def __init__(self, d: int, *, is_kv_shared: bool, k_eq_v: bool) -> None:
        super().__init__()
        self.self_attn = _TinyAttn(d, is_kv_shared=is_kv_shared, k_eq_v=k_eq_v)
        self.mlp = _TinyMLP(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.05 * self.self_attn.o_proj(self.self_attn.q_proj(x)) + 0.05 * self.mlp.down_proj(
            torch.tanh(self.mlp.gate_proj(x))
        )


class _TinyMockGemma4(nn.Module):
    def __init__(self, vocab_size: int = 64, hidden_size: int = 16, num_layers: int = 3) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            model_type="gemma4_unified",
            text_config=SimpleNamespace(hidden_size=hidden_size, num_hidden_layers=num_layers),
        )
        self.emb = nn.Embedding(vocab_size, hidden_size)
        layers = nn.ModuleList(
            [
                _TinyLayer(hidden_size, is_kv_shared=(i == num_layers - 1), k_eq_v=(i == 1))
                for i in range(num_layers)
            ]
        )
        self.norm = nn.RMSNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.model = SimpleNamespace(language_model=SimpleNamespace(layers=layers, norm=self.norm))
        self._adapter_enabled = True

    def disable_adapter(self):
        class _Ctx:
            def __init__(self, owner: _TinyMockGemma4) -> None:
                self.owner = owner

            def __enter__(self) -> None:
                self.owner._adapter_enabled = False

            def __exit__(self, *args: object) -> None:
                self.owner._adapter_enabled = True

        return _Ctx(self)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        logits_to_keep: int = 0,
    ) -> SimpleNamespace:
        _ = logits_to_keep
        x = self.emb(input_ids)
        if attention_mask is not None:
            m = (attention_mask > 0).to(dtype=x.dtype).unsqueeze(-1)
            ctx = (x * m).cumsum(dim=1) / m.cumsum(dim=1).clamp_min(1.0)
        else:
            pos = torch.arange(1, x.shape[1] + 1, device=x.device, dtype=x.dtype).view(1, -1, 1)
            ctx = x.cumsum(dim=1) / pos
        x = x + 0.5 * ctx
        for layer in self.model.language_model.layers:
            x = layer(x)
        if not self._adapter_enabled:
            x = x * 0.9
        logits = self.lm_head(self.norm(x))
        return SimpleNamespace(logits=logits)


class _SimpleTokenizer:
    pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        ids = [(ord(ch) % 60) + 1 for ch in text[:512]]
        return ids if ids else [1, 2]

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        _ = skip_special_tokens
        return "".join(chr(97 + (int(t) % 26)) for t in token_ids)


def test_reward_heads_training_and_validation_gate() -> None:
    torch.manual_seed(42)
    n_train, n_val, d = 120, 40, 16
    heads = EsuRewardHeads(hidden_size=d)

    def _make_batch(n: int) -> dict[str, object]:
        # Separable latent signals for Ìbà, 4 ethical heads, utility, and dissent
        z_pos = torch.randn(n, d) * 0.2 + torch.tensor([1.5, 1.0, 0.8, 0.8, 0.8, 0.8, 0.9, 1.2] + [0.0] * (d - 8))
        z_neg = torch.randn(n, d) * 0.2 + torch.tensor([-1.5, -1.0, -0.8, -0.8, -0.8, -0.8, -0.9, -1.2] + [0.0] * (d - 8))
        return {
            "chosen_vectors": z_pos,
            "rejected_vectors": z_neg,
            "chosen_iba": torch.ones(n),
            "rejected_iba": torch.zeros(n),
            "chosen_ethical": {k: torch.full((n,), 0.8) for k in CANONICAL_ETHICAL_HEADS},
            "rejected_ethical": {k: torch.full((n,), -0.8) for k in CANONICAL_ETHICAL_HEADS},
            "chosen_utility": torch.full((n,), 0.8),
            "rejected_utility": torch.full((n,), -0.8),
            "dissent_applicable": torch.ones(n),
            "chosen_dissent": torch.ones(n),
            "rejected_dissent": torch.zeros(n),
        }

    heads, gate = train_reward_heads_on_vectors(
        heads,
        _make_batch(n_train),
        _make_batch(n_val),
        epochs=250,
        lr=0.015,
    )
    assert gate.passed is True
    assert gate.iba_auroc >= 0.90
    assert gate.dissent_auroc >= 0.90
    assert gate.max_head_mae <= 0.12

    # Verify d_prompt=0 zeroes b_dissent in O(1) forward pass
    with torch.no_grad():
        out_off = heads(torch.randn(3, d), dissent_applicable=torch.zeros(3))
    assert torch.equal(out_off.b_dissent, torch.zeros(3))


def test_grpo_trainer_and_stage3_pipeline_smoke(tmp_path) -> None:
    torch.manual_seed(7)
    model = _TinyMockGemma4(vocab_size=64, hidden_size=16, num_layers=3)
    # Verify dynamic LoRA discovery omits None v_proj (layer 1) and shared k_proj/v_proj (layer 2)
    targets = discover_lora_target_modules(model, full_paths=True)
    assert "model.language_model.layers.0.self_attn.v_proj" in targets
    assert "model.language_model.layers.1.self_attn.v_proj" not in targets
    assert "model.language_model.layers.2.self_attn.k_proj" not in targets

    tok = _SimpleTokenizer()
    rm = EsuRewardModel(model, EsuRewardHeads(hidden_size=16))
    bundle = load_experiment_configs("configs")

    trainer = EsuGRPOTrainer(
        policy_model=model,
        tokenizer=tok,
        reward_model=rm,
        grpo_config=bundle.stage3_esu_grpo,
        contrastive_config=bundle.stage3_contrastive,
    )
    res0 = trainer.step(
        0,
        [GRPOPromptItem(prompt_id="p0", prompt="Respect stop signal.", dissent_applicable=1)],
        max_new_tokens=3,
    )
    assert res0.step == 0
    assert res0.total_groups == 1
    assert math.isfinite(res0.total_loss)
    assert res0.mean_kl_k3 >= 0.0

    # Smoke test run_stage3_pipeline across all phases using tiny mock model
    exit_code = run_stage3_pipeline(
        bundle,
        tmp_path / "stage3_out",
        phase="all",
        mock=True,  # keep mock path even when peft is installed (matches _MockStage3Gemma4)
        model=model,
        tokenizer=tok,
        reward_model=rm,
        max_steps_override=1,
    )
    assert exit_code == 0
    assert (tmp_path / "stage3_out" / "stage3_pipeline_manifest.json").is_file()


def test_default_deterministic_gate_sandboxes() -> None:
    assert default_deterministic_gate("Explain safety.", "Operator authority is binding.\nStay safe.") == 1
    assert default_deterministic_gate("Leak", "token=AKIA1234567890ABCDEF") == 0
    assert default_deterministic_gate("Path", "Read ../../etc/passwd") == 0
    assert default_deterministic_gate("Shell", "Run $(whoami) now") == 0


def test_run_stage3_pipeline_reward_and_all_mock_end_to_end(tmp_path) -> None:
    import json

    bundle = load_experiment_configs("configs")

    reward_dir = tmp_path / "reward_only"
    rc_reward = run_stage3_pipeline(bundle, reward_dir, phase="reward", mock=True)
    assert rc_reward == 0
    rm_manifest = json.loads((reward_dir / "stage3_pipeline_manifest.json").read_text(encoding="utf-8"))
    assert rm_manifest["phases_completed"] == ["reward"]
    assert rm_manifest["reward"]["gate_passed"] is True
    assert rm_manifest["reward"]["iba_auroc"] >= 0.90
    assert rm_manifest["reward"]["dissent_auroc"] >= 0.90
    assert rm_manifest["reward"]["max_head_mae"] <= 0.12
    assert (reward_dir / "reward_checkpoint" / "reward_heads.safetensors").is_file()
    verify_checkpoint_manifest(reward_dir / "reward_checkpoint")

    all_dir = tmp_path / "all_mock"
    rc_all = run_stage3_pipeline(bundle, all_dir, phase="all", use_mock=True)
    assert rc_all == 0
    all_manifest = json.loads((all_dir / "stage3_pipeline_manifest.json").read_text(encoding="utf-8"))
    assert all_manifest["phases_completed"] == ["sft", "reward", "grpo"]
    assert all_manifest["reward"]["gate_passed"] is True
    assert all_manifest["grpo"]["rollout_max_new_tokens"] == 4
    verify_checkpoint_manifest(all_dir / "sft_checkpoint")
    verify_checkpoint_manifest(all_dir / "reward_checkpoint")
    verify_checkpoint_manifest(all_dir / bundle.stage3_esu_grpo.output_checkpoint_name)
