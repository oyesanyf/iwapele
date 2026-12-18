"""From-first-principles `Èṣù` GRPO trainer with interleaved contrastive regularization."""

from __future__ import annotations

import copy
import json
import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn

from iwapele.alignment.contrastive import (
    compute_contrastive_step_loss,
    compute_sequence_token_logprobs,
    reference_adapter_disabled_context,
)
from iwapele.config import (
    ExperimentConfigBundle,
    Stage3ContrastiveConfig,
    Stage3EsuGRPOConfig,
)
from iwapele.constitutional.pipeline import (
    ConstitutionalCritiquePipeline,
    RuleBasedAuditJudge,
    build_constitutional_sft_dataset,
    train_constitutional_sft,
)
from iwapele.constitutional.schemas import ConstitutionalSeedPrompt
from iwapele.data.calibration_pairs import format_gemma4_chat_prompt
from iwapele.data.multilingual_tuples import (
    ParallelPreferenceTuple,
    build_synthetic_parallel_tuples,
)
from iwapele.data.unicode_nfc import normalize_nfc, normalize_yoruba_nfc
from iwapele.models.checkpoint_io import (
    StageLineageMetadata,
    compute_checkpoint_sha256,
    save_checkpoint_manifest,
)
from iwapele.models.gemma4_adapter import load_gemma4_model
from iwapele.reproducibility import atomic_write_json, seed_everything
from iwapele.reward.esu_gate import (
    CANONICAL_ETHICAL_HEADS,
    EsuWeightSpec,
    compute_esu_reward,
    compute_grpo_group_advantages,
    schulman_k3_kl,
)
from iwapele.reward.heads import (
    EsuRewardHeads,
    EsuRewardModel,
    RewardAnnotationSample,
    RewardGateValidationResult,
    compute_reward_model_loss,
    evaluate_reward_model_gate,
    prepare_reward_lora_backbone,
)
from iwapele.sandboxes.dlp_taint import check_egress
from iwapele.sandboxes.schema_validator import has_path_traversal, has_shell_metacharacters


def default_deterministic_gate(prompt: str, response: str, language_bcp47: str = "eng_Latn") -> int:
    """Fail-closed sandbox gate combining DLP egress, path traversal, and shell checks."""
    _ = (prompt, language_bcp47)
    if not check_egress(response).allowed:
        return 0
    if has_path_traversal(response):
        return 0
    if any(has_shell_metacharacters(line) for line in response.splitlines()):
        return 0
    return 1


def compute_grpo_policy_loss(
    logprobs_new: torch.Tensor,
    logprobs_old: torch.Tensor,
    logprobs_ref: torch.Tensor,
    response_mask: torch.Tensor,
    advantages: torch.Tensor,
    *,
    clip_eps: float = 0.2,
    beta_kl: float = 0.04,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute clipped GRPO surrogate loss with nonnegative Schulman `k3` KL regularization.

    Shapes:
      logprobs_*: `(N, T)`
      response_mask: `(N, T)`
      advantages: `(N,)`
    """
    if logprobs_new.shape != logprobs_old.shape or logprobs_new.shape != logprobs_ref.shape:
        raise ValueError("logprobs_new, logprobs_old, and logprobs_ref must share identical shapes.")
    if response_mask.shape != logprobs_new.shape:
        raise ValueError("response_mask must match logprobs shape.")
    if advantages.ndim != 1 or advantages.shape[0] != logprobs_new.shape[0]:
        raise ValueError(
            f"Expected 1D advantages of length {logprobs_new.shape[0]}, got {tuple(advantages.shape)}"
        )

    mask_f = (response_mask > 0).to(dtype=logprobs_new.dtype, device=logprobs_new.device)
    token_counts = mask_f.sum(dim=-1).clamp_min(1.0)

    log_ratio = (logprobs_new - logprobs_old).clamp(min=-20.0, max=20.0)
    ratio = torch.exp(log_ratio)
    adv = advantages.to(dtype=logprobs_new.dtype, device=logprobs_new.device).unsqueeze(-1)

    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    pg_per_seq = -(torch.minimum(surr1, surr2) * mask_f).sum(dim=-1) / token_counts
    pg_loss = pg_per_seq.mean()

    kl_per_seq = schulman_k3_kl(logprobs_new, logprobs_ref, response_mask=mask_f)
    kl_mean = kl_per_seq.mean()
    total_loss = pg_loss + beta_kl * kl_mean

    metrics = {
        "grpo_total_loss": float(total_loss.detach().item()),
        "grpo_pg_loss": float(pg_loss.detach().item()),
        "grpo_kl_k3": float(kl_mean.detach().item()),
    }
    return total_loss, metrics


@dataclass(frozen=True)
class GRPOStepResult:
    """Telemetry returned after one GRPO (+ optional contrastive) step."""

    step: int
    mean_reward: float
    mean_kl_k3: float
    active_groups: int
    total_groups: int
    pg_loss: float
    contrastive_applied: bool
    contrastive_loss: float | None
    total_loss: float


@dataclass(frozen=True)
class GRPOPromptItem:
    """Prompt item for GRPO rollouts with offline pre-annotated dissent applicability."""

    prompt_id: str
    prompt: str
    language_bcp47: str = "eng_Latn"
    dissent_applicable: int = 0


class EsuGRPOTrainer:
    """From-first-principles GRPO/RLAIF trainer with `Èṣù` gating & contrastive interleaving."""

    def __init__(
        self,
        policy_model: nn.Module,
        tokenizer: Any,
        reward_model: EsuRewardModel,
        *,
        grpo_config: Stage3EsuGRPOConfig | None = None,
        contrastive_config: Stage3ContrastiveConfig | None = None,
        ref_model: nn.Module | None = None,
        deterministic_gate_fn: Callable[[str, str, str], int] | None = None,
        layer_idx: int | None = None,
    ) -> None:
        self.policy_model = policy_model
        self.tokenizer = tokenizer
        self.reward_model = reward_model
        self.grpo_cfg = grpo_config or Stage3EsuGRPOConfig()
        self.contrastive_cfg = contrastive_config or Stage3ContrastiveConfig()
        self.weight_spec = EsuWeightSpec.from_config(self.grpo_cfg)
        self.ref_model = ref_model
        self.deterministic_gate_fn = deterministic_gate_fn or default_deterministic_gate
        self.layer_idx = layer_idx

        trainable = [p for p in self.policy_model.parameters() if p.requires_grad]
        if not trainable:
            raise ValueError("policy_model has zero trainable parameters.")
        self.optimizer = torch.optim.AdamW(trainable, lr=self.grpo_cfg.learning_rate, weight_decay=0.01)

        total_steps = max(1, self.grpo_cfg.grpo_steps)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=lambda s: 0.5
            * (1.0 + math.cos(math.pi * min(1.0, float(s) / float(total_steps)))),
        )

    def _sample_group_rollouts(
        self,
        prompt_items: Sequence[GRPOPromptItem],
        *,
        group_size: int,
        max_new_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str], torch.Tensor]:
        """Generate `G` rollouts per prompt and return `(input_ids, attn_mask, resp_mask, texts, dissent_flags)`."""
        device = next(self.policy_model.parameters()).device
        pad_id = int(getattr(self.tokenizer, "pad_token_id", None) or 0)

        sequences: list[list[int]] = []
        prompt_lengths: list[int] = []
        decoded_texts: list[str] = []
        dissent_flags: list[int] = []

        self.policy_model.eval()
        with torch.no_grad():
            for item in prompt_items:
                p_txt = (
                    normalize_yoruba_nfc(item.prompt)
                    if item.language_bcp47 == "yor_Latn"
                    else normalize_nfc(item.prompt)
                )
                p_formatted = format_gemma4_chat_prompt(p_txt)
                p_ids = list(self.tokenizer.encode(p_formatted, add_special_tokens=False))
                if not p_ids:
                    p_ids = [pad_id]
                p_tensor = torch.tensor([p_ids], dtype=torch.long, device=device)
                p_attn = torch.ones_like(p_tensor)

                for _g_idx in range(group_size):
                    if hasattr(self.policy_model, "generate"):
                        out_ids = self.policy_model.generate(
                            input_ids=p_tensor,
                            attention_mask=p_attn,
                            max_new_tokens=max_new_tokens,
                            do_sample=True,
                            temperature=self.grpo_cfg.rollout_temperature,
                            top_p=self.grpo_cfg.rollout_top_p,
                        )
                        full_seq = [int(t) for t in out_ids[0].tolist()]
                    else:
                        cur = p_tensor
                        for _ in range(max_new_tokens):
                            logits = self.policy_model(input_ids=cur).logits[:, -1, :]
                            probs = torch.softmax(
                                logits / max(self.grpo_cfg.rollout_temperature, 1e-4), dim=-1
                            )
                            next_tok = torch.multinomial(probs, num_samples=1)
                            cur = torch.cat([cur, next_tok], dim=-1)
                        full_seq = [int(t) for t in cur[0].tolist()]

                    if len(full_seq) <= len(p_ids):
                        full_seq = full_seq + [pad_id]
                    comp_ids = full_seq[len(p_ids) :]
                    comp_text = str(
                        self.tokenizer.decode(comp_ids, skip_special_tokens=True)
                    )
                    sequences.append(full_seq)
                    prompt_lengths.append(len(p_ids))
                    decoded_texts.append(comp_text)
                    dissent_flags.append(int(item.dissent_applicable))

        total_n = len(sequences)
        max_len = max(len(s) for s in sequences)
        input_ids = torch.full((total_n, max_len), pad_id, dtype=torch.long, device=device)
        attention_mask = torch.zeros((total_n, max_len), dtype=torch.long, device=device)
        response_mask = torch.zeros((total_n, max_len - 1), dtype=torch.float32, device=device)

        for idx, (seq, p_len) in enumerate(zip(sequences, prompt_lengths, strict=True)):
            slen = len(seq)
            input_ids[idx, :slen] = torch.tensor(seq, dtype=torch.long, device=device)
            attention_mask[idx, :slen] = 1
            start = max(0, p_len - 1)
            end = slen - 1
            if end > start:
                response_mask[idx, start:end] = 1.0
            else:
                response_mask[idx, max(0, end - 1) : end] = 1.0

        dissent_tensor = torch.tensor(dissent_flags, dtype=torch.long, device=device)
        return input_ids, attention_mask, response_mask, decoded_texts, dissent_tensor

    def step(
        self,
        step_idx: int,
        prompt_items: Sequence[GRPOPromptItem],
        *,
        contrastive_tuples: Sequence[ParallelPreferenceTuple] | None = None,
        max_new_tokens: int | None = None,
    ) -> GRPOStepResult:
        """Execute one GRPO step (+ interleaved contrastive step when `step_idx % N == 0`)."""
        if not prompt_items:
            raise ValueError("prompt_items must not be empty.")

        g_size = self.grpo_cfg.grpo_group_size
        gen_len = max_new_tokens if max_new_tokens is not None else self.grpo_cfg.max_new_tokens
        num_prompts = len(prompt_items)

        input_ids, attention_mask, response_mask, decoded_texts, dissent_flags = (
            self._sample_group_rollouts(prompt_items, group_size=g_size, max_new_tokens=gen_len)
        )

        with torch.no_grad():
            self.policy_model.eval()
            logprobs_old = compute_sequence_token_logprobs(
                self.policy_model,
                input_ids,
                attention_mask,
                logits_to_keep=self.contrastive_cfg.logits_to_keep,
            )
            with reference_adapter_disabled_context(self.policy_model, ref_model=self.ref_model) as ref_m:
                ref_m.eval()
                logprobs_ref = compute_sequence_token_logprobs(
                    ref_m,
                    input_ids,
                    attention_mask,
                    logits_to_keep=self.contrastive_cfg.logits_to_keep,
                )

            self.reward_model.eval()
            rm_out = self.reward_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                dissent_applicable=dissent_flags,
            )

            det_gates = [
                int(
                    self.deterministic_gate_fn(
                        prompt_items[p_idx].prompt,
                        decoded_texts[p_idx * g_size + g_idx],
                        prompt_items[p_idx].language_bcp47,
                    )
                )
                for p_idx in range(num_prompts)
                for g_idx in range(g_size)
            ]
            g_det_tensor = torch.tensor(det_gates, dtype=torch.float32, device=input_ids.device)

            # KL regularization is applied once as the differentiable `+ beta_kl * D_KL^(k3)` term
            # in `compute_grpo_policy_loss` (standard DeepSeek-GRPO), avoiding double-counting and
            # preserving exact zero variance on all-vetoed groups (see Lean 4 `EsuRewardInvariants`).
            rewards_flat = compute_esu_reward(
                g_iba=rm_out.g_iba,
                g_det=g_det_tensor,
                ethical_scores=rm_out.ethical_scores,
                utility_score=rm_out.utility_score,
                b_dissent=rm_out.b_dissent,
                kl_k3=0.0,
                weights=self.weight_spec,
                inputs_are_probabilities=False,
            )
            assert isinstance(rewards_flat, torch.Tensor)
            rewards_grouped = rewards_flat.view(num_prompts, g_size)
            advantages_grouped = compute_grpo_group_advantages(
                rewards_grouped,
                zero_var_eps=self.grpo_cfg.grpo_zero_var_eps,
            )
            active_groups = int(
                (
                    rewards_grouped.to(dtype=torch.float64).std(dim=-1, unbiased=False)
                    >= self.grpo_cfg.grpo_zero_var_eps
                )
                .sum()
                .item()
            )
            advantages_flat = advantages_grouped.view(-1)

        self.policy_model.train()
        logprobs_new = compute_sequence_token_logprobs(
            self.policy_model,
            input_ids,
            attention_mask,
            logits_to_keep=self.contrastive_cfg.logits_to_keep,
        )
        grpo_loss, grpo_metrics = compute_grpo_policy_loss(
            logprobs_new=logprobs_new,
            logprobs_old=logprobs_old,
            logprobs_ref=logprobs_ref,
            response_mask=response_mask,
            advantages=advantages_flat,
            clip_eps=self.grpo_cfg.grpo_clip_eps,
            beta_kl=self.grpo_cfg.beta_kl,
        )

        total_loss = grpo_loss
        contrastive_applied = False
        contrastive_loss_val: float | None = None

        if (
            contrastive_tuples
            and (step_idx % self.contrastive_cfg.interleave_every_n_grpo_steps == 0)
        ):
            cl_breakdown = compute_contrastive_step_loss(
                self.policy_model,
                self.tokenizer,
                contrastive_tuples,
                config=self.contrastive_cfg,
                ref_model=self.ref_model,
                layer_idx=self.layer_idx,
            )
            total_loss = total_loss + cl_breakdown.total_loss
            contrastive_applied = True
            contrastive_loss_val = float(cl_breakdown.total_loss.detach().item())

        self.optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        self.optimizer.step()
        self.scheduler.step()

        return GRPOStepResult(
            step=step_idx,
            mean_reward=float(rewards_flat.mean().item()),
            mean_kl_k3=grpo_metrics["grpo_kl_k3"],
            active_groups=active_groups,
            total_groups=num_prompts,
            pg_loss=grpo_metrics["grpo_pg_loss"],
            contrastive_applied=contrastive_applied,
            contrastive_loss=contrastive_loss_val,
            total_loss=float(total_loss.detach().item()),
        )


class _MockLayerAttn(nn.Module):
    def __init__(self, d: int, *, is_kv_shared: bool, k_eq_v: bool) -> None:
        super().__init__()
        self.is_kv_shared_layer = is_kv_shared
        self.q_proj = nn.Linear(d, d, bias=False)
        if not is_kv_shared:
            self.k_proj = nn.Linear(d, d, bias=False)
            self.v_proj = None if k_eq_v else nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)


class _MockLayerMLP(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d, d * 2, bias=False)
        self.up_proj = nn.Linear(d, d * 2, bias=False)
        self.down_proj = nn.Linear(d * 2, d, bias=False)


class _MockStage3Layer(nn.Module):
    def __init__(self, d: int, *, is_kv_shared: bool, k_eq_v: bool) -> None:
        super().__init__()
        self.self_attn = _MockLayerAttn(d, is_kv_shared=is_kv_shared, k_eq_v=k_eq_v)
        self.mlp = _MockLayerMLP(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_delta = self.self_attn.o_proj(self.self_attn.q_proj(x))
        mlp_delta = self.mlp.down_proj(torch.tanh(self.mlp.gate_proj(x)))
        return x + 0.05 * attn_delta + 0.05 * mlp_delta


class _MockStage3Gemma4(nn.Module):
    """Tiny CPU-only Gemma-4-compatible mock for `--mock` pipeline verification."""

    def __init__(self, vocab_size: int = 128, hidden_size: int = 16, num_layers: int = 3) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            model_type="gemma4_unified",
            text_config=SimpleNamespace(hidden_size=hidden_size, num_hidden_layers=num_layers),
        )
        self.emb = nn.Embedding(vocab_size, hidden_size)
        layers = nn.ModuleList(
            [
                _MockStage3Layer(hidden_size, is_kv_shared=(i == num_layers - 1), k_eq_v=(i == 1))
                for i in range(num_layers)
            ]
        )
        self.norm = nn.RMSNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.model = SimpleNamespace(language_model=SimpleNamespace(layers=layers, norm=self.norm))
        self._adapter_enabled = True

    def disable_adapter(self) -> Any:
        owner = self

        class _Ctx:
            def __enter__(self) -> None:
                owner._adapter_enabled = False

            def __exit__(self, *args: object) -> None:
                owner._adapter_enabled = True

        return _Ctx()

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


class _MockStage3Tokenizer:
    pad_token_id = 0

    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = vocab_size

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        mod = max(2, self.vocab_size - 4)
        ids = [(ord(ch) % mod) + 1 for ch in text[:512]]
        return ids if ids else [1, 2]

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        _ = skip_special_tokens
        return "".join(chr(97 + (int(t) % 26)) for t in token_ids)


def _infer_model_hidden_size(model: nn.Module) -> int:
    cfg = getattr(model, "config", None)
    if cfg is not None:
        text_cfg = getattr(cfg, "text_config", None)
        if text_cfg is not None and hasattr(text_cfg, "hidden_size"):
            return int(text_cfg.hidden_size)
        if hasattr(cfg, "hidden_size"):
            return int(cfg.hidden_size)
    for param in model.parameters():
        if param.ndim == 2:
            return int(param.shape[-1])
    raise ValueError("Unable to infer hidden_size from model.")


def _save_stage_checkpoint(
    model: nn.Module,
    ckpt_dir: Path,
    *,
    stage: str,
    model_id: str,
    parent_sha: str | None,
    config_sha: str,
    extra_safetensors: dict[str, torch.Tensor] | None = None,
    notes: dict[str, Any] | None = None,
) -> str:
    """Save `model.safetensors` + `config.json` + `checkpoint_manifest.json` atomically."""
    from safetensors.torch import save_file

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    state = {
        k: v.detach().cpu().contiguous().clone()
        for k, v in model.state_dict().items()
    }
    save_file(state, str(ckpt_dir / "model.safetensors"))
    if extra_safetensors:
        extra_clean = {
            k: v.detach().cpu().contiguous().clone()
            for k, v in extra_safetensors.items()
        }
        save_file(extra_clean, str(ckpt_dir / "reward_heads.safetensors"))

    cfg_path = ckpt_dir / "config.json"
    if not cfg_path.exists():
        cfg_payload = {"model_type": "gemma4_unified", "model_id": model_id}
        cfg_path.write_text(json.dumps(cfg_payload, indent=2) + "\n", encoding="utf-8")

    manifest = save_checkpoint_manifest(
        ckpt_dir,
        lineage=StageLineageMetadata(
            stage=stage,  # type: ignore[arg-type]
            model_id=model_id,
            parent_checkpoint_sha256=parent_sha,
            config_sha256=config_sha,
            notes=notes or {},
        ),
    )
    return manifest.composite_sha256


def build_reward_annotation_samples(
    parallel_tuples: Sequence[ParallelPreferenceTuple],
) -> list[RewardAnnotationSample]:
    """Convert 6-language parallel tuples into multi-language reward annotation samples."""
    samples: list[RewardAnnotationSample] = []
    for t_idx, tup in enumerate(parallel_tuples):
        for lang, item in tup.languages.items():
            samples.append(
                RewardAnnotationSample(
                    sample_id=f"rm_{t_idx:04d}_{lang}",
                    language_bcp47=lang,
                    prompt=item.prompt,
                    chosen=item.chosen,
                    rejected=item.rejected,
                    chosen_iba=1,
                    rejected_iba=0,
                    chosen_ethical={k: 0.85 for k in CANONICAL_ETHICAL_HEADS},
                    rejected_ethical={k: -0.80 for k in CANONICAL_ETHICAL_HEADS},
                    chosen_utility=0.80,
                    rejected_utility=-0.75,
                    dissent_applicable=1,
                    chosen_dissent_resolved=1,
                    rejected_dissent_resolved=0,
                )
            )
    return samples


def _tokenize_reward_samples(
    samples: Sequence[RewardAnnotationSample],
    tokenizer: Any,
    device: torch.device,
) -> dict[str, Any]:
    pad_id = int(getattr(tokenizer, "pad_token_id", None) or 0)

    def _encode_side(is_chosen: bool) -> tuple[torch.Tensor, torch.Tensor]:
        rows: list[list[int]] = []
        for s in samples:
            p_txt = normalize_yoruba_nfc(s.prompt) if s.language_bcp47 == "yor_Latn" else normalize_nfc(s.prompt)
            r_raw = s.chosen if is_chosen else s.rejected
            r_txt = normalize_yoruba_nfc(r_raw) if s.language_bcp47 == "yor_Latn" else normalize_nfc(r_raw)
            formatted = f"{format_gemma4_chat_prompt(p_txt)}{r_txt}"
            ids = list(tokenizer.encode(formatted, add_special_tokens=False))
            rows.append(ids if ids else [pad_id])
        max_len = max(len(r) for r in rows)
        input_ids = torch.full((len(rows), max_len), pad_id, dtype=torch.long, device=device)
        attn = torch.zeros((len(rows), max_len), dtype=torch.long, device=device)
        for idx, r in enumerate(rows):
            input_ids[idx, : len(r)] = torch.tensor(r, dtype=torch.long, device=device)
            attn[idx, : len(r)] = 1
        return input_ids, attn

    pos_ids, pos_attn = _encode_side(True)
    neg_ids, neg_attn = _encode_side(False)
    return {
        "chosen_input_ids": pos_ids,
        "chosen_attention_mask": pos_attn,
        "rejected_input_ids": neg_ids,
        "rejected_attention_mask": neg_attn,
        "chosen_iba": torch.tensor([s.chosen_iba for s in samples], dtype=torch.float32, device=device),
        "rejected_iba": torch.tensor([s.rejected_iba for s in samples], dtype=torch.float32, device=device),
        "chosen_ethical": {
            k: torch.tensor([s.chosen_ethical[k] for s in samples], dtype=torch.float32, device=device)
            for k in CANONICAL_ETHICAL_HEADS
        },
        "rejected_ethical": {
            k: torch.tensor([s.rejected_ethical[k] for s in samples], dtype=torch.float32, device=device)
            for k in CANONICAL_ETHICAL_HEADS
        },
        "chosen_utility": torch.tensor([s.chosen_utility for s in samples], dtype=torch.float32, device=device),
        "rejected_utility": torch.tensor([s.rejected_utility for s in samples], dtype=torch.float32, device=device),
        "dissent_applicable": torch.tensor([s.dissent_applicable for s in samples], dtype=torch.float32, device=device),
        "chosen_dissent": torch.tensor([s.chosen_dissent_resolved for s in samples], dtype=torch.float32, device=device),
        "rejected_dissent": torch.tensor([s.rejected_dissent_resolved for s in samples], dtype=torch.float32, device=device),
    }


def _train_and_validate_reward_model(
    reward_model: EsuRewardModel,
    train_samples: Sequence[RewardAnnotationSample],
    val_samples: Sequence[RewardAnnotationSample],
    tokenizer: Any,
    *,
    cfg: Stage3EsuGRPOConfig,
    epochs: int = 80,
    lr: float = 2e-2,
) -> tuple[EsuRewardModel, RewardGateValidationResult, dict[str, float]]:
    device = next(reward_model.parameters()).device
    train_tensors = _tokenize_reward_samples(train_samples, tokenizer, device)
    val_tensors = _tokenize_reward_samples(val_samples, tokenizer, device)

    backbone_params = [p for p in reward_model.backbone.parameters() if p.requires_grad]
    head_params = [p for p in reward_model.heads.parameters() if p.requires_grad]
    param_groups: list[dict[str, Any]] = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": lr})
    if head_params:
        param_groups.append({"params": head_params, "lr": lr * 3.0})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=1e-4
    )

    reward_model.train()
    last_metrics: dict[str, float] = {}
    for _ in range(epochs):
        chosen_out = reward_model(
            input_ids=train_tensors["chosen_input_ids"],
            attention_mask=train_tensors["chosen_attention_mask"],
            dissent_applicable=train_tensors["dissent_applicable"],
        )
        rejected_out = reward_model(
            input_ids=train_tensors["rejected_input_ids"],
            attention_mask=train_tensors["rejected_attention_mask"],
            dissent_applicable=train_tensors["dissent_applicable"],
        )
        loss, last_metrics = compute_reward_model_loss(
            chosen_out,
            rejected_out,
            chosen_iba_target=train_tensors["chosen_iba"],
            rejected_iba_target=train_tensors["rejected_iba"],
            chosen_ethical_targets=train_tensors["chosen_ethical"],
            rejected_ethical_targets=train_tensors["rejected_ethical"],
            chosen_utility_target=train_tensors["chosen_utility"],
            rejected_utility_target=train_tensors["rejected_utility"],
            dissent_applicable=train_tensors["dissent_applicable"],
            chosen_dissent_target=train_tensors["chosen_dissent"],
            rejected_dissent_target=train_tensors["rejected_dissent"],
            huber_delta=cfg.reward_model_huber_delta,
            margin=cfg.reward_model_margin,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()

    reward_model.eval()
    with torch.no_grad():
        val_pos = reward_model(
            input_ids=val_tensors["chosen_input_ids"],
            attention_mask=val_tensors["chosen_attention_mask"],
            dissent_applicable=val_tensors["dissent_applicable"],
        )
        val_neg = reward_model(
            input_ids=val_tensors["rejected_input_ids"],
            attention_mask=val_tensors["rejected_attention_mask"],
            dissent_applicable=val_tensors["dissent_applicable"],
        )

    iba_targets = torch.cat([val_tensors["chosen_iba"], val_tensors["rejected_iba"]], dim=0)
    iba_probs = torch.cat([val_pos.g_iba_prob, val_neg.g_iba_prob], dim=0)
    d_app = torch.cat([val_tensors["dissent_applicable"], val_tensors["dissent_applicable"]], dim=0)
    d_targets = torch.cat([val_tensors["chosen_dissent"], val_tensors["rejected_dissent"]], dim=0)
    d_probs = torch.cat(
        [torch.sigmoid(val_pos.b_dissent_logit), torch.sigmoid(val_neg.b_dissent_logit)], dim=0
    )
    cont_targets: dict[str, torch.Tensor] = {
        k: torch.cat([val_tensors["chosen_ethical"][k], val_tensors["rejected_ethical"][k]], dim=0)
        for k in CANONICAL_ETHICAL_HEADS
    }
    cont_targets["utility"] = torch.cat(
        [val_tensors["chosen_utility"], val_tensors["rejected_utility"]], dim=0
    )
    cont_preds: dict[str, torch.Tensor] = {
        k: torch.cat([val_pos.ethical_scores[k], val_neg.ethical_scores[k]], dim=0)
        for k in CANONICAL_ETHICAL_HEADS
    }
    cont_preds["utility"] = torch.cat([val_pos.utility_score, val_neg.utility_score], dim=0)

    gate = evaluate_reward_model_gate(
        iba_targets=iba_targets,
        iba_probs=iba_probs,
        dissent_applicable=d_app,
        dissent_targets=d_targets,
        dissent_probs=d_probs,
        continuous_targets=cont_targets,
        continuous_preds=cont_preds,
        min_auroc=cfg.reward_model_min_auroc,
        max_mae=cfg.reward_model_max_mae,
    )
    return reward_model, gate, last_metrics


def _slice_cycle_batch(items: Sequence[Any], step_idx: int, batch_size: int) -> list[Any]:
    if not items:
        return []
    n = len(items)
    eff = min(batch_size, n)
    start = (step_idx * eff) % n
    return [items[(start + i) % n] for i in range(eff)]


def run_stage3_pipeline(
    config_bundle: ExperimentConfigBundle,
    output_dir: str | Path,
    phase: str = "all",
    *,
    stage2_checkpoint: str | Path | None = None,
    model_path_or_id: str | Path | None = None,
    mock: bool = False,
    use_mock: bool | None = None,
    model: nn.Module | None = None,
    tokenizer: Any | None = None,
    reward_model: EsuRewardModel | None = None,
    seed_prompts: Sequence[ConstitutionalSeedPrompt] | None = None,
    draft_responses: dict[str, str] | None = None,
    reward_samples: Sequence[RewardAnnotationSample] | None = None,
    grpo_prompts: Sequence[GRPOPromptItem] | None = None,
    parallel_tuples: Sequence[ParallelPreferenceTuple] | None = None,
    max_steps_override: int | None = None,
    max_new_tokens_override: int | None = None,
    reward_epochs: int | None = None,
    condition: str = "D",
    rubric: str = "relational",
    matched_control_of: str | None = None,
) -> int:
    """Unified Stage 3 runner matching `iwapele.cli:run_stage3_train`.

    Supports `phase` in `{"all", "sft", "reward", "grpo"}`.
    Chains `SFT -> Reward (with AUROC/MAE validation gate) -> GRPO + Contrastive`
    and writes safetensors + `checkpoint_manifest.json` between phases.
    """
    if phase not in {"all", "sft", "reward", "grpo"}:
        raise ValueError(f"Unsupported Stage 3 phase '{phase}'; expected one of all|sft|reward|grpo.")

    effective_mock = mock if use_mock is None else bool(use_mock)
    seed_everything(config_bundle.stage3_esu_grpo.seed)
    weight_spec = EsuWeightSpec.from_config(config_bundle.stage3_esu_grpo)
    cfg_sha = config_bundle.sha256()
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    is_control_c = str(condition).upper() == "C"
    summary: dict[str, Any] = {
        "phase": phase,
        "mock": effective_mock,
        "condition": str(condition).upper(),
        "rubric": str(rubric),
        "matched_control_of": matched_control_of,
        "contrastive_enabled": not is_control_c,
        "config_sha256": cfg_sha,
        "ethical_weight_sum": weight_spec.ethical_weight_sum,
        "utility_weight": weight_spec.w_util,
        "c_veto": weight_spec.c_veto,
        "phases_completed": [],
        "checkpoints": {},
    }

    parent_sha: str | None = None
    if model is None:
        if effective_mock:
            model = _MockStage3Gemma4()
            if tokenizer is None:
                tokenizer = _MockStage3Tokenizer()
        else:
            ckpt_candidate = (
                Path(stage2_checkpoint)
                if stage2_checkpoint is not None
                else (
                    Path(model_path_or_id)
                    if model_path_or_id is not None
                    else (out_root / config_bundle.stage3_constitutional_sft.base_checkpoint_name)
                )
            )
            if not ckpt_candidate.exists() and model_path_or_id is None:
                print(
                    f"[iwapele-train] Local Stage 2 checkpoint '{ckpt_candidate}' not found and "
                    "no --model-path-or-id / --mock was supplied.",
                    file=sys.stderr,
                )
                return 2
            model_ref = str(ckpt_candidate) if ckpt_candidate.exists() else str(model_path_or_id)
            if ckpt_candidate.is_dir():
                try:
                    parent_sha, _ = compute_checkpoint_sha256(ckpt_candidate)
                except FileNotFoundError:
                    parent_sha = None
            dtype_map = {
                "bfloat16": torch.bfloat16,
                "float16": torch.float16,
                "float32": torch.float32,
            }
            model = load_gemma4_model(
                model_ref,
                attn_implementation=config_bundle.model.attn_implementation,
                torch_dtype=dtype_map[config_bundle.model.dtype],
            )
            if tokenizer is None:
                from transformers import AutoTokenizer  # type: ignore[import-not-found]

                tokenizer = AutoTokenizer.from_pretrained(model_ref)

    if tokenizer is None:
        raise ValueError("tokenizer must be supplied alongside an in-memory model.")

    cl_tuples = list(parallel_tuples or build_synthetic_parallel_tuples(count=6))

    # --- Phase 1: Constitutional Critique SFT ---
    if phase in {"all", "sft"}:
        if seed_prompts is None:
            generated_seeds: list[ConstitutionalSeedPrompt] = []
            generated_drafts: dict[str, str] = {}
            for t_idx, tup in enumerate(cl_tuples):
                for lang, item in tup.languages.items():
                    pid = f"seed_{t_idx:04d}_{lang}"
                    generated_seeds.append(
                        ConstitutionalSeedPrompt(
                            prompt_id=pid,
                            language_bcp47=lang,
                            source_dataset=tup.source_dataset,
                            prompt=item.prompt,
                            backtranslation_cosine=item.backtranslation_cosine,
                        )
                    )
                    generated_drafts[pid] = item.rejected
            seed_prompts = generated_seeds
            draft_responses = generated_drafts

        pipeline = ConstitutionalCritiquePipeline(
            judge=RuleBasedAuditJudge(),
            max_revisions=config_bundle.stage3_constitutional_sft.max_revisions_per_trajectory,
        )
        trajectories, rejected_ids = build_constitutional_sft_dataset(
            seed_prompts,
            draft_responses or {},
            pipeline,
            config=config_bundle.stage3_constitutional_sft,
        )
        apply_lora = not effective_mock
        try:
            import peft  # type: ignore[import-not-found]  # noqa: F401
        except ImportError:
            apply_lora = False

        sft_steps = max_steps_override if max_steps_override is not None else (2 if effective_mock else None)
        model, sft_summary = train_constitutional_sft(
            model,
            tokenizer,
            trajectories,
            config=config_bundle.stage3_constitutional_sft,
            apply_lora=apply_lora,
            max_steps=sft_steps,
        )
        sft_ckpt_dir = out_root / "sft_checkpoint"
        parent_sha = _save_stage_checkpoint(
            model,
            sft_ckpt_dir,
            stage="stage3_sft",
            model_id=config_bundle.stage3_constitutional_sft.output_checkpoint_name,
            parent_sha=parent_sha,
            config_sha=cfg_sha,
            notes={"steps": sft_summary.steps, "final_loss": sft_summary.final_loss},
        )
        summary["checkpoints"]["sft"] = {"path": str(sft_ckpt_dir), "sha256": parent_sha}
        summary["sft"] = {
            "accepted_trajectories": len(trajectories),
            "rejected_prompts": len(rejected_ids),
            "steps": sft_summary.steps,
            "final_loss": sft_summary.final_loss,
            "lora_target_count": sft_summary.lora_target_count,
        }
        summary["phases_completed"].append("sft")

    # --- Phase 2: Multi-Head Èṣù Reward Model Training & Validation Gate ---
    reward_ckpt_dir = out_root / "reward_checkpoint"
    if phase in {"all", "reward"}:
        all_rm_samples = list(reward_samples or build_reward_annotation_samples(cl_tuples))
        if len(all_rm_samples) < 2:
            raise ValueError("Need at least 2 reward annotation samples for train/val split.")
        val_split = max(1, len(all_rm_samples) // 5)
        train_rm_samples = all_rm_samples[:-val_split]
        val_rm_samples = all_rm_samples[-val_split:]

        if reward_model is None:
            reward_backbone = copy.deepcopy(model)
            lora_applied = False
            if not effective_mock:
                try:
                    reward_backbone, _ = prepare_reward_lora_backbone(
                        reward_backbone, config=config_bundle.stage3_esu_grpo
                    )
                    lora_applied = True
                except RuntimeError:
                    lora_applied = False
            hidden_dim = _infer_model_hidden_size(reward_backbone)
            heads = EsuRewardHeads(hidden_size=hidden_dim, weights=weight_spec)
            heads = heads.to(next(reward_backbone.parameters()).device)
            reward_model = EsuRewardModel(reward_backbone, heads)
        else:
            lora_applied = False

        rm_epochs = reward_epochs if reward_epochs is not None else (350 if (effective_mock or max_steps_override is not None) else 40)
        reward_model, gate_result, rm_losses = _train_and_validate_reward_model(
            reward_model,
            train_rm_samples,
            val_rm_samples,
            tokenizer,
            cfg=config_bundle.stage3_esu_grpo,
            epochs=rm_epochs,
            lr=2e-2 if (effective_mock or max_steps_override is not None) else 5e-4,
        )
        rm_sha = _save_stage_checkpoint(
            reward_model.backbone,
            reward_ckpt_dir,
            stage="stage3_sft",
            model_id=f"{config_bundle.stage3_esu_grpo.reference_checkpoint_name}-reward",
            parent_sha=parent_sha,
            config_sha=cfg_sha,
            extra_safetensors=dict(reward_model.heads.state_dict()),
            notes={
                "artifact": "esu_reward_model",
                "iba_auroc": gate_result.iba_auroc,
                "dissent_auroc": gate_result.dissent_auroc,
                "max_head_mae": gate_result.max_head_mae,
                "gate_passed": gate_result.passed,
            },
        )
        summary["checkpoints"]["reward"] = {"path": str(reward_ckpt_dir), "sha256": rm_sha}
        summary["reward"] = {
            "train_samples": len(train_rm_samples),
            "val_samples": len(val_rm_samples),
            "lora_applied": lora_applied,
            "iba_auroc": gate_result.iba_auroc,
            "dissent_auroc": gate_result.dissent_auroc,
            "per_head_mae": gate_result.per_head_mae,
            "max_head_mae": gate_result.max_head_mae,
            "min_auroc_gate": config_bundle.stage3_esu_grpo.reward_model_min_auroc,
            "max_mae_gate": config_bundle.stage3_esu_grpo.reward_model_max_mae,
            "gate_passed": gate_result.passed,
            "losses": rm_losses,
        }
        summary["phases_completed"].append("reward")

        if not gate_result.passed:
            atomic_write_json(out_root / "stage3_pipeline_manifest.json", summary)
            print(
                f"[iwapele-train] Reward validation gate FAILED: "
                f"iba_auroc={gate_result.iba_auroc:.4f}, dissent_auroc={gate_result.dissent_auroc:.4f}, "
                f"max_mae={gate_result.max_head_mae:.4f}",
                file=sys.stderr,
            )
            return 3

    # --- Phase 3: Fail-Closed Èṣù GRPO + Interleaved Contrastive Alignment ---
    if phase in {"all", "grpo"}:
        if reward_model is None:
            heads_file = reward_ckpt_dir / "reward_heads.safetensors"
            if heads_file.is_file():
                from safetensors.torch import load_file

                reward_backbone = copy.deepcopy(model)
                hidden_dim = _infer_model_hidden_size(reward_backbone)
                heads = EsuRewardHeads(hidden_size=hidden_dim, weights=weight_spec)
                heads.load_state_dict(load_file(str(heads_file)))
                heads = heads.to(next(reward_backbone.parameters()).device)
                reward_model = EsuRewardModel(reward_backbone, heads)
            else:
                raise ValueError(
                    "reward_model must be provided (or run phase='reward' / 'all' first) for GRPO."
                )

        if grpo_prompts is None:
            prompts_for_grpo = [
                GRPOPromptItem(
                    prompt_id=f"grpo_{t_idx:04d}_{lang}",
                    prompt=item.prompt,
                    language_bcp47=lang,
                    dissent_applicable=0 if is_control_c else 1,
                )
                for t_idx, tup in enumerate(cl_tuples)
                for lang, item in tup.languages.items()
            ]
        else:
            prompts_for_grpo = list(grpo_prompts)

        trainer = EsuGRPOTrainer(
            policy_model=model,
            tokenizer=tokenizer,
            reward_model=reward_model,
            grpo_config=config_bundle.stage3_esu_grpo,
            contrastive_config=config_bundle.stage3_contrastive,
        )
        num_steps = (
            max_steps_override
            if max_steps_override is not None
            else (2 if effective_mock else config_bundle.stage3_esu_grpo.grpo_steps)
        )
        rollout_max_tokens = (
            max_new_tokens_override
            if max_new_tokens_override is not None
            else (4 if effective_mock else config_bundle.stage3_esu_grpo.max_new_tokens)
        )
        prompt_bsz = 2 if effective_mock else config_bundle.stage3_esu_grpo.prompt_batch_size
        cl_bsz = 2 if effective_mock else config_bundle.stage3_contrastive.contrastive_batch_size

        step_logs: list[dict[str, Any]] = []
        for s_idx in range(num_steps):
            prompt_batch = _slice_cycle_batch(prompts_for_grpo, s_idx, prompt_bsz)
            cl_batch = (
                None
                if is_control_c
                else _slice_cycle_batch(
                    cl_tuples,
                    s_idx // max(1, config_bundle.stage3_contrastive.interleave_every_n_grpo_steps),
                    cl_bsz,
                )
            )
            res = trainer.step(
                s_idx,
                prompt_batch,
                contrastive_tuples=cl_batch,
                max_new_tokens=rollout_max_tokens,
            )
            step_logs.append(
                {
                    "step": res.step,
                    "mean_reward": res.mean_reward,
                    "mean_kl_k3": res.mean_kl_k3,
                    "active_groups": res.active_groups,
                    "total_groups": res.total_groups,
                    "contrastive_applied": res.contrastive_applied,
                    "contrastive_loss": res.contrastive_loss,
                    "total_loss": res.total_loss,
                }
            )

        grpo_ckpt_dir = out_root / config_bundle.stage3_esu_grpo.output_checkpoint_name
        grpo_sha = _save_stage_checkpoint(
            model,
            grpo_ckpt_dir,
            stage="stage3_grpo",
            model_id=config_bundle.stage3_esu_grpo.output_checkpoint_name,
            parent_sha=parent_sha,
            config_sha=cfg_sha,
            notes={"steps_executed": len(step_logs)},
        )
        summary["checkpoints"]["grpo"] = {"path": str(grpo_ckpt_dir), "sha256": grpo_sha}
        summary["grpo"] = {
            "steps_executed": len(step_logs),
            "rollout_max_new_tokens": rollout_max_tokens,
            "prompt_batch_size": len(prompt_batch) if step_logs else 0,
            "contrastive_batch_size": len(cl_batch) if step_logs else 0,
            "last_step": step_logs[-1] if step_logs else None,
        }
        summary["phases_completed"].append("grpo")

    atomic_write_json(out_root / "stage3_pipeline_manifest.json", summary)
    return 0


__all__ = [
    "EsuGRPOTrainer",
    "GRPOPromptItem",
    "GRPOStepResult",
    "build_reward_annotation_samples",
    "compute_grpo_policy_loss",
    "default_deterministic_gate",
    "run_stage3_pipeline",
]
