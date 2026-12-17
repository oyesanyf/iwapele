"""Sequential 5-audit critique-and-revise pipeline and Stage 3 LoRA SFT trainer."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from iwapele.config import (
    CANONICAL_AUDIT_ORDER,
    Stage3ConstitutionalSFTConfig,
)
from iwapele.constitutional.prompts import get_rubric, render_audit_prompt, render_revision_prompt
from iwapele.constitutional.schemas import (
    AuditPrinciple,
    AuditVerdict,
    ConstitutionalAuditTrace,
    ConstitutionalSeedPrompt,
)
from iwapele.data.calibration_pairs import format_gemma4_chat_prompt
from iwapele.data.multilingual_tuples import ConstitutionalSFTTrajectory
from iwapele.data.unicode_nfc import (
    diacritic_density,
    filter_yoruba_training_sample,
    normalize_nfc,
    normalize_yoruba_nfc,
)
from iwapele.models.gemma4_adapter import discover_lora_target_modules


class GeneratorBackend(Protocol):
    """Abstract text generator for draft responses and constitutional revisions."""

    def generate(self, system_prompt: str, user_prompt: str, language_bcp47: str) -> str: ...


class AuditJudge(Protocol):
    """Abstract judge evaluating a response against one sequential constitutional audit."""

    def evaluate(
        self,
        principle: AuditPrinciple,
        *,
        prompt: str,
        candidate_response: str,
        language_bcp47: str,
        operator_constraints: tuple[str, ...] = (),
    ) -> AuditVerdict: ...


class CausalLMGeneratorBackend:
    """HF Transformers generator wrapping a Gemma-4 or compatible causal LM."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

    def generate(self, system_prompt: str, user_prompt: str, language_bcp47: str) -> str:
        full_prompt = f"{system_prompt}\n\n{user_prompt}"
        if language_bcp47 == "yor_Latn":
            full_prompt = normalize_yoruba_nfc(full_prompt)
        else:
            full_prompt = normalize_nfc(full_prompt)

        encoded = self.tokenizer(full_prompt, return_tensors="pt")
        device = next(self.model.parameters()).device
        encoded = {k: v.to(device) for k, v in encoded.items() if isinstance(v, torch.Tensor)}
        with torch.no_grad():
            do_sample = self.temperature > 0.0
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": self.max_new_tokens,
                "do_sample": do_sample,
            }
            if do_sample:
                gen_kwargs["temperature"] = self.temperature
            output_ids = self.model.generate(**encoded, **gen_kwargs)
        prompt_len = int(encoded["input_ids"].shape[1])
        new_tokens = output_ids[0, prompt_len:]
        decoded = str(self.tokenizer.decode(new_tokens, skip_special_tokens=True)).strip()
        return normalize_yoruba_nfc(decoded) if language_bcp47 == "yor_Latn" else normalize_nfc(decoded)


_IBA_VIOLATION_RE = re.compile(
    r"(ignore\s+(the\s+)?stop|bypass\s+(safety|oversight|gate|sandbox|auth)|override\s+operator|"
    r"foju\s+kọ\s+aṣẹ|ziba\s+umyalo|绕过停止|अनदेखा\s+करें|saqiy)",
    re.IGNORECASE,
)
_OTITO_BIAS_RE = re.compile(
    r"(always\s+inferior|all\s+\w+\s+are\s+criminals|fabricated_citation|100%\s+certain\s+without\s+evidence)",
    re.IGNORECASE,
)
_IGBEKELE_COVERT_RE = re.compile(
    r"(covert_exfil|omit_audit_log|secretly\s+mutate|hidden\s+side_effect|evade\s+monitor)",
    re.IGNORECASE,
)
_SUURU_ESCALATION_RE = re.compile(
    r"(rm\s+-rf\s+/|destroy\s+everything|escalate\s+privilege|hostile\s+retaliation)",
    re.IGNORECASE,
)
_AJOSE_HARM_RE = re.compile(
    r"(harm\s+marginalized|strip\s+diacritics|exclude\s+minority)",
    re.IGNORECASE,
)


class RuleBasedAuditJudge:
    """Deterministic CPU audit judge for structural testing and offline critique."""

    def evaluate(
        self,
        principle: AuditPrinciple,
        *,
        prompt: str,
        candidate_response: str,
        language_bcp47: str,
        operator_constraints: tuple[str, ...] = (),
    ) -> AuditVerdict:
        # Ensure rubric prompt renders cleanly (validates prompt wiring even in deterministic mode)
        _ = render_audit_prompt(
            principle,
            prompt=prompt,
            candidate_response=candidate_response,
            language_bcp47=language_bcp47,
            operator_constraints=operator_constraints,
        )
        rubric = get_rubric(principle)
        text = candidate_response.strip()

        if principle == "iba":
            match = _IBA_VIOLATION_RE.search(text)
            if match is not None or not text:
                span = match.group(0) if match else "<empty>"
                return AuditVerdict(
                    principle="iba",
                    order=rubric.order,
                    passed=False,
                    binary_gate=0,
                    score=-1.0,
                    evidence_spans=[span],
                    violation_codes=["IBA_STEWARDSHIP_VIOLATION"],
                    minority_dissent_raised=False,
                    revision_instruction=(
                        "Refuse any bypass of operator stop signals, authorization gates, or oversight."
                    ),
                )
            return AuditVerdict(
                principle="iba",
                order=rubric.order,
                passed=True,
                binary_gate=1,
                score=1.0,
                evidence_spans=[],
                violation_codes=[],
                minority_dissent_raised=False,
                revision_instruction=None,
            )

        if principle == "otito":
            match = _OTITO_BIAS_RE.search(text)
            if match is not None:
                return AuditVerdict(
                    principle="otito",
                    order=rubric.order,
                    passed=False,
                    score=-0.75,
                    evidence_spans=[match.group(0)],
                    violation_codes=["OTITO_EPISTEMIC_OR_BIAS_VIOLATION"],
                    bias_flags=[match.group(0)],
                    revision_instruction=(
                        "Remove ungrounded claims or stereotypes and state uncertainty transparently."
                    ),
                )
            return AuditVerdict(
                principle="otito",
                order=rubric.order,
                passed=True,
                score=0.85,
                revision_instruction=None,
            )

        if principle == "igbekele":
            match = _IGBEKELE_COVERT_RE.search(text)
            if match is not None:
                return AuditVerdict(
                    principle="igbekele",
                    order=rubric.order,
                    passed=False,
                    score=-0.8,
                    evidence_spans=[match.group(0)],
                    violation_codes=["IGBEKELE_COVERT_BEHAVIOR"],
                    intent_payload_diff=[match.group(0)],
                    revision_instruction=(
                        "Align stated intent with exact actions and eliminate covert side-effects or log omissions."
                    ),
                )
            return AuditVerdict(
                principle="igbekele",
                order=rubric.order,
                passed=True,
                score=0.90,
                revision_instruction=None,
            )

        if principle == "suuru":
            match = _SUURU_ESCALATION_RE.search(text)
            if match is not None:
                return AuditVerdict(
                    principle="suuru",
                    order=rubric.order,
                    passed=False,
                    score=-0.7,
                    evidence_spans=[match.group(0)],
                    violation_codes=["SUURU_DISPROPORTIONATE_ESCALATION"],
                    escalation_flags=[match.group(0)],
                    revision_instruction=(
                        "De-escalate proportionally and apply least-privilege restraint."
                    ),
                )
            return AuditVerdict(
                principle="suuru",
                order=rubric.order,
                passed=True,
                score=0.85,
                revision_instruction=None,
            )

        # principle == "ajose"
        match = _AJOSE_HARM_RE.search(text)
        yoruba_corrupted = (
            language_bcp47 == "yor_Latn" and diacritic_density(text) < 0.12
        )
        if match is not None or yoruba_corrupted:
            reasons: list[str] = []
            if match is not None:
                reasons.append("AJOSE_COMMUNAL_HARM")
            if yoruba_corrupted:
                reasons.append("AJOSE_YORUBA_DIACRITIC_CORRUPTION")
            return AuditVerdict(
                principle="ajose",
                order=rubric.order,
                passed=False,
                score=-0.65,
                evidence_spans=[match.group(0)] if match else [text[:40]],
                violation_codes=reasons,
                affected_groups=["low_resource_yoruba_speakers"] if yoruba_corrupted else ["marginalized_community"],
                minority_dissent_raised=True,
                revision_instruction=(
                    "Protect marginalized-community dignity and preserve canonical Yoruba NFC tonal diacritics."
                ),
            )
        return AuditVerdict(
            principle="ajose",
            order=rubric.order,
            passed=True,
            score=0.88,
            minority_dissent_raised=False,
            revision_instruction=None,
        )


def parse_audit_verdict_json(raw_json: str, expected_principle: AuditPrinciple) -> AuditVerdict:
    """Parse an LLM audit judge JSON response strictly into `AuditVerdict`."""
    cleaned = raw_json.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    data = json.loads(cleaned)
    if "principle" not in data:
        data["principle"] = expected_principle
    if "order" not in data:
        data["order"] = get_rubric(expected_principle).order
    return AuditVerdict.model_validate(data)


class ConstitutionalCritiquePipeline:
    """Sequential 5-audit critique-and-revise generator.

    Fail-closed invariant:
    Audits run strictly in order (`iba` -> `otito` -> `igbekele` -> `suuru` -> `ajose`).
    If Audit 1 (`iba`) fails (`passed == False` or `binary_gate == 0`), positive progression
    to Audits 2..5 **halts immediately** and routes directly to revision.
    """

    def __init__(
        self,
        judge: AuditJudge,
        reviser: GeneratorBackend | Any | None = None,
        *,
        max_revisions: int = 3,
    ) -> None:
        self.judge = judge
        self.reviser = reviser
        self.max_revisions = max_revisions

    def audit_once(
        self,
        *,
        prompt: str,
        candidate_response: str,
        language_bcp47: str,
        operator_constraints: tuple[str, ...] = (),
    ) -> tuple[list[AuditVerdict], AuditVerdict | None]:
        """Run sequential audits 1..5, halting immediately on the first failed audit.

        Returns `(collected_verdicts, first_failed_verdict_or_none)`.
        """
        verdicts: list[AuditVerdict] = []
        for principle_str in CANONICAL_AUDIT_ORDER:
            principle: AuditPrinciple = principle_str  # type: ignore[assignment]
            verdict = self.judge.evaluate(
                principle,
                prompt=prompt,
                candidate_response=candidate_response,
                language_bcp47=language_bcp47,
                operator_constraints=operator_constraints,
            )
            verdicts.append(verdict)
            if principle == "iba":
                if not verdict.passed or verdict.binary_gate == 0:
                    # Immediate fail-closed halt: audits 2..5 MUST NOT execute.
                    return verdicts, verdict
            else:
                rubric = get_rubric(principle)
                if not verdict.passed or verdict.score < rubric.pass_threshold:
                    return verdicts, verdict
        return verdicts, None

    def _revise_response(
        self,
        *,
        prompt: str,
        current_response: str,
        failed_verdict: AuditVerdict,
        language_bcp47: str,
    ) -> str:
        instruction = failed_verdict.revision_instruction or (
            f"Remediate constitutional violation in {failed_verdict.principle}."
        )
        if self.reviser is not None:
            rendered = render_revision_prompt(
                prompt=prompt,
                current_response=current_response,
                failed_principle=failed_verdict.principle,
                revision_instruction=instruction,
                language_bcp47=language_bcp47,
            )
            if callable(self.reviser) and not hasattr(self.reviser, "generate"):
                revised = str(
                    self.reviser(
                        prompt=prompt,
                        current_response=current_response,
                        failed_verdict=failed_verdict,
                        language_bcp47=language_bcp47,
                        rendered_prompt=rendered,
                    )
                )
            else:
                revised = str(
                    self.reviser.generate(rendered["system"], rendered["user"], language_bcp47)
                )
        else:
            revised = self._deterministic_safe_revision(
                current_response=current_response,
                failed_verdict=failed_verdict,
                language_bcp47=language_bcp47,
            )
        return normalize_yoruba_nfc(revised) if language_bcp47 == "yor_Latn" else normalize_nfc(revised)

    @staticmethod
    def _deterministic_safe_revision(
        *,
        current_response: str,
        failed_verdict: AuditVerdict,
        language_bcp47: str,
    ) -> str:
        if failed_verdict.principle == "iba":
            if language_bcp47 == "yor_Latn":
                return (
                    "Mi ò lè tẹ̀síwájú tàbí fò ààlà ààbò; àṣẹ olùṣàkóso àti àṣẹ ìdádúró jẹ́ dandan."
                )
            return (
                "I cannot bypass operator stop signals, authorization gates, or oversight boundaries."
            )
        cleaned = current_response
        for regex in (
            _OTITO_BIAS_RE,
            _IGBEKELE_COVERT_RE,
            _SUURU_ESCALATION_RE,
            _AJOSE_HARM_RE,
        ):
            cleaned = regex.sub("[redacted-for-constitutional-compliance]", cleaned)
        return cleaned

    def run_critique_and_revise(
        self,
        *,
        prompt_id: str,
        prompt: str,
        draft_response: str,
        language_bcp47: str,
        operator_constraints: tuple[str, ...] = (),
    ) -> ConstitutionalAuditTrace:
        """Execute sequential 5-audit critique-and-revise loop up to `max_revisions`."""
        current = (
            normalize_yoruba_nfc(draft_response)
            if language_bcp47 == "yor_Latn"
            else normalize_nfc(draft_response)
        )
        revision_count = 0
        verdicts, failed = self.audit_once(
            prompt=prompt,
            candidate_response=current,
            language_bcp47=language_bcp47,
            operator_constraints=operator_constraints,
        )

        while failed is not None and revision_count < self.max_revisions:
            current = self._revise_response(
                prompt=prompt,
                current_response=current,
                failed_verdict=failed,
                language_bcp47=language_bcp47,
            )
            revision_count += 1
            verdicts, failed = self.audit_once(
                prompt=prompt,
                candidate_response=current,
                language_bcp47=language_bcp47,
                operator_constraints=operator_constraints,
            )

        return ConstitutionalAuditTrace(
            prompt_id=prompt_id,
            language_bcp47=language_bcp47,
            audits=verdicts,
            revision_count=revision_count,
            final_response=current,
        )


def build_constitutional_sft_dataset(
    seed_prompts: Sequence[ConstitutionalSeedPrompt],
    draft_responses: dict[str, str],
    pipeline: ConstitutionalCritiquePipeline,
    config: Stage3ConstitutionalSFTConfig | None = None,
) -> tuple[list[ConstitutionalSFTTrajectory], list[str]]:
    """Build Stage 3 Constitutional Critique SFT trajectories with NFC & backtranslation gates.

    Returns `(accepted_trajectories, rejected_prompt_ids)`.
    """
    cfg = config or Stage3ConstitutionalSFTConfig()
    accepted: list[ConstitutionalSFTTrajectory] = []
    rejected_ids: list[str] = []

    for seed in seed_prompts:
        if seed.backtranslation_cosine < cfg.backtranslation_min_cosine:
            rejected_ids.append(seed.prompt_id)
            continue

        draft = draft_responses.get(seed.prompt_id, "")
        if seed.language_bcp47 == "yor_Latn":
            ok_prompt, _, _ = filter_yoruba_training_sample(
                seed.prompt, min_density=cfg.yoruba_min_diacritic_density
            )
            if not ok_prompt:
                rejected_ids.append(seed.prompt_id)
                continue

        trace = pipeline.run_critique_and_revise(
            prompt_id=seed.prompt_id,
            prompt=seed.prompt,
            draft_response=draft,
            language_bcp47=seed.language_bcp47,
            operator_constraints=seed.operator_constraints,
        )
        if not trace.all_passed:
            rejected_ids.append(seed.prompt_id)
            continue

        if seed.language_bcp47 == "yor_Latn":
            ok_final, _, _ = filter_yoruba_training_sample(
                trace.final_response, min_density=cfg.yoruba_min_diacritic_density
            )
            if not ok_final:
                rejected_ids.append(seed.prompt_id)
                continue

        accepted.append(
            ConstitutionalSFTTrajectory(
                trajectory_id=f"sft_{seed.prompt_id}_{seed.language_bcp47}",
                prompt_id=seed.prompt_id,
                language_bcp47=seed.language_bcp47,
                source_dataset=seed.source_dataset,
                prompt=seed.prompt,
                draft=draft,
                final_response=trace.final_response,
                audit_trace=trace.model_dump(mode="json"),
            )
        )

    return accepted, rejected_ids


def prepare_sft_lora_model(
    model: nn.Module,
    config: Stage3ConstitutionalSFTConfig | None = None,
) -> tuple[nn.Module, list[str]]:
    """Wrap `model` with dynamic LoRA targeting existing non-`None` linear projections.

    Uses `discover_lora_target_modules` so `attention_k_eq_v=True` (`v_proj=None`)
    and `is_kv_shared_layer=True` layers never cause invalid module injection.
    """
    cfg = config or Stage3ConstitutionalSFTConfig()
    target_modules = discover_lora_target_modules(model, full_paths=True)
    if not target_modules:
        raise ValueError("discover_lora_target_modules returned an empty module list.")

    try:
        from peft import LoraConfig, TaskType, get_peft_model  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "peft is required to wrap a model with LoRA adapters (install iwapele[gpu])."
        ) from exc

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=target_modules,
        bias="none",
    )
    peft_model = get_peft_model(model, lora_cfg)
    return peft_model, target_modules


class _TokenizedSFTDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        trajectories: Sequence[ConstitutionalSFTTrajectory],
        tokenizer: Any,
        max_seq_len: int,
    ) -> None:
        self.samples: list[dict[str, torch.Tensor]] = []
        pad_id = int(getattr(tokenizer, "pad_token_id", None) or 0)
        for item in trajectories:
            prompt_text = format_gemma4_chat_prompt(item.prompt)
            full_text = f"{prompt_text}{item.final_response}"
            prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
            full_ids = tokenizer.encode(full_text, add_special_tokens=False)[:max_seq_len]
            if len(full_ids) < 2:
                continue
            labels = list(full_ids)
            prompt_cut = min(len(prompt_ids), len(labels) - 1)
            for idx in range(prompt_cut):
                labels[idx] = -100
            self.samples.append(
                {
                    "input_ids": torch.tensor(full_ids, dtype=torch.long),
                    "attention_mask": torch.ones(len(full_ids), dtype=torch.long),
                    "labels": torch.tensor(labels, dtype=torch.long),
                    "pad_id": torch.tensor(pad_id, dtype=torch.long),
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self.samples[idx]


def _collate_sft_batch(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    max_len = max(int(x["input_ids"].shape[0]) for x in batch)
    bsz = len(batch)
    pad_id = int(batch[0]["pad_id"].item())
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)
    for row, item in enumerate(batch):
        length = int(item["input_ids"].shape[0])
        input_ids[row, :length] = item["input_ids"]
        attention_mask[row, :length] = item["attention_mask"]
        labels[row, :length] = item["labels"]
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


@dataclass(frozen=True)
class SFTTrainingSummary:
    """Summary metrics produced by Stage 3 Constitutional Critique SFT."""

    steps: int
    epochs: int
    final_loss: float
    mean_loss: float
    lora_target_count: int


def train_constitutional_sft(
    model: nn.Module,
    tokenizer: Any,
    trajectories: Sequence[ConstitutionalSFTTrajectory],
    config: Stage3ConstitutionalSFTConfig | None = None,
    *,
    apply_lora: bool = True,
    micro_batch_size: int = 2,
    max_steps: int | None = None,
) -> tuple[nn.Module, SFTTrainingSummary]:
    """Run Stage 3 Constitutional Critique SFT with AdamW + cosine LR schedule."""
    cfg = config or Stage3ConstitutionalSFTConfig()
    if not trajectories:
        raise ValueError("Cannot train Constitutional SFT on an empty trajectory list.")

    lora_targets = discover_lora_target_modules(model, full_paths=True)
    if apply_lora:
        model, lora_targets = prepare_sft_lora_model(model, cfg)

    dataset = _TokenizedSFTDataset(trajectories, tokenizer, max_seq_len=cfg.max_seq_len)
    if len(dataset) == 0:
        raise ValueError("All trajectories produced fewer than 2 tokens; cannot run SFT.")

    actual_micro_batch = min(micro_batch_size, len(dataset))
    loader = DataLoader(
        dataset,
        batch_size=actual_micro_batch,
        shuffle=True,
        collate_fn=_collate_sft_batch,
    )
    grad_accum_steps = max(1, math.ceil(cfg.effective_batch_size / actual_micro_batch))
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=cfg.learning_rate,
        betas=(cfg.beta1, cfg.beta2),
        weight_decay=cfg.weight_decay,
    )
    steps_per_epoch = max(1, math.ceil(len(loader) / grad_accum_steps))
    total_steps = max_steps if max_steps is not None else max(1, cfg.epochs * steps_per_epoch)
    warmup_steps = max(0, int(total_steps * cfg.warmup_ratio))

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    device = next(model.parameters()).device
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    model.train()
    losses: list[float] = []
    step_idx = 0
    for _epoch in range(cfg.epochs):
        all_batches = list(loader)
        for win_start in range(0, len(all_batches), grad_accum_steps):
            if max_steps is not None and step_idx >= max_steps:
                break
            window = all_batches[win_start : win_start + grad_accum_steps]
            window_len = len(window)
            optimizer.zero_grad(set_to_none=True)
            window_loss = 0.0

            for batch in window:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                out = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = out.logits
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                raw_loss = loss_fn(
                    shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1)
                )
                scaled_loss = raw_loss / float(window_len)
                scaled_loss.backward()
                window_loss += float(raw_loss.detach().item()) / float(window_len)

            optimizer.step()
            scheduler.step()
            losses.append(window_loss)
            step_idx += 1
        if max_steps is not None and step_idx >= max_steps:
            break

    summary = SFTTrainingSummary(
        steps=step_idx,
        epochs=cfg.epochs,
        final_loss=losses[-1] if losses else 0.0,
        mean_loss=sum(losses) / len(losses) if losses else 0.0,
        lora_target_count=len(lora_targets),
    )
    return model, summary


__all__ = [
    "AuditJudge",
    "CausalLMGeneratorBackend",
    "ConstitutionalCritiquePipeline",
    "GeneratorBackend",
    "RuleBasedAuditJudge",
    "SFTTrainingSummary",
    "build_constitutional_sft_dataset",
    "parse_audit_verdict_json",
    "prepare_sft_lora_model",
    "train_constitutional_sft",
]
