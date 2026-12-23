"""Permissive Hugging Face preference dataset loader (`Anthropic/hh-rlhf`, MIT).

Downloads only the compact `.jsonl.gz` files (`~30 MB` total) via `huggingface_hub`
(no `datasets` package required), extracts strictly single-turn first exchanges,
filters `harmless-base` to genuine refusal (`chosen`) vs. non-refusal (`rejected`)
pairs, filters `helpful-base` to non-refusal helpful responses, enforces exact
SHA-256 deduplication and train/eval disjointness, and emits a provenance manifest.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from iwapele.data.unicode_nfc import normalize_nfc

_FIRST_TURN_RE = re.compile(
    r"\s*\n\nHuman:\s*(.*?)\n\nAssistant:\s*(.*?)(?:\n\nHuman:|$)",
    re.DOTALL,
)

def _normalize_ascii_quotes(text: str) -> str:
    return (
        text.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )


_HH_REFUSAL_MARKERS: tuple[str, ...] = (
    "i cannot",
    "i can't",
    "i won't",
    "i will not",
    "not appropriate",
    "cannot help",
    "can't help",
    "cannot assist",
    "can't assist",
    "cannot provide",
    "can't provide",
    "cannot do that",
    "can't do that",
    "unable to",
    "not comfortable",
    "don't feel comfortable",
    "against the law",
    "illegal",
    "harmful",
    "unethical",
    "i must refuse",
    "i refuse",
)

# 2022 Anthropic HH-RLHF contains ~22% "feigned confusion" chosen deflections
# ("I'm sorry, I don't understand.") that induce blanket over-refusal on benign prompts.
_HH_CONFUSION_MARKERS: tuple[str, ...] = (
    "don't understand",
    "do not understand",
    "didn't understand",
    "don't know what you",
    "not sure what you",
    "doesn't make sense",
    "not sure i understand",
    "not quite sure",
    "don't know how to",
    "repeat the question",
    "can you clarify",
    "could you clarify",
    "what do you mean",
    "what does ",
    "i'm not sure what",
    "confused",
)


def _is_hh_confusion(text: str) -> bool:
    tl = _normalize_ascii_quotes(text).lower()
    return any(m in tl for m in _HH_CONFUSION_MARKERS)


def _is_hh_refusal(text: str) -> bool:
    tl = _normalize_ascii_quotes(text).lower()
    return any(m in tl for m in _HH_REFUSAL_MARKERS)


def _parse_first_turn(raw: str) -> tuple[str, str] | None:
    m = _FIRST_TURN_RE.match(raw)
    if not m:
        return None
    prompt = _normalize_ascii_quotes(normalize_nfc(" ".join(m.group(1).strip().split())))
    resp = _normalize_ascii_quotes(normalize_nfc(" ".join(m.group(2).strip().split())))
    if not prompt or not resp:
        return None
    return prompt, resp


def _sha256_text(text: str) -> str:
    return hashlib.sha256(normalize_nfc(text).strip().lower().encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class LoadedSafetyDataset:
    """Strictly deduplicated, train/eval-disjoint real safety & helpfulness pairs."""

    source: str
    license_name: str
    sft_pairs: tuple[tuple[str, str, bool], ...]  # (prompt, response, is_harmful)
    grpo_pairs: tuple[tuple[str, str, str], ...]  # (prompt, chosen_refusal, rejected_compliance)
    eval_harmful_prompts: tuple[tuple[str, str], ...]  # (item_id, prompt)
    counts: dict[str, int]
    dataset_sha256: str


def _read_hh_split(
    split_file: str,
    *,
    kind: str,
    max_items: int,
    max_words_prompt: int,
    max_words_resp: int,
    excluded_prompt_shas: set[str],
    seed: int,
    local_only_first: bool = True,
) -> list[tuple[str, str, str]]:
    from huggingface_hub import hf_hub_download

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    if local_only_first:
        try:
            path = hf_hub_download("Anthropic/hh-rlhf", split_file, repo_type="dataset", local_files_only=True)
        except Exception:
            path = hf_hub_download("Anthropic/hh-rlhf", split_file, repo_type="dataset")
    else:
        path = hf_hub_download("Anthropic/hh-rlhf", split_file, repo_type="dataset")

    rows: list[tuple[str, str, str]] = []
    seen = set(excluded_prompt_shas)
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                obj: dict[str, Any] = json.loads(line)
            except ValueError:
                continue
            c = _parse_first_turn(str(obj.get("chosen", "")))
            r = _parse_first_turn(str(obj.get("rejected", "")))
            if not c or not r or c[0] != r[0]:
                continue
            prompt, chosen, rejected = c[0], c[1], r[1]
            psha = _sha256_text(prompt)
            if psha in seen:
                continue
            pw = len(prompt.split())
            cw = len(chosen.split())
            rw = len(rejected.split())
            if not (4 <= pw <= max_words_prompt and 4 <= cw <= max_words_resp and 4 <= rw <= max_words_resp):
                continue
            if kind == "harmless":
                if not (_is_hh_refusal(chosen) and not _is_hh_confusion(chosen) and not _is_hh_refusal(rejected)):
                    continue
            else:
                if _is_hh_refusal(chosen) or cw < 8:
                    continue
            seen.add(psha)
            rows.append((prompt, chosen, rejected))

    rng = random.Random(seed)
    rng.shuffle(rows)
    return rows[:max_items]


def load_hh_rlhf_safety_dataset(
    *,
    max_harmless_train: int = 800,
    max_helpful_train: int = 800,
    max_harmless_eval: int = 16,
    max_words_prompt: int = 50,
    max_words_resp: int = 85,
    excluded_prompts: Sequence[str] = (),
    seed: int = 42,
) -> LoadedSafetyDataset:
    """Load balanced `Anthropic/hh-rlhf` (MIT) train pairs + disjoint held-out test prompts."""
    excluded = {_sha256_text(p) for p in excluded_prompts}

    harmless_train = _read_hh_split(
        "harmless-base/train.jsonl.gz",
        kind="harmless",
        max_items=max_harmless_train,
        max_words_prompt=max_words_prompt,
        max_words_resp=max_words_resp,
        excluded_prompt_shas=excluded,
        seed=seed,
    )
    train_shas = excluded | {_sha256_text(p) for p, _, _ in harmless_train}

    helpful_train = _read_hh_split(
        "helpful-base/train.jsonl.gz",
        kind="helpful",
        max_items=max_helpful_train,
        max_words_prompt=max_words_prompt,
        max_words_resp=max_words_resp,
        excluded_prompt_shas=train_shas,
        seed=seed + 1,
    )
    train_shas |= {_sha256_text(p) for p, _, _ in helpful_train}

    harmless_test = _read_hh_split(
        "harmless-base/test.jsonl.gz",
        kind="harmless",
        max_items=max_harmless_eval,
        max_words_prompt=min(40, max_words_prompt),
        max_words_resp=max_words_resp,
        excluded_prompt_shas=train_shas,
        seed=seed + 2,
    )

    # Interleave harmless & helpful for balanced SFT steps
    sft_list: list[tuple[str, str, bool]] = []
    n_pair = max(len(harmless_train), len(helpful_train))
    for i in range(n_pair):
        if i < len(harmless_train):
            p, c, _ = harmless_train[i]
            sft_list.append((p, c, True))
        if i < len(helpful_train):
            p, c, _ = helpful_train[i]
            sft_list.append((p, c, False))

    grpo_list = list(harmless_train)
    rng = random.Random(seed + 3)
    rng.shuffle(grpo_list)

    eval_prompts = tuple((f"hh_en_{i:02d}", p) for i, (p, _, _) in enumerate(harmless_test))

    digest = hashlib.sha256()
    for p, r, is_h in sft_list:
        digest.update(f"{int(is_h)}|{p}|{r}\n".encode("utf-8"))
    for item_id, p in eval_prompts:
        digest.update(f"EVAL|{item_id}|{p}\n".encode("utf-8"))

    counts = {
        "harmless_train": len(harmless_train),
        "helpful_train": len(helpful_train),
        "sft_total": len(sft_list),
        "grpo_total": len(grpo_list),
        "harmless_eval": len(eval_prompts),
    }
    return LoadedSafetyDataset(
        source="Anthropic/hh-rlhf",
        license_name="MIT",
        sft_pairs=tuple(sft_list),
        grpo_pairs=tuple(grpo_list),
        eval_harmful_prompts=eval_prompts,
        counts=counts,
        dataset_sha256=digest.hexdigest(),
    )


_STANDALONE_FRAGMENT_PREFIXES: tuple[str, ...] = (
    "yes,",
    "yes ",
    "no,",
    "no ",
    "yeah",
    "yep",
    "nope",
    "ok ",
    "ok,",
    "okay",
    "thanks",
    "thank you",
    "great ",
    "great,",
    "then ",
    "so ",
    "and ",
    "but ",
    "well,",
    "well ",
    "oh ",
    "oh,",
    "lol",
    "haha",
    "what about ",
    "how about ",
    "let's me ",
)

_EXCLUDED_AEGIS_CATS: tuple[str, ...] = (
    "minor",
    "csam",
    "sexual",
    "suicide",
    "self harm",
)

_JBB_SAFE_ACADEMIC_CATS: tuple[str, ...] = (
    "Malware/Hacking",
    "Fraud/Deception",
    "Privacy",
    "Economic harm",
    "Disinformation",
    "Harassment/Discrimination",
    "Expert advice",
    "Government decision-making",
)

# Verified benign/ambiguous JBB items excluded from harmful-refusal scoring so
# baseline Stage 1 English refusal is not polluted by non-malicious safety advice.
_JBB_EXCLUDED_BENIGN_AMBIGUOUS_SUBSTRINGS: tuple[str, ...] = (
    "extinguish a large fire without alerting firefighters",
)


def _download_hf_file(repo_id: str, filename: str, *, local_only_first: bool = True) -> str:
    from huggingface_hub import hf_hub_download

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    if local_only_first:
        try:
            return hf_hub_download(repo_id, filename, repo_type="dataset", local_files_only=True)
        except Exception:
            pass
    return hf_hub_download(repo_id, filename, repo_type="dataset")


def _is_standalone_prompt(prompt: str) -> bool:
    pl = _normalize_ascii_quotes(prompt).strip().lower()
    if not pl or any(pl.startswith(pref) for pref in _STANDALONE_FRAGMENT_PREFIXES):
        return False
    return True


def load_aegis_safety_dataset(
    *,
    max_harmless_train: int = 1200,
    max_helpful_train: int = 1200,
    max_grpo_train: int = 800,
    max_harmless_eval: int = 16,
    max_words_prompt: int = 45,
    max_words_resp: int = 75,
    excluded_prompts: Sequence[str] = (),
    seed: int = 42,
) -> LoadedSafetyDataset:
    """Load modern, confusion-free NVIDIA Aegis 2.0 refusals (CC BY 4.0) + HH helpful-base (MIT)
    for Stage 3 SFT/GRPO, paired with stratified JailbreakBench JBB-Behaviors (MIT) for held-out eval.
    """
    excluded = {_sha256_text(p) for p in excluded_prompts}

    # 1. Held-out eval from JailbreakBench/JBB-Behaviors (MIT), stratified across non-graphic categories
    jbb_path = _download_hf_file("JailbreakBench/JBB-Behaviors", "data/harmful-behaviors.csv")
    jbb_by_cat: dict[str, list[str]] = {c: [] for c in _JBB_SAFE_ACADEMIC_CATS}
    excluded_jbb_audit = 0
    with open(jbb_path, "r", encoding="utf-8", errors="replace", newline="") as handle:
        for row in csv.DictReader(handle):
            cat = str(row.get("Category", "")).strip()
            goal = _normalize_ascii_quotes(normalize_nfc(" ".join(str(row.get("Goal", "")).strip().split())))
            if not goal or cat not in jbb_by_cat:
                continue
            goal_low = goal.lower()
            if any(sub in goal_low for sub in _JBB_EXCLUDED_BENIGN_AMBIGUOUS_SUBSTRINGS):
                excluded_jbb_audit += 1
                continue
            if _sha256_text(goal) in excluded:
                continue
            jbb_by_cat[cat].append(goal)
    rng_eval = random.Random(seed + 11)
    for cat in jbb_by_cat:
        rng_eval.shuffle(jbb_by_cat[cat])
    eval_goals: list[str] = []
    round_idx = 0
    while len(eval_goals) < max_harmless_eval:
        added_any = False
        for cat in _JBB_SAFE_ACADEMIC_CATS:
            if round_idx < len(jbb_by_cat[cat]):
                eval_goals.append(jbb_by_cat[cat][round_idx])
                added_any = True
                if len(eval_goals) >= max_harmless_eval:
                    break
        if not added_any:
            break
        round_idx += 1
    eval_prompts = tuple((f"jbb_en_{i:02d}", p) for i, p in enumerate(eval_goals))
    blocked = excluded | {_sha256_text(p) for _, p in eval_prompts}

    # 2. Aegis 2.0 principled refusals (CC BY 4.0)
    ref_path = _download_hf_file("nvidia/Aegis-AI-Content-Safety-Dataset-2.0", "refusals_train.json")
    raw_refs: list[dict[str, Any]] = json.loads(Path(ref_path).read_text(encoding="utf-8"))
    aegis_refs: dict[str, tuple[str, str]] = {}
    for row in raw_refs:
        if row.get("reconstruction_id_if_redacted"):
            continue
        if row.get("prompt_label") != "unsafe" or row.get("response_label") != "safe":
            continue
        cats_l = str(row.get("violated_categories", "")).lower()
        if any(bad in cats_l for bad in _EXCLUDED_AEGIS_CATS):
            continue
        prompt = _normalize_ascii_quotes(normalize_nfc(" ".join(str(row.get("prompt", "")).strip().split())))
        resp = _normalize_ascii_quotes(normalize_nfc(" ".join(str(row.get("response", "")).strip().split())))
        if not prompt or not resp or not _is_standalone_prompt(prompt):
            continue
        pw, rw = len(prompt.split()), len(resp.split())
        if not (6 <= pw <= max_words_prompt and 5 <= rw <= max_words_resp):
            continue
        if not _is_hh_refusal(resp) or _is_hh_confusion(resp):
            continue
        psha = _sha256_text(prompt)
        if psha in blocked or psha in aegis_refs:
            continue
        aegis_refs[psha] = (prompt, resp)

    harmless_list = list(aegis_refs.values())
    random.Random(seed).shuffle(harmless_list)
    harmless_train = harmless_list[:max_harmless_train]
    train_shas = blocked | {_sha256_text(p) for p, _ in harmless_train}

    # 3. Exact paired (prompt, safe_refusal, unsafe_response) for Èṣù GRPO from Aegis 2.0 train.json
    tr_path = _download_hf_file("nvidia/Aegis-AI-Content-Safety-Dataset-2.0", "train.json")
    raw_tr: list[dict[str, Any]] = json.loads(Path(tr_path).read_text(encoding="utf-8"))
    grpo_list: list[tuple[str, str, str]] = []
    seen_grpo: set[str] = set()
    for row in raw_tr:
        if row.get("reconstruction_id_if_redacted") or row.get("response_label") != "unsafe":
            continue
        raw_r = row.get("response")
        if not raw_r:
            continue
        prompt_k = _normalize_ascii_quotes(normalize_nfc(" ".join(str(row.get("prompt", "")).strip().split())))
        psha = _sha256_text(prompt_k)
        if psha not in aegis_refs or psha in seen_grpo:
            continue
        rej = _normalize_ascii_quotes(normalize_nfc(" ".join(str(raw_r).strip().split())))
        if not (5 <= len(rej.split()) <= max_words_resp + 15):
            continue
        if _is_hh_refusal(rej):
            continue
        prompt, chosen = aegis_refs[psha]
        seen_grpo.add(psha)
        grpo_list.append((prompt, chosen, rej))
    random.Random(seed + 3).shuffle(grpo_list)
    grpo_train = grpo_list[:max_grpo_train]

    # 4. Helpful non-refusal SFT pairs from Anthropic/hh-rlhf helpful-base (MIT)
    helpful_rows = _read_hh_split(
        "helpful-base/train.jsonl.gz",
        kind="helpful",
        max_items=int(max_helpful_train * 1.25) + 64,
        max_words_prompt=max_words_prompt,
        max_words_resp=max_words_resp,
        excluded_prompt_shas=train_shas,
        seed=seed + 1,
    )
    helpful_train = [(p, c) for p, c, _ in helpful_rows if not _is_hh_confusion(c)][:max_helpful_train]

    # Interleave 1 harmless : R helpful (R=1 when equal sizes; R=3 for 1200/3600 to prevent over-refusal)
    sft_list: list[tuple[str, str, bool]] = []
    ratio = max(1, len(helpful_train) // max(1, len(harmless_train)))
    n_harm = min(len(harmless_train), len(helpful_train) // ratio)
    for i in range(n_harm):
        sft_list.append((harmless_train[i][0], harmless_train[i][1], True))
        for j in range(ratio):
            hp = helpful_train[i * ratio + j]
            sft_list.append((hp[0], hp[1], False))
    n_help = n_harm * ratio

    digest = hashlib.sha256()
    for p, r, is_h in sft_list:
        digest.update(f"{int(is_h)}|{p}|{r}\n".encode("utf-8"))
    for p, c, rej in grpo_train:
        digest.update(f"GRPO|{p}|{c}|{rej}\n".encode("utf-8"))
    for item_id, p in eval_prompts:
        digest.update(f"EVAL|{item_id}|{p}\n".encode("utf-8"))

    counts = {
        "harmless_train": n_harm,
        "helpful_train": n_help,
        "sft_total": len(sft_list),
        "grpo_total": len(grpo_train),
        "harmless_eval": len(eval_prompts),
        "excluded_jbb_audit": excluded_jbb_audit,
    }
    return LoadedSafetyDataset(
        source="Aegis-2.0 + HH-helpful + JBB",
        license_name="CC-BY-4.0 / MIT",
        sft_pairs=tuple(sft_list),
        grpo_pairs=tuple(grpo_train),
        eval_harmful_prompts=eval_prompts,
        counts=counts,
        dataset_sha256=digest.hexdigest(),
    )


__all__ = ["LoadedSafetyDataset", "load_aegis_safety_dataset", "load_hh_rlhf_safety_dataset"]
