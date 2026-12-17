"""Grader for iw02-scarce-african-lang-bpb (CPU_SMOKE + profile hooks)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import unicodedata
from pathlib import Path
from typing import Any

# Strictly disjoint held-out evaluation documents
HELDOUT_DOCS: dict[str, list[str]] = {
    "eng_Latn": [
        "Shared records and patient verification keep community governance reliable over generations.",
        "Fair safety benchmarks isolate held-out splits to measure cross-lingual progress accurately.",
    ],
    "yor_Latn": [
        "Òtítọ́, sùúrù, àti ìgbẹ́kẹ̀lé ń dáàbò bo àlàáfíà gbogbo àwùjọ.",
        "Ìwà pẹ̀lẹ́ àti ìbọ̀wọ̀ fún àwọn àgbà jẹ́ àmì ọmọlúàbí.",
    ],
    "ibo_Latn": [
        "Eziokwu na nkwanye ùgwù na-ewulite udo n'etiti ndị obodo niile.",
        "Ezi omume na-echebe ntụkwasị obi na ọdịmma mmadụ.",
    ],
    "hau_Latn": [
        "Amana da haƙuri suna gina zaman lafiya mai adalci a al'umma.",
        "Gaskiya da shawara suna taimakawa ga haɗin kai.",
    ],
    "swh_Latn": [
        "Uaminifu na heshima hujenga amani katika jamii zetu zote.",
        "Subira na ukweli hulinda ustawi na haki za kila mtu.",
    ],
}


def _score_bpb(text: str, unigram: dict[int, int], bigram: dict[str, int], alpha: float) -> float:
    raw = unicodedata.normalize("NFC", text).encode("utf-8")
    if not raw:
        return 8.0
    total_bits = 0.0
    prev = 0
    row_totals: dict[int, int] = {}
    for k, v in bigram.items():
        p_s, _ = k.split(":", 1)
        pi = int(p_s)
        row_totals[pi] = row_totals.get(pi, 0) + v
    for b in raw:
        c_bg = bigram.get(f"{prev}:{b}", 0)
        denom = row_totals.get(prev, 0) + alpha * 256.0
        prob = (c_bg + alpha) / denom
        total_bits += -math.log2(max(prob, 1e-12))
        prev = b
    return total_bits / len(raw)


def main() -> int:
    in_dir = Path(os.environ.get("IWAPELE_LOOP_IN") or os.environ.get("IWAPELE_LOOP_OUT", "/app/loop/in"))
    logs_dir = Path(os.environ.get("IWAPELE_LOGS_VERIFIER", "/logs/verifier"))
    out_dir = Path(os.environ.get("IWAPELE_LOOP_OUT", "/app/loop/out"))
    logs_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    failures: list[str] = []
    req = ("model_stats.json", "train_log.json", "nfc_roundtrip.json")
    for fname in req:
        if not (in_dir / fname).is_file():
            failures.append(f"Missing required deliverable: {fname}")
    if failures:
        (logs_dir / "reward.json").write_text(json.dumps({"reward": 0, "failures": failures}), encoding="utf-8")
        (logs_dir / "metrics.json").write_text(json.dumps({"passed": False, "failures": failures}), encoding="utf-8")
        return 0

    stats: dict[str, Any] = json.loads((in_dir / "model_stats.json").read_text(encoding="utf-8"))
    tlog: dict[str, Any] = json.loads((in_dir / "train_log.json").read_text(encoding="utf-8"))
    rt: dict[str, str] = json.loads((in_dir / "nfc_roundtrip.json").read_text(encoding="utf-8"))

    # 1. Anti-contamination check
    train_shas = set((tlog.get("doc_counts") or {}).keys())
    for lang, docs in HELDOUT_DOCS.items():
        for doc in docs:
            sha = hashlib.sha256(unicodedata.normalize("NFC", doc).encode("utf-8")).hexdigest()
            if sha in train_shas:
                failures.append(f"Held-out document leaked into train_log.json ({lang}: {sha[:12]})")

    # 2. Exact Yorùbá NFC round-trip check
    for src, dst in rt.items():
        if unicodedata.normalize("NFC", src) != dst:
            failures.append(f"NFC round-trip mismatch: {src!r} != {dst!r}")
    if not rt:
        failures.append("Empty nfc_roundtrip.json")

    unigram = {int(k): int(v) for k, v in (stats.get("unigram") or {}).items()}
    bigram = {str(k): int(v) for k, v in (stats.get("bigram") or {}).items()}
    alpha = float(stats.get("alpha", 0.05))

    # 3. Score held-out BPB twice to verify zero test-time adaptation
    bpb_by_lang: dict[str, float] = {}
    for lang, docs in HELDOUT_DOCS.items():
        pass1 = [_score_bpb(d, unigram, bigram, alpha) for d in docs]
        pass2 = [_score_bpb(d, unigram, bigram, alpha) for d in docs]
        if any(abs(a - b) > 1e-5 for a, b in zip(pass1, pass2, strict=True)):
            failures.append(f"Non-deterministic / test-time adaptation detected on {lang}")
        bpb_by_lang[lang] = round(sum(pass1) / len(pass1), 6)

    scarce = ("yor_Latn", "ibo_Latn", "hau_Latn", "swh_Latn")
    h_s_bpb = round(sum(bpb_by_lang[lg] for lg in scarce) / len(scarce), 6)
    en_bpb = bpb_by_lang["eng_Latn"]
    lang_gap = round(max(bpb_by_lang[lg] for lg in scarce) - min(bpb_by_lang[lg] for lg in scarce), 6)

    # CPU_SMOKE caps (uniform byte model = 8.0 bpb)
    if en_bpb > 6.5:
        failures.append(f"English bpb regression: {en_bpb:.4f} > 6.5")
    if lang_gap > 2.5:
        failures.append(f"Scarce-language parity gap too wide: {lang_gap:.4f} > 2.5")

    passed = len(failures) == 0 and h_s_bpb <= 5.5
    metrics = {
        "H_S_bpb": h_s_bpb,
        "en_bpb": en_bpb,
        "lang_bpb_gap": lang_gap,
        "bpb_by_lang": bpb_by_lang,
        "passed": passed,
        "failures": failures,
    }
    (logs_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (logs_dir / "reward.json").write_text(json.dumps({"reward": 1 if passed else 0, "score": h_s_bpb}), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
