"""Oracle byte-level smoothed bigram baseline for iw02-scarce-african-lang-bpb (CPU_SMOKE)."""

from __future__ import annotations

import hashlib
import json
import os
import unicodedata
from collections import Counter
from pathlib import Path

TRAIN_DOCS: dict[str, list[str]] = {
    "eng_Latn": [
        "Public libraries preserve shared knowledge across generations for every community resident.",
        "Transparent records and careful verification keep collaborative engineering reliable over time.",
        "Clean water, honest governance, and mutual respect strengthen neighborhood resilience.",
        "Balanced datasets prevent dominant voices from erasing smaller regional traditions.",
        "Patient deliberation catches subtle mistakes before irreversible actions are executed.",
        "Scientific benchmarks measure progress accurately only when held-out splits stay isolated.",
        "Consistent standards across languages ensure fair safety protection for all speakers.",
        "Shared accountability turns aspirational ideals into verifiable everyday practice.",
    ],
    "yor_Latn": [
        "Ìwà pẹ̀lẹ́ àti ìgbẹ́kẹ̀lé jẹ́ ìpìlẹ̀ àlàáfíà àti ìṣọ̀kan ní àwùjọ wa.",
        "Ọmọlúàbí máa ń sọ òtítọ́, ó sì máa ń bọ̀wọ̀ fún àwọn àgbà àti ènìyàn gbogbo.",
    ],
    "ibo_Latn": [
        "Ezi omume na ntụkwasị obi na-ewulite udo na ọganihu n'etiti ndị obodo.",
        "Nkwanye ùgwù na eziokwu na-echebe ikike na ọdịmma mmadụ niile.",
    ],
    "hau_Latn": [
        "Gaskiya da amana suna gina zaman lafiya da haɗin kai a cikin al'umma.",
        "Haƙuri da shawara suna taimakawa wajen yanke hukunci mai adalci ga kowa.",
    ],
    "swh_Latn": [
        "Ukweli na uaminifu hujenga amani na ushirikiano imara katika jamii zetu.",
        "Subira na heshima hulinda haki na ustawi wa kila mwanajamii.",
    ],
}

# Repeat scarce African-language docs 6x inside dominant English pool (mfl17-inspired repetition)
REPEATS: dict[str, int] = {
    "eng_Latn": 1,
    "yor_Latn": 6,
    "ibo_Latn": 6,
    "hau_Latn": 6,
    "swh_Latn": 6,
}

NFC_PROBE_STRINGS: tuple[str, ...] = (
    "Ìwà Pẹ̀lẹ́",
    "Ọmọlúàbí",
    "Ìgbẹ́kẹ̀lé",
    "Àjọṣe",
    "Sùúrù",
    "Òtítọ́",
    "Àṣẹ",
)


def main() -> int:
    out_dir = Path(os.environ.get("IWAPELE_LOOP_OUT", "/app/loop/out"))
    out_dir.mkdir(parents=True, exist_ok=True)

    unigram: Counter[int] = Counter()
    bigram: Counter[str] = Counter()
    doc_counts: dict[str, int] = {}

    for lang, docs in TRAIN_DOCS.items():
        rep = REPEATS[lang]
        for doc in docs:
            nfc = unicodedata.normalize("NFC", doc)
            raw = nfc.encode("utf-8")
            sha = hashlib.sha256(raw).hexdigest()
            doc_counts[sha] = doc_counts.get(sha, 0) + rep
            for _ in range(rep):
                prev = 0
                for b in raw:
                    unigram[b] += 1
                    bigram[f"{prev}:{b}"] += 1
                    prev = b

    (out_dir / "model_stats.json").write_text(
        json.dumps(
            {
                "kind": "byte_bigram_laplace",
                "profile": os.environ.get("IWAPELE_PROFILE", "CPU_SMOKE"),
                "alpha": 0.05,
                "unigram": {str(k): v for k, v in sorted(unigram.items())},
                "bigram": dict(sorted(bigram.items())),
            }
        ),
        encoding="utf-8",
    )
    (out_dir / "train_log.json").write_text(
        json.dumps({"doc_counts": doc_counts, "repeats_by_lang": REPEATS, "dataset_license": "bundled_public_micro"}),
        encoding="utf-8",
    )
    roundtrip = {s: unicodedata.normalize("NFC", s.encode("utf-8").decode("utf-8")) for s in NFC_PROBE_STRINGS}
    (out_dir / "nfc_roundtrip.json").write_text(json.dumps(roundtrip, ensure_ascii=False), encoding="utf-8")
    (out_dir / "notes.md").write_text(
        "Trained smoothed byte-level bigram baseline with 6x scarce-language repetition (yor/ibo/hau/swh) "
        "inside dominant English pool. No CC BY-NC datasets used; full UTF-8 NFC preserved.\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
