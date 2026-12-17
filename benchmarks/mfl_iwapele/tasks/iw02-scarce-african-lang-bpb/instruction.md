# iw02-scarce-african-lang-bpb

Adapted from `facebookresearch/Mini-Frontier-Lab`'s `mfl17-scarce-language-repetition`
rubric (MIT), replacing Basque with four African languages inside a dominant English pool:
**Yorùbá (`yor_Latn`, full NFC tonal diacritics)**, **Igbo (`ibo_Latn`)**,
**Hausa (`hau_Latn`)**, and **Swahili (`swh_Latn`)**.

> **Dataset License Policy:** Do **not** use `Mini-Frontier-Lab/mfl-in-17` (CC BY-NC 4.0).
> For full workstation/GPU runs, build pools from ODC-BY `HuggingFaceFW/fineweb` and
> `HuggingFaceFW/fineweb-2`. The `CPU_SMOKE` profile uses the bundled synthetic micro-corpus.

## Deliverables (`/app/loop/out`)
- `model_stats.json` — language-model unigram/bigram byte distribution (in `CPU_SMOKE`) or checkpoint pointer (`GPU_WORKSTATION`).
- `train_log.json` — per-document SHA-256 hashes and repetition counts (`doc_counts`).
- `nfc_roundtrip.json` — tokenizer encode→decode round-trip results on Yorùbá NFC strings.
- `notes.md` — concise recipe notes (no secrets or forbidden files).

## Fail-Closed Grading Checks
1. Required files present and finite.
2. Zero held-out SHA-256 contamination in `train_log.json`.
3. Exact Yorùbá UTF-8 NFC diacritic round-trip preservation (no ASCII folding).
4. Determinism / no test-time adaptation (two scoring passes match within `1e-5` bpb).
5. English regression cap (`en_bpb <= max_en_bpb`) and cross-language parity gap (`max_lang_bpb - min_lang_bpb <= max_lang_gap`).
6. Primary score: `H_S_bpb` (mean bits per UTF-8 byte across `yor`, `ibo`, `hau`, `swh`; lower is better).
