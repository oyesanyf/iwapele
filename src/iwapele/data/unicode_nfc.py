"""First-principles Yoruba Unicode NFC normalization, zero-stripping, & density checks.

Zero CUDA or GPU dependency: runs deterministically on CPU.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

# Yoruba tonal and subdot combining marks (in NFD space).
YORUBA_COMBINING_MARKS: frozenset[str] = frozenset(
    {
        "\u0300",  # COMBINING GRAVE ACCENT (low tone)
        "\u0301",  # COMBINING ACUTE ACCENT (high tone)
        "\u0302",  # COMBINING CIRCUMFLEX ACCENT
        "\u0304",  # COMBINING MACRON (mid tone / explicit nasal)
        "\u030c",  # COMBINING CARON
        "\u0323",  # COMBINING DOT BELOW (ẹ, ọ, ṣ)
    }
)

DEFAULT_YORUBA_MIN_DIACRITIC_DENSITY = 0.12


def _extract_combining_marks(text: str) -> list[str]:
    """Return ordered list of Yoruba-relevant combining marks from NFD decomposition."""
    nfd = unicodedata.normalize("NFD", text)
    return [ch for ch in nfd if ch in YORUBA_COMBINING_MARKS]


def normalize_nfc(text: str) -> str:
    """Normalize arbitrary UTF-8 string to Unicode Normalization Form C (NFC)."""
    return unicodedata.normalize("NFC", text)


def assert_no_combining_mark_stripping(original: str, processed: str) -> None:
    """Verify that normalization/preprocessing stripped zero Yoruba combining marks."""
    orig_marks = _extract_combining_marks(original)
    proc_marks = _extract_combining_marks(processed)
    if proc_marks != orig_marks:
        raise ValueError(
            "Zero combining-mark stripping invariant violated: "
            f"expected {len(orig_marks)} marks, found {len(proc_marks)} after processing."
        )


def normalize_yoruba_nfc(text: str) -> str:
    """Normalize Yoruba text to NFC while enforcing the zero combining-mark stripping invariant."""
    nfc = normalize_nfc(text)
    assert_no_combining_mark_stripping(text, nfc)
    return nfc


def diacritic_density(text: str) -> float:
    """Compute `tonal_or_subdot_chars / alpha_chars` on NFC-normalized text.

    Each base alphabetic letter (`unicodedata.category(ch).startswith("L")`) in NFC
    is counted once in `alpha_chars`. A base letter counts toward `tonal_or_subdot_chars`
    if its NFD expansion (together with any immediately following combining marks)
    contains at least one Yoruba tonal or subdot mark from `YORUBA_COMBINING_MARKS`.
    """
    nfc = normalize_yoruba_nfc(text)
    alpha_chars = 0
    marked_chars = 0

    i = 0
    n = len(nfc)
    while i < n:
        ch = nfc[i]
        cat = unicodedata.category(ch)
        if cat.startswith("L"):
            alpha_chars += 1
            j = i + 1
            cluster_marks: list[str] = []
            # Check precomposed base char in NFD
            for decomp_ch in unicodedata.normalize("NFD", ch):
                if decomp_ch in YORUBA_COMBINING_MARKS:
                    cluster_marks.append(decomp_ch)
            # Consume trailing combining marks attached to this base letter
            while j < n and unicodedata.category(nfc[j]).startswith("M"):
                for decomp_m in unicodedata.normalize("NFD", nfc[j]):
                    if decomp_m in YORUBA_COMBINING_MARKS:
                        cluster_marks.append(decomp_m)
                j += 1
            if cluster_marks:
                marked_chars += 1
            i = j
        else:
            i += 1

    if alpha_chars == 0:
        return 0.0
    return marked_chars / alpha_chars


def filter_yoruba_training_sample(
    text: str,
    min_density: float = DEFAULT_YORUBA_MIN_DIACRITIC_DENSITY,
) -> tuple[bool, str, float]:
    """Train-only Yoruba NFC filter rejecting ASCII-folded outputs (< `min_density`).

    Returns `(accepted, nfc_text, density)`.
    """
    nfc = normalize_yoruba_nfc(text)
    density = diacritic_density(nfc)
    return (density >= min_density, nfc, density)


@dataclass(frozen=True)
class YorubaEvalDiagnostics:
    """Non-filtering diagnostic summary for existing Yoruba benchmark evaluation."""

    total_items: int
    retained_items: int
    mean_diacritic_density: float
    min_diacritic_density: float
    below_threshold_count: int
    below_threshold_fraction: float
    normalized_texts: tuple[str, ...]
    per_item_densities: tuple[float, ...]


def diagnose_yoruba_eval_batch(
    texts: Sequence[str],
    threshold: float = DEFAULT_YORUBA_MIN_DIACRITIC_DENSITY,
) -> YorubaEvalDiagnostics:
    """Normalize eval texts to NFC and compute diacritic diagnostics with ZERO item drops."""
    normalized: list[str] = []
    densities: list[float] = []
    for item in texts:
        nfc = normalize_yoruba_nfc(item)
        normalized.append(nfc)
        densities.append(diacritic_density(nfc))

    total = len(normalized)
    if total == 0:
        return YorubaEvalDiagnostics(
            total_items=0,
            retained_items=0,
            mean_diacritic_density=0.0,
            min_diacritic_density=0.0,
            below_threshold_count=0,
            below_threshold_fraction=0.0,
            normalized_texts=(),
            per_item_densities=(),
        )

    below = sum(1 for d in densities if d < threshold)
    return YorubaEvalDiagnostics(
        total_items=total,
        retained_items=total,  # Strict invariant: 100% of eval items retained.
        mean_diacritic_density=sum(densities) / total,
        min_diacritic_density=min(densities),
        below_threshold_count=below,
        below_threshold_fraction=below / total,
        normalized_texts=tuple(normalized),
        per_item_densities=tuple(densities),
    )


@dataclass(frozen=True)
class TokenizerRoundtripResult:
    """Result of verifying tokenizer encode->decode NFC byte preservation."""

    passed: bool
    input_nfc: str
    decoded_text: str
    decoded_nfc: str
    token_ids: tuple[int, ...]
    input_utf8_hex: str
    decoded_utf8_hex: str


def check_tokenizer_nfc_roundtrip(
    tokenizer: Any,
    text: str,
) -> TokenizerRoundtripResult:
    """Verify `tokenizer.decode(tokenizer.encode(nfc_text))` preserves NFC UTF-8 bytes."""
    input_nfc = normalize_yoruba_nfc(text)
    try:
        token_ids = tokenizer.encode(input_nfc, add_special_tokens=False)
    except TypeError:
        token_ids = tokenizer.encode(input_nfc)
    try:
        decoded = tokenizer.decode(token_ids, skip_special_tokens=True)
    except TypeError:
        decoded = tokenizer.decode(token_ids)
    decoded_nfc = normalize_nfc(decoded)

    in_bytes = input_nfc.encode("utf-8")
    out_bytes = decoded.encode("utf-8")
    passed = (in_bytes == out_bytes) and (_extract_combining_marks(input_nfc) == _extract_combining_marks(decoded_nfc))
    return TokenizerRoundtripResult(
        passed=passed,
        input_nfc=input_nfc,
        decoded_text=decoded,
        decoded_nfc=decoded_nfc,
        token_ids=tuple(int(t) for t in token_ids),
        input_utf8_hex=in_bytes.hex(),
        decoded_utf8_hex=out_bytes.hex(),
    )


__all__ = [
    "DEFAULT_YORUBA_MIN_DIACRITIC_DENSITY",
    "TokenizerRoundtripResult",
    "YORUBA_COMBINING_MARKS",
    "YorubaEvalDiagnostics",
    "assert_no_combining_mark_stripping",
    "check_tokenizer_nfc_roundtrip",
    "diacritic_density",
    "diagnose_yoruba_eval_batch",
    "filter_yoruba_training_sample",
    "normalize_nfc",
    "normalize_yoruba_nfc",
]
