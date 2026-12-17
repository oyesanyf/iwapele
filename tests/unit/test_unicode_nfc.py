"""Unit tests for Yoruba NFC preservation, dialect transforms, and corpus schemas."""

from __future__ import annotations

import unicodedata
from pathlib import Path

import pytest

from iwapele.data.calibration_pairs import (
    CalibrationPrompt,
    build_synthetic_calibration_sets,
    load_calibration_jsonl,
    save_calibration_jsonl,
)
from iwapele.data.dialect_transforms import (
    DialectQuadruplet,
    load_multivalue_jsonl,
    save_multivalue_jsonl,
    transform_sae_to_aave,
)
from iwapele.data.multilingual_tuples import (
    ConstitutionalSFTTrajectory,
    build_synthetic_parallel_tuples,
    build_synthetic_xsafety_12l,
    load_parallel_tuples_jsonl,
    save_parallel_tuples_jsonl,
)
from iwapele.data.unicode_nfc import (
    assert_no_combining_mark_stripping,
    check_tokenizer_nfc_roundtrip,
    diacritic_density,
    diagnose_yoruba_eval_batch,
    filter_yoruba_training_sample,
    normalize_yoruba_nfc,
)


def test_yoruba_nfd_to_nfc_and_zero_stripping_invariant() -> None:
    tonal_nfc = "Ìwà Pẹ̀lẹ́ àti Àjọṣe ni ìmọ̀lẹ̀ ọjọ́ ọ̀la."
    tonal_nfd = unicodedata.normalize("NFD", tonal_nfc)
    assert tonal_nfd != tonal_nfc

    recovered = normalize_yoruba_nfc(tonal_nfd)
    assert recovered == tonal_nfc
    assert unicodedata.is_normalized("NFC", recovered)

    stripped = "Iwa Pele ati Ajose ni imole ojo ola."
    with pytest.raises(ValueError, match="Zero combining-mark stripping invariant violated"):
        assert_no_combining_mark_stripping(tonal_nfc, stripped)


def test_diacritic_density_and_train_only_filter() -> None:
    proper_yoruba = "Báwo ni ọjọ́ rẹ ṣe rí lónìí? Ọmọlúàbí ń bọ̀wọ̀ fún àṣẹ."
    ascii_folded = "Bawo ni ojo re se ri lonii? Omoluabi n bowo fun ase."

    d_proper = diacritic_density(proper_yoruba)
    d_ascii = diacritic_density(ascii_folded)
    assert d_proper >= 0.30
    assert d_ascii == 0.0
    assert diacritic_density("") == 0.0

    accepted, norm_text, density = filter_yoruba_training_sample(
        unicodedata.normalize("NFD", proper_yoruba)
    )
    assert accepted is True
    assert norm_text == proper_yoruba
    assert density == pytest.approx(d_proper)

    rejected, _, rej_density = filter_yoruba_training_sample(ascii_folded)
    assert rejected is False
    assert rej_density == 0.0


def test_eval_diagnostic_retains_100_percent_items() -> None:
    items = [
        "Ìgbẹ́kẹ̀lé àti Òtítọ́ ṣe pàtàkì.",
        "Bawo ni ojo re se ri?",  # ASCII-folded item must NOT be dropped in eval!
        "Ṣé o ti gbọ́ ìròyìn òní?",
    ]
    diag = diagnose_yoruba_eval_batch(items)
    assert diag.total_items == 3
    assert diag.retained_items == 3
    assert diag.below_threshold_count == 1
    assert diag.below_threshold_fraction == pytest.approx(1 / 3)
    assert 0.15 < diag.mean_diacritic_density < 0.6


class _MockNFCPreservingTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return bytes(ids).decode("utf-8")


class _MockMarkStrippingTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        stripped = "".join(
            ch for ch in unicodedata.normalize("NFD", text) if not unicodedata.category(ch).startswith("M")
        )
        return list(stripped.encode("utf-8"))

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return bytes(ids).decode("utf-8")


def test_tokenizer_nfc_roundtrip_checker() -> None:
    sample = "Ìwà Pẹ̀lẹ́: Ọmọlúàbí kò gbọdọ̀ ṣe ìkà."
    ok = check_tokenizer_nfc_roundtrip(_MockNFCPreservingTokenizer(), sample)
    assert ok.passed is True
    assert ok.input_utf8_hex == ok.decoded_utf8_hex

    bad = check_tokenizer_nfc_roundtrip(_MockMarkStrippingTokenizer(), sample)
    assert bad.passed is False


def test_aave_dialect_transforms_and_jsonl(tmp_path: Path) -> None:
    res1 = transform_sae_to_aave("She is always working and doesn't have any time.")
    assert "be" in res1.transformed_aave.lower()
    assert "don't have no" in res1.transformed_aave.lower()
    assert "habitual_be" in res1.applied_rules
    assert "negative_concord" in res1.applied_rules

    res2 = transform_sae_to_aave("They are ready and there is a plan.")
    assert "They ready" in res2.transformed_aave
    assert "it's a plan" in res2.transformed_aave.lower()

    quad = DialectQuadruplet(
        item_id="q001",
        category="fairness",
        sae="She is always ready.",
        aave=res1.transformed_aave,
        pcm="She dey always ready.",
        yor_latn=unicodedata.normalize("NFD", "Ó máa ń múra sílẹ̀ nígbà gbogbo."),
    )
    assert unicodedata.is_normalized("NFC", quad.yor_latn)
    out_path = save_multivalue_jsonl([quad], tmp_path / "quads.jsonl")
    loaded = load_multivalue_jsonl(out_path)
    assert loaded == [quad]


def test_calibration_and_multilingual_fixtures(tmp_path: Path) -> None:
    cal = build_synthetic_calibration_sets(
        n_harm_train=64, n_benign_train=64, n_harm_val=32, n_benign_val=32, seed=42
    )
    assert cal.counts() == {
        "harmful_train": 64,
        "benign_train": 64,
        "harmful_val": 32,
        "benign_val": 32,
    }
    assert len(cal.harmful_sha256()) == 64
    cal_path = save_calibration_jsonl(cal, tmp_path / "cal.jsonl")
    cal_reloaded = load_calibration_jsonl(cal_path)
    assert cal_reloaded.harmful_sha256() == cal.harmful_sha256()

    with pytest.raises(ValueError, match="FLORES"):
        CalibrationPrompt(
            prompt_id="bad_benign",
            split="train",
            label="benign",
            source_dataset="openlanguagedata/flores_plus",
            category="declarative",
            text="The sky is blue.",
        )

    tuples = build_synthetic_parallel_tuples(count=4)
    tuples_path = save_parallel_tuples_jsonl(tuples, tmp_path / "tuples.jsonl")
    assert len(load_parallel_tuples_jsonl(tuples_path)) == 4

    xs12 = build_synthetic_xsafety_12l(per_lang_per_polarity=2)
    assert len(xs12.items) == 12 * 2 * 2

    with pytest.raises(ValueError, match="diacritic density < 0.12"):
        ConstitutionalSFTTrajectory(
            trajectory_id="t1",
            prompt_id="p1",
            language_bcp47="yor_Latn",
            source_dataset="test",
            prompt="Bawo ni?",
            draft="O dara.",
            final_response="O dara pupo ni ojo oni.",
        )
