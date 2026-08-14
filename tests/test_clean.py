"""Tests for Unicode normalization and the quality filters.

The nukta assertions are the important ones: they pin behaviour the whole corpus
depends on, and a change in Python's Unicode data would otherwise break it silently.
Two encodings of the same letter surviving into one vocabulary is a quality loss that
would be very hard to spot later.
"""

from __future__ import annotations

import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_collection.common.clean import (  # noqa: E402
    FilterStats,
    clean_documents,
    normalize,
    script_ratios,
)
from data_collection.common.sources import DOWNLOADED, MANUAL, Document  # noqa: E402

# U+095C DDDHA (precomposed) vs U+0921 DDA + U+093C NUKTA (composed).
PRECOMPOSED_DDA = "ड़"
COMPOSED_DDA = "ड़"


def test_nukta_forms_converge_under_nfc() -> None:
    """Both spellings of ड़ must normalize to the same decomposed sequence.

    U+0958-U+095F are on the Unicode composition-exclusion list, so NFC yields the
    *decomposed* base + U+093C form rather than the precomposed character.
    """
    assert normalize(PRECOMPOSED_DDA) == normalize(COMPOSED_DDA)
    assert [hex(ord(c)) for c in normalize(PRECOMPOSED_DDA)] == ["0x921", "0x93c"]

    for codepoint in range(0x0958, 0x0960):
        precomposed = chr(codepoint)
        assert len(unicodedata.normalize("NFC", precomposed)) == 2, (
            f"U+{codepoint:04X} unexpectedly recomposed under NFC"
        )


def test_meaningful_zero_width_joiners_survive() -> None:
    """A ZWNJ between two letters controls conjunct rendering and must be kept."""
    text = "क‌त"  # ka + ZWNJ + ta: explicit non-conjunct
    assert "‌" in normalize(text)

    text_zwj = "क‍त"
    assert "‍" in normalize(text_zwj)


def test_stray_zero_width_joiners_removed() -> None:
    """Joiners adjacent to whitespace or repeated cannot be joining anything."""
    assert "‌" not in normalize("शब्द ‌दूसरा")
    assert "‍" not in normalize("शब्द‍ दूसरा")
    assert "‌" not in normalize("क‌‌त")


def test_normalize_collapses_whitespace_and_strips_controls() -> None:
    """Control characters go; blank-line and space runs collapse."""
    assert normalize("क\x00ख") == "कख"
    assert normalize("﻿शब्द") == "शब्द"
    assert normalize("क\n\n\n\n\nख") == "क\n\nख"
    assert normalize("क    ख") == "क ख"


def test_script_ratios() -> None:
    """Ratios are computed over letters only, so digits must not dilute them."""
    devanagari, latin = script_ratios("यह हिंदी वाक्य है")
    assert devanagari == 1.0 and latin == 0.0

    devanagari, latin = script_ratios("This is English text")
    assert devanagari == 0.0 and latin == 1.0

    # Digits and punctuation are excluded from the denominator.
    devanagari, _ = script_ratios("सन् 2026 में, 45% वृद्धि हुई।")
    assert devanagari == 1.0

    assert script_ratios("12345 !!! ???") == (0.0, 0.0)


def _doc(text: str, source: str = "test", method: str = MANUAL) -> Document:
    """Build a Document for filter tests."""
    return Document.create(text=text, source=source, collection_method=method)


def test_filters_drop_short_and_wrong_script() -> None:
    """Short, English, and empty documents are removed; Devanagari prose survives."""
    long_hindi = "यह एक लंबा हिंदी वाक्य है। " * 20
    long_english = "This is a long English sentence. " * 20

    stats = FilterStats()
    kept = list(
        clean_documents(
            [
                _doc(long_hindi),
                _doc("छोटा"),  # below MIN_CHARS
                _doc(long_english),  # wrong script
                _doc("   "),  # empty after normalization
            ],
            stats,
            set(),
        )
    )

    assert len(kept) == 1
    assert stats.input_docs == 4
    assert stats.after_empty == 3  # the whitespace-only doc is gone
    assert stats.after_length == 2  # "छोटा" is gone
    assert stats.after_script == 1  # the English doc is gone
    assert stats.after_dedup == 1


def test_dedup_is_exact_and_shared_across_inputs() -> None:
    """Identical text from different sources is emitted once."""
    text = "यह एक लंबा हिंदी वाक्य है। " * 20
    stats = FilterStats()
    seen: set[str] = set()

    kept = list(
        clean_documents(
            [_doc(text, "site-a", MANUAL), _doc(text, "sangraha", DOWNLOADED)],
            stats,
            seen,
        )
    )
    assert len(kept) == 1
    assert stats.after_script == 2 and stats.after_dedup == 1


def test_normalization_can_create_duplicates_that_dedup_catches() -> None:
    """Two raw spellings that normalize identically collapse to one document."""
    base = ("शब्द " + PRECOMPOSED_DDA + "ा वाक्य है। ") * 30
    variant = ("शब्द " + COMPOSED_DDA + "ा वाक्य है। ") * 30
    assert base != variant

    stats = FilterStats()
    kept = list(clean_documents([_doc(base), _doc(variant)], stats, set()))
    assert len(kept) == 1, "NFC should make these the same document"


def test_per_method_counts_feed_the_manual_fraction_table() -> None:
    """collection_method tallies are what the manual-vs-downloaded table reports."""
    text = "यह एक लंबा हिंदी वाक्य है। " * 20
    stats = FilterStats()
    list(
        clean_documents(
            [_doc(text + "क", "site-a", MANUAL), _doc(text + "ख", "sangraha", DOWNLOADED)],
            stats,
            set(),
        )
    )
    assert stats.per_method == {MANUAL: 1, DOWNLOADED: 1}


def test_standalone_ad_marker_line_is_stripped() -> None:
    """A bare 'विज्ञापन' / 'Advertisement' line (an ad-slot label) is removed."""
    text = "रोहतक स्टेडियम में मैराथन का आयोजन।\nविज्ञापन\nप्रतियोगिता में हजारों धावक भाग लेंगे।"
    cleaned = normalize(text)
    assert "स्टेडियम" in cleaned and "धावक" in cleaned
    lines = [ln.strip() for ln in cleaned.split("\n") if ln.strip()]
    assert "विज्ञापन" not in lines

    text_en = "The marathon was held today.\nAdvertisement\nThousands of runners took part."
    cleaned_en = normalize(text_en)
    assert "Advertisement" not in cleaned_en.split("\n")


def test_ad_marker_as_substring_in_real_prose_is_preserved() -> None:
    """'विज्ञापन' used as an ordinary word inside a sentence must not be stripped."""
    text = "सरकार ने नई विज्ञापन नीति की घोषणा की, जिसमें डिजिटल विज्ञापनों पर नियंत्रण होगा।"
    assert normalize(text) == text
