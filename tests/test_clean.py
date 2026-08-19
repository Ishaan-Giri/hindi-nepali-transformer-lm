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
    LSHIndex,
    clean_documents,
    is_repetitive,
    minhash_signature,
    normalize,
    script_ratios,
    word_shingles,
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
    # Varied wording (not a repeated phrase) so this exercises NFC-driven exact
    # dedup specifically, without also tripping the unrelated repetition filter.
    sentences = [
        "शब्द {n} वाक्य है और यह वाक्य क्रम में अलग है।",
        "दूसरा शब्द {n} यहाँ है और यह भी भिन्न वाक्य है।",
        "तीसरी पंक्ति {n} पूरी तरह से अलग शब्दों के साथ लिखी गई है।",
    ]
    body = " ".join(sentences[i % 3].format(n=i) for i in range(20))
    base = "शब्द " + PRECOMPOSED_DDA + "ा वाक्य है। " + body
    variant = "शब्द " + COMPOSED_DDA + "ा वाक्य है। " + body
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


def test_repetitive_ngram_is_flagged() -> None:
    """A phrase repeated far more than natural prose would is rejected."""
    boilerplate = ("शेयर करें अभी " * 30) + "यह बाकी लेख का हिस्सा है और अलग है।"
    assert is_repetitive(boilerplate) is True


def test_repetitive_paragraph_is_flagged() -> None:
    """A paragraph duplicated many times on one page is rejected."""
    boilerplate_para = "यह एक बॉयलरप्लेट सूचना पैराग्राफ है जो दोहराया गया है।"
    text = "\n\n".join([boilerplate_para] * 6 + ["यह असली, अलग सामग्री है।"])
    assert is_repetitive(text) is True


def test_ordinary_prose_is_not_flagged_as_repetitive() -> None:
    """Natural prose, including a common short collocation, must survive."""
    text = (
        "यह एक सामान्य समाचार लेख है। इसमें विभिन्न विषयों पर चर्चा की गई है। "
        "सरकार ने नई नीति की घोषणा की। विशेषज्ञों ने इस पर अपनी राय दी। "
    ) * 3
    assert is_repetitive(text) is False


def test_repetition_filter_runs_inside_clean_documents() -> None:
    """A templated document is dropped by the pipeline, not just the raw function."""
    boilerplate = ("शेयर करें अभी " * 30) + "यह बाकी लेख का हिस्सा है और अलग है।"
    normal = "यह एक लंबा हिंदी वाक्य है। " * 20

    stats = FilterStats()
    kept = list(clean_documents([_doc(boilerplate), _doc(normal)], stats, set()))

    assert len(kept) == 1
    assert kept[0].text.startswith("यह एक लंबा")
    assert stats.after_script == 2  # both pass length/script
    assert stats.after_repetition == 1  # only the non-boilerplate one survives


def test_minhash_signature_is_deterministic_and_order_independent() -> None:
    """The same shingle set always yields the same signature, regardless of order."""
    text = "यह एक लंबा हिंदी वाक्य है जिसमें कई शब्द हैं और यह असली जैसा दिखता है"
    shingles = word_shingles(text)
    assert minhash_signature(shingles) == minhash_signature(shingles)
    # Sets have no order, but rebuilding from a differently-ordered iterable must
    # still produce the same signature.
    reordered = set(reversed(list(shingles)))
    assert minhash_signature(shingles) == minhash_signature(reordered)


def test_minhash_signature_is_stable_across_hash_seeds() -> None:
    """The signature must not depend on PYTHONHASHSEED.

    Python's built-in ``hash()`` salts strings with a random per-process seed unless
    PYTHONHASHSEED is pinned. Shingles are Devanagari strings, so a signature that
    depended on ``hash()`` for shingle hashing (as an earlier version of this module
    did) would silently differ between two separate runs of the cleaning pipeline over
    the same input -- breaking the reproducibility this module's docstring promises,
    and occasionally causing a genuine near-duplicate to go undetected because its LSH
    bands happened not to collide under that process's particular salt. Runs the
    computation in two subprocesses with different explicit seeds and checks they agree.
    """
    import subprocess
    import sys

    script = (
        "import sys; sys.path.insert(0, '.'); "
        "from data_collection.common.clean import word_shingles, minhash_signature; "
        "text = 'यह एक लंबा हिंदी वाक्य है जिसमें कई शब्द हैं और यह असली जैसा दिखता है'; "
        "print(minhash_signature(word_shingles(text)))"
    )
    root = Path(__file__).resolve().parents[1]
    results = []
    for seed in ("0", "1", "12345"):
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=root,
            env={"PYTHONHASHSEED": seed, "PATH": __import__("os").environ["PATH"]},
            capture_output=True,
            text=True,
            check=True,
        )
        results.append(proc.stdout.strip())
    assert len(set(results)) == 1, "signature differs across PYTHONHASHSEED values"


def _near_dup_fixture() -> tuple[str, str, str]:
    """Return (base, lightly-edited, unrelated) documents for near-dedup tests.

    Enough distinct word positions (20 numbered clauses) that a 2-word edit stays
    well above the LSH candidate threshold (~0.72 Jaccard here -- measured at ~0.91),
    while the unrelated document shares no shingles at all (~0.0 Jaccard). A shorter
    fixture with fewer distinct shingles would put the edited copy's similarity right
    at the threshold, where LSH is a probabilistic method by design and a single test
    run can legitimately land on either side.
    """
    base = " ".join(
        f"यह वाक्य संख्या {i} है और इसमें कुछ शब्द हैं जो अलग अलग हैं"
        for i in range(20)
    )
    words = base.split()
    words[5] = "परिवर्तित"
    words[50] = "बदला"
    edited = " ".join(words)
    unrelated = " ".join(
        f"पूरी तरह से भिन्न विषय पर एक स्वतंत्र लेख क्रमांक {i} है" for i in range(20)
    )
    return base, edited, unrelated


def test_lsh_flags_lightly_edited_near_duplicate() -> None:
    """A document with a handful of words changed is caught as a near-duplicate."""
    base, edited, unrelated = _near_dup_fixture()

    lsh = LSHIndex()
    sig_base = minhash_signature(word_shingles(base))
    sig_edited = minhash_signature(word_shingles(edited))
    sig_unrelated = minhash_signature(word_shingles(unrelated))

    assert lsh.is_duplicate("base", sig_base) is False
    lsh.insert("base", sig_base)
    assert lsh.is_duplicate("edited", sig_edited) is True
    assert lsh.is_duplicate("unrelated", sig_unrelated) is False


def test_near_dedup_runs_inside_clean_documents() -> None:
    """clean_documents drops a near-duplicate only when an LSHIndex is supplied."""
    base, edited, _ = _near_dup_fixture()

    # Without an index, only exact dedup runs -- the lightly-edited copy survives.
    stats_no_lsh = FilterStats()
    kept_no_lsh = list(
        clean_documents([_doc(base, "a"), _doc(edited, "b")], stats_no_lsh, set())
    )
    assert len(kept_no_lsh) == 2

    # With an index, the near-duplicate is caught.
    stats_lsh = FilterStats()
    kept_lsh = list(
        clean_documents(
            [_doc(base, "a"), _doc(edited, "b")], stats_lsh, set(), LSHIndex()
        )
    )
    assert len(kept_lsh) == 1
    assert stats_lsh.after_dedup == 2  # exact dedup sees two distinct hashes
    assert stats_lsh.after_near_dedup == 1  # near-dedup catches the second
