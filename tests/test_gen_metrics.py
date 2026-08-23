"""Tests for generation-quality metrics (hindi/eval/gen_metrics.py and
nepali/eval/gen_metrics.py -- identical code, tested once via Hindi's copy).

ROUGE-L is hand-implemented here (see that module's docstring for why the
usual library is unsuitable for Devanagari), so its LCS core and F-measure
are checked against values worked out by hand rather than against another
implementation.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hindi" / "eval"))

from gen_metrics import (  # noqa: E402
    _lcs_length,
    compute_generation_metrics,
    distinct_n,
    repetition_rate,
    rouge_l,
)


def test_lcs_length_basic_cases():
    assert _lcs_length([], []) == 0
    assert _lcs_length(["a"], []) == 0
    assert _lcs_length(["a", "b", "c"], ["a", "b", "c"]) == 3
    # Subsequence need not be contiguous.
    assert _lcs_length(["a", "x", "b", "y", "c"], ["a", "b", "c"]) == 3
    assert _lcs_length(["a", "b"], ["b", "a"]) == 1
    assert _lcs_length(["a", "b", "c"], ["d", "e"]) == 0


def test_rouge_l_identical_text_scores_100():
    text = ["भारत एक विशाल देश है"]
    assert rouge_l(text, text) == pytest.approx(100.0)


def test_rouge_l_disjoint_text_scores_zero():
    assert rouge_l(["एक दो तीन"], ["चार पाँच छह"]) == pytest.approx(0.0)


def test_rouge_l_partial_overlap_matches_hand_computed_value():
    # hyp has 4 tokens, ref has 4 tokens, LCS = 3 ("a b d")
    hyp = ["a b x d"]
    ref = ["a b c d"]
    precision = 3 / 4
    recall = 3 / 4
    beta_sq = 1.2**2
    expected = 100.0 * ((1 + beta_sq) * precision * recall) / (recall + beta_sq * precision)
    assert rouge_l(hyp, ref) == pytest.approx(expected)


def test_rouge_l_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        rouge_l(["a", "b"], ["a"])


def test_distinct_n_all_unique_and_all_repeated():
    assert distinct_n(["a b c d"], n=1) == pytest.approx(1.0)
    # Four identical unigrams -> 1 unique out of 4.
    assert distinct_n(["a a a a"], n=1) == pytest.approx(0.25)
    # Bigrams of "a a a a" are all ("a","a") -> 1 unique out of 3.
    assert distinct_n(["a a a a"], n=2) == pytest.approx(1 / 3)


def test_distinct_n_pools_across_texts():
    # "a b" appears in both texts; unique bigrams = {(a,b)} -> 1 of 2.
    assert distinct_n(["a b", "a b"], n=2) == pytest.approx(0.5)


def test_distinct_n_handles_text_shorter_than_n():
    assert distinct_n(["a"], n=2) == pytest.approx(0.0)
    assert distinct_n([""], n=1) == pytest.approx(0.0)


def test_repetition_rate_detects_looping_generation():
    # A perfectly non-repeating text.
    assert repetition_rate(["a b c d e f g h"], n=4) == pytest.approx(0.0)
    # A text that loops the same 4-gram: "a b c d a b c d" has 5 4-grams,
    # with ("a","b","c","d") appearing twice -> 1 repeat out of 5.
    assert repetition_rate(["a b c d a b c d"], n=4) == pytest.approx(1 / 5)


def test_repetition_rate_averages_per_text_not_pooled():
    """Two different texts sharing no internal repeats must score 0 even if
    they are identical to each other -- repetition means a sample looping on
    itself, not two samples resembling one another."""
    assert repetition_rate(["a b c d e", "a b c d e"], n=4) == pytest.approx(0.0)


def test_repetition_rate_ignores_texts_shorter_than_n():
    assert repetition_rate(["a b"], n=4) == pytest.approx(0.0)


def test_compute_generation_metrics_on_identical_text():
    """Perfect predictions should max out overlap metrics -- a sanity check
    that references are passed to sacrebleu in the right shape (a common
    way to get silently wrong BLEU is nesting the reference list wrongly)."""
    texts = [
        "भारत एक विशाल देश है जहाँ अनेक भाषाएँ बोली जाती हैं",
        "यह वाक्य दूसरा उदाहरण है और थोड़ा अलग है",
    ]
    metrics = compute_generation_metrics(texts, texts, setting="identity-check")

    assert metrics.n_samples == 2
    assert metrics.bleu == pytest.approx(100.0, abs=1e-6)
    assert metrics.chrf == pytest.approx(100.0, abs=1e-6)
    assert metrics.rouge_l == pytest.approx(100.0, abs=1e-6)
    assert metrics.setting == "identity-check"


def test_compute_generation_metrics_on_unrelated_text_scores_low():
    hypotheses = ["एक दो तीन चार पाँच छह सात आठ"]
    references = ["सोमवार मंगलवार बुधवार गुरुवार शुक्रवार शनिवार रविवार दिन"]
    metrics = compute_generation_metrics(hypotheses, references, setting="unrelated")
    assert metrics.bleu < 5.0
    assert metrics.rouge_l < 20.0


def test_generation_metrics_as_dict_round_trips_all_fields():
    texts = ["क ख ग घ", "च छ ज झ"]
    metrics = compute_generation_metrics(texts, texts, setting="greedy")
    d = metrics.as_dict()
    for field in (
        "setting", "n_samples", "bleu", "chrf", "chrf_pp",
        "rouge_l", "distinct_1", "distinct_2", "repetition_rate_4gram",
    ):
        assert field in d
