"""Tests for the Phase 3 synthetic reasoning-dataset generator
(reasoning_data/common/{lexicon,generate}.py and build_phase3_data.py).

Ground truth is checked by independently re-deriving the expected answer
from the sampled numeric/ordinal facts baked into each example (not by
trusting the generator's own answer field), since a template/logic bug could
easily produce a self-consistent but wrong label -- the same principle used
for lm_metrics and attention-metric tests elsewhere in this repo.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reasoning_data.common.generate import (
    TEST_TASK_TYPES,
    TRAIN_TASK_TYPES,
    generate_split,
    split_entities,
)
from reasoning_data.common.lexicon import LEXICONS


@pytest.mark.parametrize("lang", ["hindi", "nepali"])
def test_entity_pool_has_no_duplicates(lang):
    entities = LEXICONS[lang].entities
    assert len(entities) == len(set(entities))


@pytest.mark.parametrize("lang", ["hindi", "nepali"])
def test_entity_split_is_disjoint_and_covers_pool(lang):
    lexicon = LEXICONS[lang]
    split = split_entities(lexicon, seed=0)
    train_set, val_set, test_set = set(split.train), set(split.val), set(split.test)
    assert not (train_set & val_set)
    assert not (train_set & test_set)
    assert not (val_set & test_set)
    assert train_set | val_set | test_set == set(lexicon.entities)
    # Each split should have enough entities to sample 3 distinct names from
    # (three_way_attr and transitive_order both draw 3).
    assert len(split.train) >= 3
    assert len(split.val) >= 3
    assert len(split.test) >= 3


@pytest.mark.parametrize("lang", ["hindi", "nepali"])
def test_entity_split_is_deterministic(lang):
    lexicon = LEXICONS[lang]
    a = split_entities(lexicon, seed=0)
    b = split_entities(lexicon, seed=0)
    assert a == b


@pytest.mark.parametrize("lang", ["hindi", "nepali"])
def test_chained_relation_excluded_from_train_task_types(lang):
    """The multi-hop pattern must be a genuinely held-out pattern at test time."""
    assert "chained_relation" not in TRAIN_TASK_TYPES
    assert "chained_relation" in TEST_TASK_TYPES


@pytest.mark.parametrize("lang", ["hindi", "nepali"])
def test_generated_split_has_no_cross_split_entity_leakage(lang):
    lexicon = LEXICONS[lang]
    entities = split_entities(lexicon, seed=0)
    train = generate_split(lexicon, entities.train, TRAIN_TASK_TYPES, 200, seed=1)
    val = generate_split(lexicon, entities.val, TRAIN_TASK_TYPES, 100, seed=2)
    test = generate_split(lexicon, entities.test, TEST_TASK_TYPES, 100, seed=3)

    train_names = {n for e in train for n in e.entities}
    val_names = {n for e in val for n in e.entities}
    test_names = {n for e in test for n in e.entities}
    assert not (train_names & val_names)
    assert not (train_names & test_names)
    assert not (val_names & test_names)


@pytest.mark.parametrize("lang", ["hindi", "nepali"])
def test_generate_split_is_deterministic(lang):
    lexicon = LEXICONS[lang]
    entities = split_entities(lexicon, seed=0)
    a = generate_split(lexicon, entities.train, TRAIN_TASK_TYPES, 50, seed=7)
    b = generate_split(lexicon, entities.train, TRAIN_TASK_TYPES, 50, seed=7)
    assert [(e.prompt, e.answer) for e in a] == [(e.prompt, e.answer) for e in b]


@pytest.mark.parametrize("lang", ["hindi", "nepali"])
def test_pairwise_attr_answer_matches_sampled_values(lang):
    """Independently re-derive greater/smaller/equal from the prompt's own numbers."""
    lexicon = LEXICONS[lang]
    entities = split_entities(lexicon, seed=0)
    examples = generate_split(lexicon, entities.train, ("pairwise_attr",), 300, seed=5)
    greater_w, smaller_w, equal_w = lexicon.relation_words

    connector = "की" if lang == "hindi" else "को"
    for ex in examples:
        nums = re.findall(rf"(\S+) {connector} \S+ (\d+)", ex.prompt)
        name_to_val = {n: int(v) for n, v in nums}
        a, b = ex.entities
        val_a, val_b = name_to_val[a], name_to_val[b]
        if val_a > val_b:
            expected = greater_w
        elif val_a < val_b:
            expected = smaller_w
        else:
            expected = equal_w
        assert ex.answer == expected, f"{ex.prompt} -> got {ex.answer}, expected {expected}"


@pytest.mark.parametrize("lang", ["hindi", "nepali"])
def test_three_way_attr_answer_is_actual_extreme(lang):
    lexicon = LEXICONS[lang]
    entities = split_entities(lexicon, seed=0)
    examples = generate_split(lexicon, entities.train, ("three_way_attr",), 300, seed=6)

    connector = "की" if lang == "hindi" else "को"
    most_word = "ज़्यादा" if lang == "hindi" else "बढी"
    for ex in examples:
        nums = re.findall(rf"(\S+) {connector} \S+ (\d+)", ex.prompt)
        name_to_val = {n: int(v) for n, v in nums}
        asks_most = most_word in ex.prompt.split("सबसे")[-1].split()[0] if lang == "hindi" \
            else most_word in ex.prompt.rsplit("सबैभन्दा", 1)[-1]
        expected = max(name_to_val, key=name_to_val.get) if asks_most else min(name_to_val, key=name_to_val.get)
        assert ex.answer == expected, f"{ex.prompt} -> got {ex.answer}, expected {expected}"


@pytest.mark.parametrize("lang", ["hindi", "nepali"])
def test_transitive_order_answer_is_first_or_last_entity(lang):
    """A > B > C: answer must be A (largest) or C (smallest), never B."""
    lexicon = LEXICONS[lang]
    entities = split_entities(lexicon, seed=0)
    examples = generate_split(lexicon, entities.train, ("transitive_order",), 300, seed=8)
    for ex in examples:
        a, b, c = ex.entities
        assert ex.answer in (a, c)
        assert ex.answer != b


@pytest.mark.parametrize("lang", ["hindi", "nepali"])
def test_chained_relation_answer_is_not_a_constant(lang):
    """The answer must vary (not always "greater") or the task is copyable
    without any chaining -- each premise's direction is independently
    randomized, so both "greater" and "smaller" must appear across enough
    samples."""
    lexicon = LEXICONS[lang]
    entities = split_entities(lexicon, seed=0)
    examples = generate_split(lexicon, entities.test, ("chained_relation",), 200, seed=9)
    greater_w, smaller_w, _ = lexicon.relation_words
    answers = {ex.answer for ex in examples}
    assert greater_w in answers
    assert smaller_w in answers


@pytest.mark.parametrize("lang", ["hindi", "nepali"])
def test_chained_relation_cannot_be_solved_by_always_guessing_greater(lang):
    """Guard against the exact bug this generator had: both premises phrased
    with the same comparative word made the answer a fixed constant
    ("greater", 100% of the time), so a model could score perfectly while
    ignoring the prompt. After the fix, always answering "greater" should
    score close to 50%, not 100%."""
    lexicon = LEXICONS[lang]
    entities = split_entities(lexicon, seed=0)
    examples = generate_split(lexicon, entities.test, ("chained_relation",), 400, seed=9)
    greater_w, _, _ = lexicon.relation_words
    always_greater_accuracy = sum(ex.answer == greater_w for ex in examples) / len(examples)
    assert 0.3 < always_greater_accuracy < 0.7


@pytest.mark.parametrize("lang", ["hindi", "nepali"])
def test_chained_relation_answer_matches_independently_parsed_premises(lang):
    """Re-derive the a-vs-c relation from the two premise clauses' own
    comparative words (not from the generator's internal a_beats_b/b_beats_c
    booleans) and check it matches the emitted answer -- catches a logic bug
    that could produce a self-consistent but factually wrong label."""
    lexicon = LEXICONS[lang]
    entities = split_entities(lexicon, seed=0)
    examples = generate_split(lexicon, entities.test, ("chained_relation",), 400, seed=13)
    greater_w, smaller_w, _ = lexicon.relation_words

    # For every attribute, exactly one of its two comparative words means
    # "greater" and the other "smaller" -- build a lookup from word -> bool.
    word_means_greater = {}
    for comp_gt, comp_lt in lexicon.comparative.values():
        word_means_greater[comp_gt] = True
        word_means_greater[comp_lt] = False

    for ex in examples:
        a, b, c = ex.entities
        clause1, clause2 = ex.prompt.split("।")[:2]
        comp1_word = next(w for w in word_means_greater if w in clause1)
        comp2_word = next(w for w in word_means_greater if w in clause2)
        a_beats_b = word_means_greater[comp1_word]
        b_beats_c = word_means_greater[comp2_word]

        assert a_beats_b == b_beats_c, "mixed-direction example should have been resampled"
        expected = greater_w if a_beats_b else smaller_w
        assert ex.answer == expected, f"{ex.prompt} -> got {ex.answer}, expected {expected}"


@pytest.mark.parametrize("lang", ["hindi", "nepali"])
def test_chained_relation_answer_is_never_equal(lang):
    """Strict comparatives (never "equal") mean a > b > c or a < b < c always
    resolves a-vs-c strictly -- "equal" should never be a valid label here."""
    lexicon = LEXICONS[lang]
    entities = split_entities(lexicon, seed=0)
    examples = generate_split(lexicon, entities.test, ("chained_relation",), 200, seed=9)
    _, _, equal_w = lexicon.relation_words
    for ex in examples:
        assert ex.answer != equal_w


@pytest.mark.parametrize("lang", ["hindi", "nepali"])
def test_all_task_types_use_only_split_entities(lang):
    """No example should reference an entity outside the pool it was given."""
    lexicon = LEXICONS[lang]
    entities = split_entities(lexicon, seed=0)
    for task_types, pool in (
        (TRAIN_TASK_TYPES, entities.train),
        (TEST_TASK_TYPES, entities.test),
    ):
        examples = generate_split(lexicon, pool, task_types, 100, seed=11)
        pool_set = set(pool)
        for ex in examples:
            assert set(ex.entities) <= pool_set
