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
    ENTITY_POOL_SIZE,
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
def test_every_split_gets_the_full_entity_pool(lang):
    """Entity names are shared across splits by design.

    Leakage is prevented by the held-out `chained_relation` PATTERN instead --
    the spec offers "held-out entity names **or** held-out relation patterns"
    and either alone satisfies it. Holding names out as well made the two
    name-answer tasks require emitting a never-trained token and pinned both
    at 0%; see `split_entities`' docstring for the measurements.
    """
    lexicon = LEXICONS[lang]
    split = split_entities(lexicon, seed=0)
    expected = set(lexicon.entities[:ENTITY_POOL_SIZE])
    assert set(split.train) == expected
    assert set(split.val) == expected
    assert set(split.test) == expected
    # three_way_attr and transitive_order both draw 3 distinct names.
    assert len(split.train) >= 3


@pytest.mark.parametrize("lang", ["hindi", "nepali"])
def test_entity_pool_is_capped_and_large_enough_for_signal(lang):
    """The pool is sized by examples-per-name, not raw diversity: each task
    gets 2000 training examples, so a 200-name pool leaves each name as the
    answer only ~10 times, which measurably starved both name-answer tasks.
    Guard that the cap stays in a range that keeps enough signal per name."""
    lexicon = LEXICONS[lang]
    pool = split_entities(lexicon, seed=0).train
    assert len(pool) == ENTITY_POOL_SIZE
    assert len(pool) <= len(lexicon.entities), "cap cannot exceed the lexicon"
    answers_per_name = 2000 / len(pool)
    assert answers_per_name >= 20, (
        f"only {answers_per_name:.1f} training answers per name -- too thin"
    )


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
def test_generated_splits_share_no_prompt(lang):
    """With a shared entity pool, the leakage check that matters is that no
    generated PROMPT is common to two splits -- i.e. no test item was actually
    trained on. Names recurring across splits is intended; whole items
    recurring is not."""
    lexicon = LEXICONS[lang]
    entities = split_entities(lexicon, seed=0)
    train = generate_split(lexicon, entities.train, TRAIN_TASK_TYPES, 600, seed=1)
    val = generate_split(lexicon, entities.val, TRAIN_TASK_TYPES, 300, seed=2)
    test = generate_split(lexicon, entities.test, TEST_TASK_TYPES, 300, seed=3)

    train_prompts = {e.prompt for e in train}
    val_prompts = {e.prompt for e in val}
    test_prompts = {e.prompt for e in test}
    assert not (train_prompts & val_prompts)
    assert not (train_prompts & test_prompts)
    assert not (val_prompts & test_prompts)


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


def _tokenize(text: str) -> list[str]:
    """Whitespace tokens with sentence punctuation stripped.

    Matching comparative words and entity names as whole tokens rather than
    with `in` is required, not cosmetic: several entity names contain a
    comparative word as a substring ("कम" inside "कमला"/"कमल") and several
    names contain one another ("राम" inside "बलराम", "तरुण" inside "तरुणा"),
    so a substring check silently misparses the prompt.
    """
    return [t.strip("।?,") for t in text.split()]


def _comparative_polarity(lexicon) -> dict[str, bool]:
    """Map every comparative word to True if it means "greater"."""
    polarity: dict[str, bool] = {}
    for comp_gt, comp_lt in lexicon.comparative.values():
        polarity[comp_gt] = True
        polarity[comp_lt] = False
    return polarity


#: The attribute-neutral superlatives `make_transitive_order` asks with --
#: deliberately NOT each attribute's own comparative word (see that
#: function's docstring), so they are listed here rather than derived from
#: `lexicon.comparative`.
_LARGEST_WORD = {"hindi": "बड़ा", "nepali": "ठूलो"}
_SMALLEST_WORD = {"hindi": "छोटा", "nepali": "सानो"}


def _asks_largest(question: str, lang: str) -> bool:
    tokens = _tokenize(question)
    largest, smallest = _LARGEST_WORD[lang], _SMALLEST_WORD[lang]
    assert (largest in tokens) != (smallest in tokens), (
        f"question must ask for exactly one extreme: {question}"
    )
    return largest in tokens


@pytest.mark.parametrize("lang", ["hindi", "nepali"])
def test_transitive_order_is_not_solvable_by_position(lang):
    """Guard against the shortcut this generator had: premises were emitted in
    chain order, both phrased with the same comparative word, so the answer was
    always literally the first-mentioned name (asked for the largest) or the
    last-mentioned one (asked for the smallest). That heuristic scored 300/300
    on both languages' test splits, meaning the task measured position-copying
    rather than transitive reasoning. With premises shuffled and each premise's
    direction drawn independently it must fall back to roughly the 1-in-3
    chance level."""
    lexicon = LEXICONS[lang]
    entities = split_entities(lexicon, seed=0)
    examples = generate_split(lexicon, entities.test, ("transitive_order",), 600, seed=42)
    polarity = _comparative_polarity(lexicon)

    hits = 0
    for ex in examples:
        names = set(ex.entities)
        by_position = [t for t in _tokenize(ex.prompt) if t in names]
        question = ex.prompt.split("।")[-1]
        guess = by_position[0] if _asks_largest(question, lang) else by_position[-1]
        hits += guess == ex.answer
    assert 0.2 < hits / len(examples) < 0.5


@pytest.mark.parametrize("lang", ["hindi", "nepali"])
def test_transitive_order_premises_use_both_directions(lang):
    """Each premise's direction is drawn independently, so across enough
    samples both the "greater" and the "smaller" comparative must appear --
    if only one ever did, keying on that single word would suffice."""
    lexicon = LEXICONS[lang]
    entities = split_entities(lexicon, seed=0)
    examples = generate_split(lexicon, entities.test, ("transitive_order",), 300, seed=3)
    polarity = _comparative_polarity(lexicon)
    seen = {
        polarity[t]
        for ex in examples
        for clause in ex.prompt.split("।")[:2]
        for t in _tokenize(clause)
        if t in polarity
    }
    assert seen == {True, False}


@pytest.mark.parametrize("lang", ["hindi", "nepali"])
def test_transitive_order_answer_matches_independently_parsed_premises(lang):
    """Rebuild the ordering from the prompt's own premise clauses and confirm
    the answer really is the extreme the question asks for -- not trusting the
    generator's internal a > b > c bookkeeping, which could be self-consistent
    but wrong."""
    lexicon = LEXICONS[lang]
    entities = split_entities(lexicon, seed=0)
    examples = generate_split(lexicon, entities.test, ("transitive_order",), 400, seed=17)
    polarity = _comparative_polarity(lexicon)

    for ex in examples:
        clauses = [c for c in ex.prompt.split("।") if c.strip()]
        names = set(ex.entities)
        beats: list[tuple[str, str]] = []
        for clause in clauses[:2]:
            present = [t for t in _tokenize(clause) if t in names]
            assert len(present) == 2, f"premise names not parseable: {clause}"
            word = next(t for t in _tokenize(clause) if t in polarity)
            x, y = present
            # Both languages' premise templates read "<x> is <comp>-er than
            # <y>", so x is the greater entity exactly when comp means greater.
            beats.append((x, y) if polarity[word] else (y, x))

        losers = {lo for _, lo in beats}
        winners = {hi for hi, _ in beats}
        if _asks_largest(clauses[-1], lang):
            expected = next(n for n in ex.entities if n not in losers)
        else:
            expected = next(n for n in ex.entities if n not in winners)
        assert ex.answer == expected, f"{ex.prompt} -> got {ex.answer}, expected {expected}"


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
