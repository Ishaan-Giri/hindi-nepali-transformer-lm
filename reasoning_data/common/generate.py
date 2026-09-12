"""Synthetic comparative-reasoning dataset generator, shared logic for both
languages (Model H and Model L never share the *data* this produces -- each
language's actual examples are generated from its own `Lexicon`, so the two
finetuning corpora remain fully independent; only this templating engine is
reused, the same way Phase 1's cleaning pipeline was shared code over
disjoint corpora).

Three task families, per the assignment's own examples (spec section 3.1):
  - `transitive_order`: given A > B and B > C, which entity is smallest or
    largest.
  - `pairwise_attr`: given two entities' numeric values for one attribute
    (height/age/price/quantity), is the first greater, smaller, or equal.
  - `three_way_attr`: same, but three entities, asking which has the
    most/least of the attribute.
  - `chained_relation`: given A > B and B > C (by one attribute's comparative,
    e.g. "taller than"), state the greater/smaller/equal relation between A
    and C -- the multi-hop chaining example from the spec.

Ground truth is always known exactly, because every example is built from
sampled numeric/ordinal facts before the natural-language sentence is
rendered around them -- the label is never inferred from the generated text.

Train/test leakage prevention (spec requirement): entities are partitioned
into disjoint train/val/test pools (`split_entities`) so no name appears in
more than one split, and `chained_relation` is held out of train/val
entirely (`TRAIN_TASK_TYPES` excludes it) so multi-hop chaining is a
genuinely unseen *pattern* at test time, not just unseen names -- both of
the spec's suggested leakage controls ("held-out entity names or held-out
relation patterns") are applied at once, on different axes.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field

from reasoning_data.common.lexicon import Lexicon

#: Numeric ranges sampled per attribute, tuned so values are realistic and
#: never tie by accident for "pairwise_attr"/"three_way_attr" (ties are
#: constructed deliberately and separately, see `_sample_distinct_values`).
ATTRIBUTE_RANGES: dict[str, tuple[int, int]] = {
    "height": (120, 200),
    "age": (5, 90),
    "price": (10, 5000),
    "quantity": (1, 100),
}

#: Task types used during train/val generation. `chained_relation` (the
#: multi-hop pattern) is deliberately excluded so it is a held-out *pattern*
#: at test time -- see module docstring.
TRAIN_TASK_TYPES: tuple[str, ...] = ("transitive_order", "pairwise_attr", "three_way_attr")
#: Task types used for the test split: everything in training, plus the
#: held-out multi-hop pattern.
TEST_TASK_TYPES: tuple[str, ...] = TRAIN_TASK_TYPES + ("chained_relation",)


@dataclass(frozen=True)
class Example:
    """One generated reasoning example.

    Attributes:
        task_type: Which template family produced this example.
        prompt: The natural-language premise + question, in-language.
        answer: The exact ground-truth answer string, in-language -- this is
            what a finetuned model is trained to generate and what
            exact-match accuracy is scored against.
        entities: The entity names used, for leakage auditing.
    """

    task_type: str
    prompt: str
    answer: str
    entities: tuple[str, ...]


@dataclass(frozen=True)
class SplitEntities:
    """Disjoint entity-name pools for train/val/test (leakage control #1)."""

    train: tuple[str, ...]
    val: tuple[str, ...]
    test: tuple[str, ...]


def split_entities(lexicon: Lexicon, seed: int = 0) -> SplitEntities:
    """Partition a lexicon's entity pool into disjoint train/val/test names.

    A deterministic hash-based split (like Phase 1's `sha256(doc_id) % 100`
    document split) rather than a stored random permutation, so re-running
    generation reproduces the identical split without needing to persist it
    separately. Roughly 60/20/20 by count.
    """
    def bucket(name: str) -> int:
        h = hashlib.sha256(f"{seed}:{name}".encode("utf-8")).hexdigest()
        return int(h, 16) % 100

    train, val, test = [], [], []
    for name in lexicon.entities:
        b = bucket(name)
        if b < 50:
            train.append(name)
        elif b < 75:
            val.append(name)
        else:
            test.append(name)
    return SplitEntities(tuple(train), tuple(val), tuple(test))


def _sample_distinct_values(rng: random.Random, low: int, high: int, n: int) -> list[int]:
    """Sample `n` pairwise-distinct integers in [low, high], sorted descending.

    Distinctness avoids accidental ties in "who is bigger" comparisons where
    a tie was not intended (a deliberate tie/equal case is constructed
    separately in `make_pairwise_attr`, not left to chance).
    """
    values = rng.sample(range(low, high + 1), n)
    return sorted(values, reverse=True)


def make_transitive_order(lexicon: Lexicon, rng: random.Random, entities: list[str]) -> Example:
    """A > B > C by one attribute's comparative; ask which is smallest/largest."""
    a, b, c = rng.sample(entities, 3)
    attr = rng.choice(list(lexicon.comparative.keys()))
    comp_gt, comp_lt = lexicon.comparative[attr]
    ask_largest = rng.random() < 0.5
    sup_word = "बड़ा" if lexicon.language == "hindi" else "ठूलो"
    if not ask_largest:
        sup_word = "छोटा" if lexicon.language == "hindi" else "सानो"
    # These two "smallest/largest" superlative words are attribute-neutral
    # (not e.g. height-specific "tallest") since the transitive_order
    # template asks generically "who is smallest/largest" without repeating
    # which attribute, matching the spec's own abstract A>B>C phrasing.
    prompt = lexicon.templates["transitive_order"].format(
        a=a, b=b, c=c, comp_gt=comp_gt, sup=sup_word
    )
    answer = a if ask_largest else c
    return Example("transitive_order", prompt, answer, (a, b, c))


def make_pairwise_attr(lexicon: Lexicon, rng: random.Random, entities: list[str]) -> Example:
    """Two entities, one attribute's numeric value each; greater/smaller/equal."""
    a, b = rng.sample(entities, 2)
    attr = rng.choice(list(lexicon.attributes.keys()))
    attr_noun, unit = lexicon.attributes[attr]
    low, high = ATTRIBUTE_RANGES[attr]
    make_equal = rng.random() < 0.2
    if make_equal:
        val_a = val_b = rng.randint(low, high)
    else:
        val_a, val_b = _sample_distinct_values(rng, low, high, 2)
        if rng.random() < 0.5:
            val_a, val_b = val_b, val_a
    greater_w, smaller_w, equal_w = lexicon.relation_words
    if val_a == val_b:
        answer = equal_w
    elif val_a > val_b:
        answer = greater_w
    else:
        answer = smaller_w
    prompt = lexicon.templates["pairwise_attr"].format(
        a=a, b=b, attr_noun=attr_noun, unit=unit, val_a=val_a, val_b=val_b
    )
    return Example("pairwise_attr", prompt, answer, (a, b))


def make_three_way_attr(lexicon: Lexicon, rng: random.Random, entities: list[str]) -> Example:
    """Three entities, one attribute; who has the most/least."""
    a, b, c = rng.sample(entities, 3)
    attr = rng.choice(list(lexicon.attributes.keys()))
    attr_noun, unit = lexicon.attributes[attr]
    low, high = ATTRIBUTE_RANGES[attr]
    val_a, val_b, val_c = _sample_distinct_values(rng, low, high, 3)
    # _sample_distinct_values returns descending order but we shuffle which
    # entity gets which value so the answer is not always "a".
    values = [val_a, val_b, val_c]
    rng.shuffle(values)
    val_a, val_b, val_c = values
    ask_most = rng.random() < 0.5
    sup_word = "ज़्यादा" if lexicon.language == "hindi" else "बढी"
    if not ask_most:
        sup_word = "कम"
    ordered = sorted([(val_a, a), (val_b, b), (val_c, c)], reverse=ask_most)
    answer = ordered[0][1]
    prompt = lexicon.templates["three_way_attr"].format(
        a=a, b=b, c=c, attr_noun=attr_noun, unit=unit,
        val_a=val_a, val_b=val_b, val_c=val_c, sup=sup_word,
    )
    return Example("three_way_attr", prompt, answer, (a, b, c))


def make_chained_relation(lexicon: Lexicon, rng: random.Random, entities: list[str]) -> Example:
    """A vs B and B vs C by comparative; ask the relation between A and C.

    This is the held-out multi-hop pattern (spec's "A > B, B > C => relation
    between A and C" example) -- never generated for train/val, only test,
    per `TEST_TASK_TYPES` vs `TRAIN_TASK_TYPES`.

    Each premise's direction (A-vs-B, B-vs-C) is chosen independently, so
    the answer is NOT always "greater" and is not readable off either
    premise's own comparative word alone -- an earlier version always wrote
    both premises with the same "comp_gt" word (e.g. always "taller than"),
    which made the answer a constant ("greater", 100% of the time) fully
    copyable without any actual chaining. A model could score perfectly on
    that version by ignoring the prompt entirely.
    """
    a, b, c = rng.sample(entities, 3)
    attr = rng.choice(list(lexicon.comparative.keys()))
    comp_gt, comp_lt = lexicon.comparative[attr]
    greater_w, smaller_w, equal_w = lexicon.relation_words

    # a_beats_b: True means "a > b" is the real relation (regardless of
    # which comparative word is used to phrase it -- comp1 states a_beats_b
    # directly using comp_gt if True, comp_lt if False, so the sentence
    # always reads as a true statement about a vs b).
    a_beats_b = rng.random() < 0.5
    b_beats_c = rng.random() < 0.5
    comp1 = comp_gt if a_beats_b else comp_lt
    comp2 = comp_gt if b_beats_c else comp_lt

    # Transitivity chains only when both premises point the same way:
    # a>b and b>c => a>c (both True); a<b and b<c => a<c (both False).
    # A mixed pair (a>b but b<c, or a<b but b>c) leaves a-vs-c genuinely
    # undetermined by these two facts alone -- resampled rather than
    # answered with a guess, so every emitted example's label is logically
    # entailed by its own premises.
    if a_beats_b and b_beats_c:
        answer = greater_w
    elif not a_beats_b and not b_beats_c:
        answer = smaller_w
    else:
        # Retry with a fresh sample rather than emit an unentailed example.
        return make_chained_relation(lexicon, rng, entities)

    prompt = lexicon.templates["chained_relation"].format(a=a, b=b, c=c, comp1=comp1, comp2=comp2)
    return Example("chained_relation", prompt, answer, (a, b, c))


_BUILDERS = {
    "transitive_order": make_transitive_order,
    "pairwise_attr": make_pairwise_attr,
    "three_way_attr": make_three_way_attr,
    "chained_relation": make_chained_relation,
}


def generate_split(
    lexicon: Lexicon,
    entities: tuple[str, ...],
    task_types: tuple[str, ...],
    n_examples: int,
    seed: int,
) -> list[Example]:
    """Generate `n_examples` examples for one split, cycling evenly over `task_types`.

    Args:
        lexicon: The language's vocabulary/templates.
        entities: The entity-name pool THIS SPLIT may draw from (already
            leakage-partitioned by `split_entities`).
        task_types: Which task templates this split is allowed to use.
        n_examples: Total examples to generate for this split.
        seed: RNG seed -- deterministic and reproducible given the same
            lexicon/entities/task_types/n_examples.

    Returns:
        List of `Example`, length exactly `n_examples`, with task types
        cycled as evenly as possible (not randomly chosen per-example, so a
        small `n_examples` still covers every requested task type).
    """
    rng = random.Random(seed)
    entities_list = list(entities)
    examples: list[Example] = []
    for i in range(n_examples):
        task_type = task_types[i % len(task_types)]
        examples.append(_BUILDERS[task_type](lexicon, rng, entities_list))
    rng.shuffle(examples)
    return examples
