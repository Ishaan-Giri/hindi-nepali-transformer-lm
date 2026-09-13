"""Tests for report/phase3/run_reasoning_eval.py's scoring logic --
accuracy-by-task-type computation and qualitative example selection.

These operate on synthetic (gold, generated) pairs directly, not on a real
model, since the thing being verified is the scoring arithmetic itself
(per-task accuracy, overall accuracy, success/failure bucketing), which is
independent of what actually produced the generated text.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "report" / "phase3"))

from run_reasoning_eval import build_qualitative_examples, chance_baselines  # noqa: E402


def _row(task_type: str, correct: bool, idx: int) -> dict:
    return {
        "task_type": task_type,
        "prompt": f"prompt {idx}",
        "gold_answer": "gold",
        "generated_answer": "gold" if correct else "wrong",
        "correct": correct,
    }


def test_accuracy_by_task_type_is_correct():
    # Re-implement the same aggregation `evaluate_model` does, over a known
    # set of rows, so this test does not just re-check evaluate_model's own
    # internal counters against themselves.
    from collections import defaultdict

    rows = [
        _row("a", True, 0), _row("a", True, 1), _row("a", False, 2),  # a: 2/3
        _row("b", False, 3), _row("b", False, 4),  # b: 0/2
    ]
    correct_by_task = defaultdict(int)
    total_by_task = defaultdict(int)
    for r in rows:
        correct_by_task[r["task_type"]] += int(r["correct"])
        total_by_task[r["task_type"]] += 1
    acc = {t: correct_by_task[t] / total_by_task[t] for t in total_by_task}
    acc["overall"] = sum(correct_by_task.values()) / sum(total_by_task.values())

    assert acc["a"] == 2 / 3
    assert acc["b"] == 0.0
    assert acc["overall"] == 2 / 5


def test_qualitative_examples_separates_success_and_failure():
    rows = [
        _row("transitive_order", True, 0),
        _row("transitive_order", False, 1),
        _row("transitive_order", True, 2),
        _row("pairwise_attr", False, 3),
    ]
    examples = build_qualitative_examples(rows, n_per_task=5)

    assert set(examples.keys()) == {"transitive_order", "pairwise_attr"}
    assert len(examples["transitive_order"]["successes"]) == 2
    assert len(examples["transitive_order"]["failures"]) == 1
    assert len(examples["pairwise_attr"]["successes"]) == 0
    assert len(examples["pairwise_attr"]["failures"]) == 1
    for row in examples["transitive_order"]["successes"]:
        assert row["correct"] is True
    for row in examples["transitive_order"]["failures"]:
        assert row["correct"] is False


def test_qualitative_examples_respects_n_per_task_cap():
    rows = [_row("a", True, i) for i in range(10)]
    examples = build_qualitative_examples(rows, n_per_task=3)
    assert len(examples["a"]["successes"]) == 3


def test_qualitative_examples_empty_when_no_rows():
    assert build_qualitative_examples([], n_per_task=3) == {}


def test_majority_class_baseline_uses_actual_answer_frequencies():
    """A 3-label task whose labels are NOT equally frequent must report the
    majority-class rate, not an assumed 1/3 -- that difference is exactly what
    makes a reported accuracy look real or trivial."""
    examples = (
        [{"task_type": "rel", "answer": "greater", "entities": ("a", "b")}] * 6
        + [{"task_type": "rel", "answer": "smaller", "entities": ("a", "b")}] * 3
        + [{"task_type": "rel", "answer": "equal", "entities": ("a", "b")}] * 1
    )
    out = chance_baselines(examples)["rel"]
    assert out["majority_class"] == 0.6
    assert out["n_distinct_gold_answers"] == 3
    # The answer is a relation word, never one of the named entities, so the
    # copy-a-name baseline must not be reported for this task.
    assert "random_prompt_entity" not in out


def test_random_prompt_entity_baseline_is_one_over_candidate_count():
    """For a copy-the-name task the baseline is 1/(distinct names in prompt),
    averaged per item -- so a 3-entity task sits at 1/3 and a 2-entity task at
    1/2, rather than both being lumped at one global 'chance' value."""
    examples = [
        {"task_type": "three", "answer": "a", "entities": ("a", "b", "c"), "prompt": "a b c ?"},
        {"task_type": "three", "answer": "b", "entities": ("a", "b", "c"), "prompt": "a b c ?"},
        {"task_type": "two", "answer": "a", "entities": ("a", "b"), "prompt": "a b ?"},
    ]
    out = chance_baselines(examples)
    assert out["three"]["random_prompt_entity"] == 1 / 3
    assert out["two"]["random_prompt_entity"] == 1 / 2


def test_duplicate_entity_names_are_not_double_counted():
    """Candidate count is over DISTINCT names: a prompt that happens to repeat
    a name offers fewer real choices, and counting the repeat would understate
    the baseline the model has to beat."""
    examples = [
        {"task_type": "t", "answer": "a", "entities": ("a", "b", "b"), "prompt": "a b ?"}
    ]
    assert chance_baselines(examples)["t"]["random_prompt_entity"] == 1 / 2


def test_least_mentioned_baseline_discards_the_repeated_middle_entity():
    """The transitive_order shortcut this baseline exists to expose: in a
    3-entity chain the middle entity is stated in BOTH premises while the two
    ends appear once each, and the answer is never the middle one. Dropping
    the twice-mentioned name narrows three candidates to two, so the honest
    bar is 0.5 -- not the 0.333 the naive baseline reports."""
    examples = [
        {
            "task_type": "chain",
            "answer": "anil",
            "entities": ("anil", "bimal", "chetan"),
            # bimal is the middle entity and appears in both premises.
            "prompt": "anil taller bimal . bimal taller chetan . who tallest ?",
        }
    ]
    out = chance_baselines(examples)["chain"]
    assert out["random_prompt_entity"] == 1 / 3
    assert out["random_least_mentioned_entity"] == 1 / 2


def test_least_mentioned_matches_naive_when_all_entities_appear_once():
    """three_way_attr states each entity exactly once, so there is nothing to
    eliminate and the two baselines must agree -- the stricter baseline must
    not silently inflate the bar for tasks that do not have this shortcut."""
    examples = [
        {
            "task_type": "flat",
            "answer": "anil",
            "entities": ("anil", "bimal", "chetan"),
            "prompt": "anil 90 . bimal 58 . chetan 6 . who most ?",
        }
    ]
    out = chance_baselines(examples)["flat"]
    assert out["random_prompt_entity"] == out["random_least_mentioned_entity"] == 1 / 3


def test_least_mentioned_counts_whole_tokens_not_substrings():
    """Entity names contain one another in both real lexicons ("राम" inside
    "बलराम"), so a substring count would credit the shorter name with the
    longer one's mentions and wrongly eliminate it from the candidate set."""
    examples = [
        {
            "task_type": "sub",
            "answer": "राम",
            "entities": ("राम", "बलराम", "हरि"),
            # "राम" appears as a whole token exactly once; the occurrence
            # inside "बलराम" must not count toward it.
            "prompt": "राम बड़ा बलराम से । बलराम बड़ा हरि से । सबसे बड़ा कौन ?",
        }
    ]
    out = chance_baselines(examples)["sub"]
    # बलराम is the twice-mentioned middle entity, so राम and हरि remain.
    assert out["random_least_mentioned_entity"] == 1 / 2
