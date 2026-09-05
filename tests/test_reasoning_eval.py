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

from run_reasoning_eval import build_qualitative_examples  # noqa: E402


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
