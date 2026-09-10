"""Generate the Phase 3 synthetic comparative-reasoning finetuning datasets
for both languages, independently, and write them plus a stats report.

    python build_phase3_data.py --langs hindi nepali

Produces, per language (mirroring Phase 1/2's per-language layout):
    <lang>/data/reasoning/train.jsonl   examples: {"prompt", "answer", "task_type"}
    <lang>/data/reasoning/val.jsonl
    <lang>/data/reasoning/test.jsonl
    report/phase3/dataset_stats_<lang>.json   size, template variety, entity-split
                                                sizes, leakage-check results

Both languages are generated from the same templating engine
(`reasoning_data/common/generate.py`) but from separate `Lexicon`s with no
shared vocabulary, entity names, or generated examples -- consistent with
every other phase's independence requirement. Re-running this script is
fully deterministic (fixed seeds), so the committed dataset is always
reproducible from this one command.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from reasoning_data.common.generate import (
    TEST_TASK_TYPES,
    TRAIN_TASK_TYPES,
    Example,
    generate_split,
    generate_split_with_counts,
    split_entities,
)
from reasoning_data.common.lexicon import LEXICONS

#: Per-task-type training counts. `three_way_attr` is deliberately larger
#: than the other two (8000 vs. 2000) -- the first finetuning run (even
#: 2000/2000/2000, 6000 total) scored 0% exact-match accuracy on
#: `three_way_attr` specifically in BOTH languages after finetuning, while
#: `transitive_order` and `pairwise_attr` reached real (60-70%) accuracy at
#: the same 2000-example count. This bump isolates training-data volume as
#: the one changed variable for that task type, to test whether it was
#: data-starved (a harder template needing more examples to learn) or has a
#: deeper limitation (e.g. the model cannot do 3-way argmax reasoning at
#: this size regardless of data). See report/phase3/report_phase3.md
#: section on qualitative failures for the before/after comparison.
TRAIN_TASK_COUNTS = {
    "transitive_order": 2000,
    "pairwise_attr": 2000,
    "three_way_attr": 8000,
}
N_TRAIN = sum(TRAIN_TASK_COUNTS.values())
N_VAL = 1000
N_TEST = 1200

SEED = 0


def examples_to_dicts(examples: list[Example]) -> list[dict]:
    return [
        {"task_type": e.task_type, "prompt": e.prompt, "answer": e.answer, "entities": list(e.entities)}
        for e in examples
    ]


def write_jsonl(examples: list[Example], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in examples_to_dicts(examples):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def check_no_entity_leakage(train: list[Example], val: list[Example], test: list[Example]) -> dict:
    """Verify no entity name generated in one split ever appears in another.

    This re-derives the check from the actual generated examples (not just
    trusting `split_entities`' partition), since a template bug could in
    principle mix pools even if the partition itself is correct.
    """
    train_names = {n for e in train for n in e.entities}
    val_names = {n for e in val for n in e.entities}
    test_names = {n for e in test for n in e.entities}
    return {
        "train_val_overlap": sorted(train_names & val_names),
        "train_test_overlap": sorted(train_names & test_names),
        "val_test_overlap": sorted(val_names & test_names),
        "train_entities_used": len(train_names),
        "val_entities_used": len(val_names),
        "test_entities_used": len(test_names),
    }


def build_language(lang: str, out_dir: Path) -> dict:
    lexicon = LEXICONS[lang]
    entities = split_entities(lexicon, seed=SEED)

    train = generate_split_with_counts(lexicon, entities.train, TRAIN_TASK_COUNTS, seed=SEED)
    val = generate_split(lexicon, entities.val, TRAIN_TASK_TYPES, N_VAL, seed=SEED + 1)
    test = generate_split(lexicon, entities.test, TEST_TASK_TYPES, N_TEST, seed=SEED + 2)

    lang_root = Path(lang) / "data" / "reasoning"
    write_jsonl(train, lang_root / "train.jsonl")
    write_jsonl(val, lang_root / "val.jsonl")
    write_jsonl(test, lang_root / "test.jsonl")

    leakage = check_no_entity_leakage(train, val, test)
    assert not leakage["train_val_overlap"], f"[{lang}] entity leakage train/val: {leakage}"
    assert not leakage["train_test_overlap"], f"[{lang}] entity leakage train/test: {leakage}"
    assert not leakage["val_test_overlap"], f"[{lang}] entity leakage val/test: {leakage}"

    held_out_pattern_in_train = {e.task_type for e in train} & {"chained_relation"}
    held_out_pattern_in_val = {e.task_type for e in val} & {"chained_relation"}
    assert not held_out_pattern_in_train, f"[{lang}] chained_relation leaked into train"
    assert not held_out_pattern_in_val, f"[{lang}] chained_relation leaked into val"

    stats = {
        "language": lang,
        "n_train": len(train),
        "n_val": len(val),
        "n_test": len(test),
        "entity_pool_sizes": {
            "train": len(entities.train),
            "val": len(entities.val),
            "test": len(entities.test),
        },
        "task_type_counts": {
            "train": dict(Counter(e.task_type for e in train)),
            "val": dict(Counter(e.task_type for e in val)),
            "test": dict(Counter(e.task_type for e in test)),
        },
        "held_out_relation_pattern": "chained_relation (test-only, never in train/val)",
        "leakage_check": leakage,
    }
    out_path = out_dir / f"dataset_stats_{lang}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{lang}] wrote {len(train)} train / {len(val)} val / {len(test)} test examples")
    print(f"[{lang}] wrote {out_path}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--langs", nargs="+", default=["hindi", "nepali"])
    parser.add_argument("--out-dir", type=Path, default=Path("report/phase3"))
    args = parser.parse_args()

    for lang in args.langs:
        build_language(lang, args.out_dir)


if __name__ == "__main__":
    main()
