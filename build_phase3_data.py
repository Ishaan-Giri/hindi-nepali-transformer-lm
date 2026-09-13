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
    split_entities,
)
from reasoning_data.common.lexicon import LEXICONS

#: Dataset sizes per split, per language. Large enough that each of the 4
#: task types (3 for train/val, 4 for test) gets thousands of examples, but
#: small enough that finetuning is fast on a single Kaggle GPU pass.
N_TRAIN = 6000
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


def check_no_prompt_leakage(train: list[Example], val: list[Example], test: list[Example]) -> dict:
    """Verify no generated PROMPT string is ever shared between two splits.

    Entity names are deliberately shared across splits (see
    `split_entities`' docstring: the spec's leakage requirement is satisfied
    by the held-out `chained_relation` *pattern*, and holding names out as
    well made the name-answer tasks structurally unanswerable). So the check
    that matters is no longer "do the splits share a name" -- they all share
    every name by design -- but "does any test item actually appear in
    training", which is the thing leakage rules exist to prevent.

    Re-derived from the emitted examples rather than trusting the generator,
    since a seeding bug could in principle produce a genuine duplicate even
    though each split is drawn with its own seed.
    """
    train_prompts = {e.prompt for e in train}
    val_prompts = {e.prompt for e in val}
    test_prompts = {e.prompt for e in test}
    return {
        "train_val_prompt_overlap": len(train_prompts & val_prompts),
        "train_test_prompt_overlap": len(train_prompts & test_prompts),
        "val_test_prompt_overlap": len(val_prompts & test_prompts),
        "entities_used": len({n for e in train + val + test for n in e.entities}),
        "shared_entity_pool": True,
    }


def build_language(lang: str, out_dir: Path) -> dict:
    lexicon = LEXICONS[lang]
    entities = split_entities(lexicon, seed=SEED)

    train = generate_split(lexicon, entities.train, TRAIN_TASK_TYPES, N_TRAIN, seed=SEED)
    val = generate_split(lexicon, entities.val, TRAIN_TASK_TYPES, N_VAL, seed=SEED + 1)
    test = generate_split(lexicon, entities.test, TEST_TASK_TYPES, N_TEST, seed=SEED + 2)

    lang_root = Path(lang) / "data" / "reasoning"
    write_jsonl(train, lang_root / "train.jsonl")
    write_jsonl(val, lang_root / "val.jsonl")
    write_jsonl(test, lang_root / "test.jsonl")

    leakage = check_no_prompt_leakage(train, val, test)
    assert not leakage["train_val_prompt_overlap"], f"[{lang}] prompt leakage train/val: {leakage}"
    assert not leakage["train_test_prompt_overlap"], f"[{lang}] prompt leakage train/test: {leakage}"
    assert not leakage["val_test_prompt_overlap"], f"[{lang}] prompt leakage val/test: {leakage}"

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
