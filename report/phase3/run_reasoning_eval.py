"""Phase 3 reasoning-evaluation driver: for each language, generate answers
from BOTH the pretrained (Phase 2) checkpoint and the finetuned (Phase 3)
checkpoint on the synthetic reasoning test set, score exact-match accuracy
per task type, and save qualitative success/failure examples.

    python report/phase3/run_reasoning_eval.py --langs hindi nepali \
        --pretrained-checkpoint-root checkpoints \
        --finetuned-checkpoint-root checkpoints_finetuned \
        --data-root . \
        --out-dir report/phase3

Writes report/phase3/reasoning_results_<lang>.json with per-task-type and
overall accuracy for both the pretrained and finetuned model, plus a sample
of generated (prompt, gold answer, pretrained answer, finetuned answer)
rows for qualitative discussion in the report -- the same "computation
separate from report-writing" split used throughout Phase 2's eval scripts.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import sentencepiece as spm
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))


def load_model(lang: str, checkpoint_path: Path, device: torch.device):
    sys.path.insert(0, str(REPO_ROOT / lang / "model"))
    from transformer import TransformerLM  # noqa: E402

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = checkpoint["config"]["model"]
    model = TransformerLM(
        vocab_size=cfg["vocab_size"], d_model=cfg["d_model"], n_layers=cfg["n_layers"],
        n_heads=cfg["n_heads"], d_ff=cfg["d_ff"], max_seq_len=cfg["max_seq_len"],
        dropout=cfg["dropout"], attn_dropout=cfg["attn_dropout"],
        # Rebuilds the ablated architecture when loading a
        # no-positional-embedding checkpoint; absent from standard
        # configs, so it defaults to True.
        use_pos_emb=cfg.get("use_pos_emb", True),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval().to(device)
    return model, cfg


def load_test_examples(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@torch.no_grad()
def generate_answer(
    model, tokenizer: spm.SentencePieceProcessor, prompt: str, device: torch.device,
    max_new_tokens: int = 12,
) -> str:
    """Greedy-decode an answer for one reasoning prompt.

    Greedy, not sampled: exact-match accuracy on a short, near-deterministic
    factual answer is the thing being measured here, and sampling would add
    pure decoding-noise variance to that number for no benefit -- unlike
    Phase 2's open-ended generation eval, where sampling temperature was
    itself part of what was being studied.
    """
    eos_id = tokenizer.eos_id()
    prompt_ids = tokenizer.encode(prompt) + [eos_id]
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generated = model.generate(input_ids, max_new_tokens=max_new_tokens, greedy=True, eos_id=eos_id)
    new_ids = generated[0, len(prompt_ids):].tolist()
    # Strip the trailing EOS (and anything after it, if generation ran past
    # the first EOS for any reason) before decoding, so the decoded answer
    # is exactly the answer text, not "answer<eos>".
    if eos_id in new_ids:
        new_ids = new_ids[: new_ids.index(eos_id)]
    return tokenizer.decode(new_ids).strip()


def evaluate_model(
    model, tokenizer, examples: list[dict], device: torch.device,
) -> tuple[dict, list[dict]]:
    """Generate answers for every test example and score exact-match accuracy.

    Returns:
        (accuracy_by_task_type, rows) where `rows` has one dict per example
        with the generated answer alongside the gold answer, for both
        aggregate scoring and qualitative inspection.
    """
    correct_by_task = defaultdict(int)
    total_by_task = defaultdict(int)
    rows = []
    for ex in examples:
        generated = generate_answer(model, tokenizer, ex["prompt"], device)
        is_correct = generated.strip() == ex["answer"].strip()
        correct_by_task[ex["task_type"]] += int(is_correct)
        total_by_task[ex["task_type"]] += 1
        rows.append(
            {
                "task_type": ex["task_type"],
                "prompt": ex["prompt"],
                "gold_answer": ex["answer"],
                "generated_answer": generated,
                "correct": is_correct,
            }
        )
    accuracy_by_task = {
        task: correct_by_task[task] / total_by_task[task] for task in total_by_task
    }
    n_correct_total = sum(correct_by_task.values())
    n_total = sum(total_by_task.values())
    accuracy_by_task["overall"] = n_correct_total / n_total if n_total else 0.0
    return accuracy_by_task, rows


def chance_baselines(examples: list[dict]) -> dict:
    """Per-task-type reference scores, so each reported accuracy can be read
    as better or worse than a trivial strategy rather than in isolation.

    Two baselines, because the task types have structurally different answer
    spaces and a single notion of "chance" would misrepresent one of them:

      - `majority_class`: always answer that task's most common gold answer.
        This is the bar for the fixed-label tasks, whose answer set is the
        three relation words -- 33% is NOT their chance level, because the
        three labels are not equally frequent.
      - `random_prompt_entity`: pick uniformly among the distinct entity names
        the prompt actually mentions. This is the bar for tasks whose answer
        is a name copied out of the prompt, and scoring BELOW it means the
        model is not even selecting among the candidates it was shown, which
        is a different (and worse) failure than reasoning over them wrongly.
      - `random_least_mentioned_entity`: the same, but first discarding the
        entities that are mentioned MORE often than the rarest ones. This is
        the honest bar for `transitive_order`, and materially higher than the
        naive one: in a 3-entity chain (A>B, B>C) the middle entity B is
        necessarily stated in both premises while A and C appear once each,
        and the answer is never B -- so simply dropping the twice-mentioned
        name narrows three candidates to two and scores 0.50 rather than
        0.333, with no reasoning at all. Reporting only the naive 0.333 would
        overstate this task's headroom by ~17 points. For `three_way_attr`,
        where every entity is mentioned exactly once, the two coincide.

    All are derived from the test split itself rather than hardcoded, so they
    stay correct if the generator's answer distribution, entity count, or
    template structure changes.
    """
    by_task: dict[str, list[dict]] = defaultdict(list)
    for ex in examples:
        by_task[ex["task_type"]].append(ex)

    baselines = {}
    for task, rows in by_task.items():
        counts = Counter(r["answer"] for r in rows)
        entry = {
            "majority_class": counts.most_common(1)[0][1] / len(rows),
            "n_distinct_gold_answers": len(counts),
        }
        # Only meaningful where the answer really is one of the prompt's own
        # named entities (transitive_order / three_way_attr), not where it is
        # an abstract relation word.
        if all(r["answer"] in r.get("entities", ()) for r in rows):
            entry["random_prompt_entity"] = sum(
                1 / len(set(r["entities"])) for r in rows
            ) / len(rows)
            entry["random_least_mentioned_entity"] = sum(
                1 / len(_least_mentioned(r)) for r in rows
            ) / len(rows)
        baselines[task] = entry
    return baselines


def _least_mentioned(example: dict) -> list[str]:
    """The prompt's entity names that occur the fewest times in it.

    Counts whole whitespace tokens, not substrings: entity names routinely
    contain one another ("राम" inside "बलराम", "तरुण" inside "तरुणा"), so a
    substring count would silently inflate some names' frequency and shrink
    the candidate set.
    """
    names = set(example["entities"])
    counts = Counter(
        token.strip("।?,") for token in example["prompt"].split()
    )
    per_name = {n: counts.get(n, 0) for n in names}
    fewest = min(per_name.values())
    return [n for n, c in per_name.items() if c == fewest]


def build_qualitative_examples(rows: list[dict], n_per_task: int = 2) -> dict:
    """Pick a few success and failure examples per task type, for the report."""
    by_task: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_task[row["task_type"]].append(row)

    examples = {}
    for task, task_rows in by_task.items():
        successes = [r for r in task_rows if r["correct"]][:n_per_task]
        failures = [r for r in task_rows if not r["correct"]][:n_per_task]
        examples[task] = {"successes": successes, "failures": failures}
    return examples


def run_language(
    lang: str,
    pretrained_checkpoint: Path,
    finetuned_checkpoint: Path,
    test_data: Path,
    tokenizer_path: Path,
    out_dir: Path,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=== {lang} === device={device}", flush=True)

    tokenizer = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    examples = load_test_examples(test_data)
    print(f"[{lang}] loaded {len(examples)} test examples", flush=True)

    pretrained_model, _ = load_model(lang, pretrained_checkpoint, device)
    pretrained_acc, pretrained_rows = evaluate_model(pretrained_model, tokenizer, examples, device)
    print(f"[{lang}] pretrained accuracy: {json.dumps(pretrained_acc)}", flush=True)
    del pretrained_model

    finetuned_model, _ = load_model(lang, finetuned_checkpoint, device)
    finetuned_acc, finetuned_rows = evaluate_model(finetuned_model, tokenizer, examples, device)
    print(f"[{lang}] finetuned accuracy: {json.dumps(finetuned_acc)}", flush=True)

    qualitative = {
        "pretrained": build_qualitative_examples(pretrained_rows),
        "finetuned": build_qualitative_examples(finetuned_rows),
    }

    baselines = chance_baselines(examples)
    print(f"[{lang}] chance baselines: {json.dumps(baselines)}", flush=True)

    result = {
        "language": lang,
        "n_test_examples": len(examples),
        "chance_baselines": baselines,
        "pretrained_accuracy": pretrained_acc,
        "finetuned_accuracy": finetuned_acc,
        "qualitative_examples": qualitative,
    }
    out_path = out_dir / f"reasoning_results_{lang}.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{lang}] wrote {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--langs", nargs="+", default=["hindi", "nepali"])
    parser.add_argument("--pretrained-checkpoint-root", type=Path, default=REPO_ROOT / "checkpoints")
    parser.add_argument("--finetuned-checkpoint-root", type=Path, default=REPO_ROOT / "checkpoints_finetuned")
    parser.add_argument("--pretrained-step", type=int, default=7629, help="Pretrained checkpoint step filename")
    parser.add_argument("--data-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "report" / "phase3")
    args = parser.parse_args()

    for lang in args.langs:
        pretrained_checkpoint = args.pretrained_checkpoint_root / lang / f"step_{args.pretrained_step}.pt"
        finetuned_dir = args.finetuned_checkpoint_root / lang
        finetuned_checkpoints = sorted(
            finetuned_dir.glob("step_*.pt"), key=lambda p: int(p.stem.split("_")[1])
        )
        if not finetuned_checkpoints:
            raise FileNotFoundError(f"no finetuned checkpoints found in {finetuned_dir}")
        finetuned_checkpoint = finetuned_checkpoints[-1]
        print(f"[{lang}] using finetuned checkpoint: {finetuned_checkpoint}", flush=True)

        test_data = args.data_root / lang / "data" / "reasoning" / "test.jsonl"
        tokenizer_path = args.data_root / lang / "tokenizer" / f"{lang}_tokenizer.model"

        run_language(
            lang, pretrained_checkpoint, finetuned_checkpoint, test_data, tokenizer_path, args.out_dir
        )


if __name__ == "__main__":
    main()
