"""Tests for the reasoning-finetuning dataset (hindi/finetune/data.py and the
identical nepali/finetune/data.py -- tested once via Hindi's, per the
project's existing convention of testing shared-but-duplicated code once).

Loss masking is the part most likely to be silently wrong (an off-by-one in
where the mask starts/ends would let the model get free credit for the
prompt, or would clip real answer tokens), so it is checked directly against
the tokenizer's own output rather than assumed from reading the code.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hindi" / "finetune"))

import sentencepiece as spm  # noqa: E402

from hindi.finetune.data import ReasoningDataset  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = REPO_ROOT / "hindi" / "tokenizer" / "hindi_tokenizer.model"


def _write_jsonl(tmp_path: Path, rows: list[dict]) -> Path:
    path = tmp_path / "data.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def test_loss_mask_covers_exactly_the_answer_span(tmp_path):
    processor = spm.SentencePieceProcessor(model_file=str(TOKENIZER))
    prompt, answer = "राम श्याम से बड़ा है।", "अधिक"
    path = _write_jsonl(tmp_path, [{"prompt": prompt, "answer": answer, "task_type": "t"}])
    dataset = ReasoningDataset(path, TOKENIZER, max_len=64)
    input_ids, labels = dataset[0]

    eos_id = processor.eos_id()
    prompt_ids = processor.encode(prompt) + [eos_id]
    answer_ids = processor.encode(answer) + [eos_id]

    # labels[i] is the target for input_ids[i] under the shift-by-one
    # convention, i.e. labels correspond to input_and_target[1:]. The first
    # len(prompt_ids) - 1 label positions (everything up to but not
    # including the prompt's own EOS being predicted) must be masked.
    n_masked_expected = len(prompt_ids) - 1
    labels_list = labels.tolist()
    n_masked_actual = 0
    for v in labels_list:
        if v == -100:
            n_masked_actual += 1
        else:
            break
    assert n_masked_actual == n_masked_expected

    # Everything after the mask, up to the real content length, must decode
    # back to exactly the answer's token ids (not off by one in either
    # direction).
    real_answer_labels = [v for v in labels_list[n_masked_actual:] if v != -100]
    assert real_answer_labels == answer_ids


def test_padding_is_fully_masked(tmp_path):
    processor = spm.SentencePieceProcessor(model_file=str(TOKENIZER))
    path = _write_jsonl(tmp_path, [{"prompt": "राम", "answer": "अधिक", "task_type": "t"}])
    dataset = ReasoningDataset(path, TOKENIZER, max_len=64)
    input_ids, labels = dataset[0]

    # This example is far shorter than max_len=64, so most of the sequence
    # is padding -- every padded position's label must be -100, never a
    # stray real token id that would train the model to predict padding.
    assert labels.shape[0] == 64
    # The last several positions must all be masked (padding).
    assert (labels[-10:] == -100).all()


def test_output_shapes_match_max_len(tmp_path):
    path = _write_jsonl(
        tmp_path,
        [{"prompt": "राम श्याम से बड़ा है।", "answer": "अधिक", "task_type": "t"}],
    )
    dataset = ReasoningDataset(path, TOKENIZER, max_len=32)
    input_ids, labels = dataset[0]
    assert input_ids.shape == (32,)
    assert labels.shape == (32,)


def test_long_prompt_is_truncated_without_losing_answer(tmp_path):
    """A prompt so long it would overflow max_len must be truncated on the
    prompt side only -- the answer tokens must always survive intact."""
    long_prompt = "राम श्याम से बड़ा है। " * 30  # deliberately very long
    path = _write_jsonl(tmp_path, [{"prompt": long_prompt, "answer": "अधिक", "task_type": "t"}])
    dataset = ReasoningDataset(path, TOKENIZER, max_len=16)
    input_ids, labels = dataset[0]

    processor = spm.SentencePieceProcessor(model_file=str(TOKENIZER))
    eos_id = processor.eos_id()
    answer_ids = processor.encode("अधिक") + [eos_id]

    real_answer_labels = [v for v in labels.tolist() if v != -100]
    assert real_answer_labels == answer_ids


def test_multiple_examples_are_independent(tmp_path):
    rows = [
        {"prompt": "राम श्याम से बड़ा है।", "answer": "अधिक", "task_type": "a"},
        {"prompt": "गीता सीता से छोटी है।", "answer": "कम", "task_type": "b"},
    ]
    path = _write_jsonl(tmp_path, rows)
    dataset = ReasoningDataset(path, TOKENIZER, max_len=32)
    assert len(dataset) == 2
    ids0, labels0 = dataset[0]
    ids1, labels1 = dataset[1]
    assert not (ids0 == ids1).all()
