"""Dataset for reasoning finetuning: (prompt, answer) pairs from Phase 3's
synthetic dataset (`build_phase3_data.py`), rather than pretraining's packed
continuous token blocks.

Each example is tokenized as `prompt_ids + eos + answer_ids + eos`, padded/
truncated to a fixed length, with loss masked (`target = -100`, matching
`TransformerLM.forward`'s `ignore_index`) on every position up to and
including the prompt's own EOS -- so the model is only ever trained to
*predict the answer*, not to reproduce the premise it was given. Training on
the whole sequence (including the prompt) would let the model get credit for
trivially copying/predicting text it was already shown, diluting the signal
that actually teaches it to reason from premise to answer.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import sentencepiece as spm
import torch
from torch.utils.data import Dataset


def _load_examples(jsonl_path: Path) -> list[dict]:
    import json

    examples = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    return examples


class ReasoningDataset(Dataset):
    """One (prompt, answer) example per item, tokenized and loss-masked.

    Args:
        jsonl_path: Path to a `{prompt, answer, task_type}` JSONL file
            produced by `build_phase3_data.py`.
        tokenizer_model: Path to the language's own frozen SentencePiece
            `.model` -- reused unchanged from pretraining, never retrained,
            per the assignment's "keep that language's tokenizer and
            vocabulary fixed" protocol requirement.
        max_len: Fixed sequence length (padded/truncated to this). Examples
            whose tokenized `prompt+answer` exceeds this are truncated from
            the left of the prompt (keeping the answer intact, since losing
            answer tokens would corrupt the label) -- extremely rare given
            these prompts are short comparison sentences, but handled rather
            than silently left to crash on the odd long entity-name
            combination.
    """

    def __init__(self, jsonl_path: Path, tokenizer_model: Path, max_len: int = 128):
        self.examples = _load_examples(Path(jsonl_path))
        self.tokenizer_model = Path(tokenizer_model)
        self.max_len = max_len
        self._processor: spm.SentencePieceProcessor | None = None

    def _tokenizer(self) -> spm.SentencePieceProcessor:
        # Loaded lazily (once per worker process), same rationale as
        # PackedTokenDataset in nepali/train/data.py: SentencePieceProcessor
        # is not guaranteed picklable across DataLoader workers.
        if self._processor is None:
            self._processor = spm.SentencePieceProcessor(model_file=str(self.tokenizer_model))
        return self._processor

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        processor = self._tokenizer()
        example = self.examples[idx]
        eos_id = processor.eos_id()
        pad_id = eos_id if processor.pad_id() < 0 else processor.pad_id()

        prompt_ids = processor.encode(example["prompt"]) + [eos_id]
        answer_ids = processor.encode(example["answer"]) + [eos_id]

        full_len = len(prompt_ids) + len(answer_ids)
        if full_len > self.max_len + 1:
            # Truncate from the left of the prompt only -- the answer and its
            # EOS are never cut, since that would corrupt the training label.
            overflow = full_len - (self.max_len + 1)
            prompt_ids = prompt_ids[overflow:]

        input_and_target = prompt_ids + answer_ids
        # Loss mask: -100 on every position derived from the prompt (so the
        # model is never scored on predicting the premise it was shown),
        # real token ids on every position derived from the answer.
        labels = [-100] * len(prompt_ids) + list(answer_ids)

        seq_len = self.max_len + 1
        n_pad = seq_len - len(input_and_target)
        if n_pad > 0:
            input_and_target = input_and_target + [pad_id] * n_pad
            labels = labels + [-100] * n_pad
        else:
            input_and_target = input_and_target[:seq_len]
            labels = labels[:seq_len]

        input_and_target = torch.tensor(input_and_target, dtype=torch.long)
        labels = torch.tensor(labels, dtype=torch.long)
        # Standard shift-by-one: position i's target is labels[i+1], i.e.
        # "given tokens up to i, predict the next one" -- matching
        # pretraining's own (input, target) convention exactly, just with
        # -100 masking most of the prompt instead of scoring every position.
        return input_and_target[:-1], labels[1:]


def build_finetune_dataloader(
    jsonl_path: Path,
    tokenizer_model: Path,
    max_len: int,
    batch_size: int,
    shuffle: bool,
) -> torch.utils.data.DataLoader:
    """Build a DataLoader over one reasoning-dataset split.

    `shuffle=True` for train (finetuning is small enough, ~6000 examples,
    that in-memory shuffling is trivial, unlike pretraining's streamed
    ~500M-token corpus), `shuffle=False` for val/test so evaluation order is
    stable and reproducible run-to-run.
    """
    dataset = ReasoningDataset(jsonl_path, tokenizer_model, max_len)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False)
