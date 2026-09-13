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

    def task_types(self) -> list[str]:
        """The `task_type` field of every example, in dataset order --
        used by staged/curriculum batch samplers to filter which indices
        are eligible at a given point in training (see `StagedBatchSampler`
        below); the dataset itself stays a plain flat list either way."""
        return [ex["task_type"] for ex in self.examples]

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


class StagedBatchSampler(torch.utils.data.Sampler[list[int]]):
    """Two-phase curriculum batch sampler: an "easy" phase using only the
    task types already known to finetune well, then a "composition" phase
    that introduces the harder task type while continuing to replay the
    easy ones in every batch.

    Motivated by a real observed failure: `three_way_attr` (find the entity
    with the max/min of three stated numeric values -- the one task type
    requiring binding three separate (name, value) pairs and taking an
    argmax over them) stayed at 0% exact-match accuracy after finetuning on
    a flat, fully-shuffled 6000-example mix, even after oversampling that
    task type 4x (2000 -> 8000 examples) with everything else held fixed --
    ruling out plain data-starvation as the cause. Research on compositional
    generalization in transformers (e.g. Nichani et al., "Learning
    Compositional Functions with Transformers from Easy-to-Hard Data", COLT
    2025) finds that composite tasks built from sub-skills a model already
    has can fail under direct/random-order training but succeed when the
    easier sub-skills are established first and the harder composite task
    is introduced afterward -- this sampler is the minimal version of that
    idea: not a separate multi-stage pipeline, just a batch-composition
    schedule within one ordinary training loop.

    Every batch after the introduction step still draws a
    `replay_fraction` share from the easy task types (not just the new
    one), to hedge the catastrophic-forgetting risk documented for
    curriculum/task-ordering in continual-learning literature -- without
    replay, a later-introduced task type can crowd out gradient signal for
    earlier ones entirely.

    Args:
        task_types: The `task_type` string of every dataset index, in
            order (from `ReasoningDataset.task_types()`).
        easy_types: Task types available from step 0.
        hard_types: Task types withheld until `introduce_at_step`.
        total_steps: Total optimizer steps this sampler will be asked to
            produce batches for.
        introduce_at_step: Step at which `hard_types` examples start being
            drawn. Steps before this are 100% `easy_types`.
        batch_size: Examples per yielded batch.
        replay_fraction: Once `hard_types` are introduced, the fraction of
            each batch still drawn from `easy_types` (the rest from
            whichever types are currently eligible, easy or hard, drawn
            together) -- keeps a steady stream of the already-working
            skills' gradient signal rather than an abrupt full switch.
        seed: RNG seed, for reproducibility.
    """

    def __init__(
        self,
        task_types: list[str],
        easy_types: tuple[str, ...],
        hard_types: tuple[str, ...],
        total_steps: int,
        introduce_at_step: int,
        batch_size: int,
        replay_fraction: float = 0.34,
        seed: int = 0,
    ):
        self.total_steps = total_steps
        self.introduce_at_step = introduce_at_step
        self.batch_size = batch_size
        self.replay_fraction = replay_fraction
        self.rng = torch.Generator().manual_seed(seed)

        self.easy_indices = [i for i, t in enumerate(task_types) if t in easy_types]
        self.hard_indices = [i for i, t in enumerate(task_types) if t in hard_types]
        if not self.easy_indices:
            raise ValueError("no dataset examples match any easy_types")
        if not self.hard_indices:
            raise ValueError("no dataset examples match any hard_types")

    def __len__(self) -> int:
        return self.total_steps

    def _sample_indices(self, pool: list[int], n: int) -> list[int]:
        choice = torch.randint(len(pool), (n,), generator=self.rng)
        return [pool[i] for i in choice.tolist()]

    def __iter__(self) -> Iterator[list[int]]:
        for step in range(self.total_steps):
            if step < self.introduce_at_step:
                yield self._sample_indices(self.easy_indices, self.batch_size)
            else:
                n_replay = max(1, round(self.batch_size * self.replay_fraction))
                n_new = self.batch_size - n_replay
                batch = self._sample_indices(self.easy_indices, n_replay)
                batch += self._sample_indices(self.hard_indices, n_new)
                yield batch


def build_staged_finetune_dataloader(
    jsonl_path: Path,
    tokenizer_model: Path,
    max_len: int,
    batch_size: int,
    easy_types: tuple[str, ...],
    hard_types: tuple[str, ...],
    total_steps: int,
    introduce_at_step: int,
    seed: int = 0,
) -> torch.utils.data.DataLoader:
    """Build a DataLoader that yields `total_steps` batches under the
    two-phase curriculum + replay schedule (see `StagedBatchSampler`).

    Unlike `build_finetune_dataloader`, this DataLoader has a fixed,
    predetermined number of batches (`total_steps`) rather than iterating
    once per epoch over the dataset -- the training loop should consume it
    with a single `for` pass, not wrap it in its own epoch loop.
    """
    dataset = ReasoningDataset(jsonl_path, tokenizer_model, max_len)
    sampler = StagedBatchSampler(
        task_types=dataset.task_types(),
        easy_types=easy_types,
        hard_types=hard_types,
        total_steps=total_steps,
        introduce_at_step=introduce_at_step,
        batch_size=batch_size,
        seed=seed,
    )
    return torch.utils.data.DataLoader(dataset, batch_sampler=sampler)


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
