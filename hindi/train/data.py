"""Streaming token-block dataset for causal LM pretraining.

Reads cleaned/split document shards (produced in Phase 1), tokenizes them with
the language's own SentencePiece model, concatenates token ids across documents
(separated by an explicit end-of-sequence token so the model can learn document
boundaries), and yields fixed-length contiguous blocks of `seq_len + 1` ids --
the `+1` so each block supplies both the input sequence and its shifted-by-one
target in one slice, with no separate pass over the data.

Deliberately streaming rather than "tokenize everything into one array first":
Phase 1's own corpus recount (~500M tokens/language) would not fit comfortably
in this project's 13GB-RAM development machine, and there is no reason to pay
that memory cost even on a Colab GPU runtime -- shard files are read and
tokenized lazily, one document at a time.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterator

import sentencepiece as spm
import torch
from torch.utils.data import IterableDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data_collection.common.sources import read_documents  # noqa: E402


class PackedTokenDataset(IterableDataset):
    """Yields (input_ids, target_ids) blocks of shape (seq_len,) each.

    Each epoch re-reads the shard directory in the same file order and
    concatenates an EOS token after every document, so blocks are a
    deterministic function of (shard directory, tokenizer, seq_len) --
    important for being able to reason about how far into an epoch a resumed
    run is.
    """

    def __init__(self, shard_dir: Path, tokenizer_model: Path, seq_len: int):
        super().__init__()
        self.shard_dir = Path(shard_dir)
        self.tokenizer_model = Path(tokenizer_model)
        self.seq_len = seq_len
        # Loaded lazily in __iter__, not __init__: SentencePieceProcessor
        # objects are not guaranteed picklable/shareable across DataLoader
        # worker processes, so each worker must load its own copy.
        self._processor: spm.SentencePieceProcessor | None = None

    def _tokens(self) -> Iterator[int]:
        processor = spm.SentencePieceProcessor(model_file=str(self.tokenizer_model))
        eos_id = processor.eos_id()
        for doc in read_documents(self.shard_dir):
            for token_id in processor.encode(doc.text):
                yield token_id
            yield eos_id

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        block_len = self.seq_len + 1
        buffer: list[int] = []
        for token_id in self._tokens():
            buffer.append(token_id)
            if len(buffer) == block_len:
                block = torch.tensor(buffer, dtype=torch.long)
                yield block[:-1], block[1:]
                buffer = []
        # Trailing partial block (fewer than block_len tokens left at the end
        # of the shard directory) is dropped rather than padded: padding would
        # require a pad-aware loss mask, and dropping a few leftover tokens
        # out of ~500M is not worth that complexity.


def build_dataloader(
    shard_dir: Path,
    tokenizer_model: Path,
    seq_len: int,
    batch_size: int,
    num_workers: int = 0,
) -> torch.utils.data.DataLoader:
    """Build a DataLoader over packed token blocks for one split.

    Args:
        shard_dir: Directory of `part-*.jsonl(.gz)` document shards.
        tokenizer_model: Path to the language's trained SentencePiece `.model`.
        seq_len: Model context length; each yielded example is exactly this long.
        batch_size: Examples per batch.
        num_workers: DataLoader worker processes. 0 keeps everything in the
            main process, which is the safer default on a memory-constrained
            machine; raise it on Colab if I/O-bound.

    Returns:
        A DataLoader yielding (input_ids, target_ids) batches, each
        (batch_size, seq_len).
    """
    dataset = PackedTokenDataset(shard_dir, tokenizer_model, seq_len)
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        drop_last=True,
    )
