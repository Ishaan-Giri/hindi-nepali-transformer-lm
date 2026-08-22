"""Tests for the packed-token streaming dataset (hindi/train/data.py and
nepali/train/data.py -- identical code, tested once via Hindi's copy).

Uses the real committed Hindi tokenizer and a small synthetic shard directory
(not the full ~500M-token corpus, which isn't in git) to check the packing
logic itself: block shape, the input/target shift-by-one relationship, EOS
insertion between documents, and that a trailing partial block is dropped
rather than silently corrupted.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hindi" / "train"))

import torch  # noqa: E402

from data import PackedTokenDataset, build_dataloader  # noqa: E402

TOKENIZER = Path(__file__).resolve().parents[1] / "hindi" / "tokenizer" / "hindi_tokenizer.model"


def _write_shard(tmp_path: Path, texts: list[str]) -> Path:
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    with gzip.open(shard_dir / "part-00000.jsonl.gz", "wt", encoding="utf-8") as f:
        for i, text in enumerate(texts):
            doc = {
                "doc_id": f"doc{i}",
                "text": text,
                "source": "test",
                "collection_method": "manual_scrape",
                "n_chars": len(text),
                "n_bytes": len(text.encode("utf-8")),
                "text_sha256": "0" * 64,
            }
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
    return shard_dir


def test_blocks_have_correct_shape_and_shift_by_one(tmp_path):
    shard_dir = _write_shard(tmp_path, ["नमस्ते दुनिया, यह एक परीक्षण वाक्य है। " * 50])
    seq_len = 16
    dataset = PackedTokenDataset(shard_dir, TOKENIZER, seq_len=seq_len)

    blocks = list(dataset)
    assert len(blocks) > 0
    for input_ids, target_ids in blocks:
        assert input_ids.shape == (seq_len,)
        assert target_ids.shape == (seq_len,)
        # target[i] must be input[i+1] for all but the very last position,
        # since both are slices of the same contiguous (seq_len+1) block.
        assert torch.equal(target_ids[:-1], input_ids[1:])


def test_eos_inserted_between_documents(tmp_path):
    import sentencepiece as spm

    processor = spm.SentencePieceProcessor(model_file=str(TOKENIZER))
    eos_id = processor.eos_id()

    # Repeat two distinct short documents enough times that the packed
    # stream spans several full seq_len+1 blocks, guaranteeing at least one
    # document boundary (and its EOS) lands inside a yielded block.
    texts = ["पहला दस्तावेज़।", "दूसरा दस्तावेज़।"] * 30
    shard_dir = _write_shard(tmp_path, texts)
    dataset = PackedTokenDataset(shard_dir, TOKENIZER, seq_len=16)

    last_target: torch.Tensor | None = None
    all_tokens: list[int] = []
    for input_ids, target_ids in dataset:
        all_tokens.extend(input_ids.tolist())
        last_target = target_ids
    assert last_target is not None, "expected at least one full block from repeated documents"
    all_tokens.append(last_target[-1].item())

    assert eos_id in all_tokens, "no EOS token found between concatenated documents"


def test_trailing_partial_block_is_dropped_not_padded(tmp_path):
    # A single short document that tokenizes to fewer than seq_len+1 ids
    # (including its EOS) must yield zero blocks, not a padded/truncated one.
    shard_dir = _write_shard(tmp_path, ["छोटा।"])
    dataset = PackedTokenDataset(shard_dir, TOKENIZER, seq_len=1000)
    blocks = list(dataset)
    assert blocks == []


def test_dataloader_batches_have_expected_shape(tmp_path):
    shard_dir = _write_shard(tmp_path, ["यह एक लंबा वाक्य है जो कई बार दोहराया जाता है। " * 100])
    loader = build_dataloader(shard_dir, TOKENIZER, seq_len=8, batch_size=4)
    batch = next(iter(loader))
    input_ids, target_ids = batch
    assert input_ids.shape == (4, 8)
    assert target_ids.shape == (4, 8)


def test_empty_shard_dir_yields_no_blocks(tmp_path):
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    dataset = PackedTokenDataset(empty_dir, TOKENIZER, seq_len=16)
    assert list(dataset) == []
