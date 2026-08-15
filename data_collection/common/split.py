"""Deterministic document-level train/validation/test splitting.

Two properties the assignment cares about:

*Document-level, never line-level.* Sentences from one article must not straddle two
splits, or the validation set measures memorization of text the model saw in training.
Every document is assigned whole.

*Deterministic and reconstructible.* Assignment is ``sha256(doc_id) % 100`` rather than
a shuffled index, so the split can be recomputed from the manifest alone, without
storing a permutation or depending on a random seed. Re-running after adding new
documents leaves existing assignments untouched.

Deduplication happens upstream in :mod:`.clean`, before splitting, so near-identical
documents cannot land on opposite sides of the boundary.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from .sources import Document, ShardWriter, read_documents

#: Percentile buckets per split. 98/1/1 leaves ~5M tokens each for validation and
#: test at a 500M-token corpus, which is ample for perplexity estimates.
SPLIT_BUCKETS = {"train": range(0, 98), "val": range(98, 99), "test": range(99, 100)}


def assign_split(doc_id: str) -> str:
    """Return the split a document belongs to, from a hash of its id.

    Args:
        doc_id: The document's stable id.

    Returns:
        ``"train"``, ``"val"`` or ``"test"``.
    """
    bucket = int(hashlib.sha256(doc_id.encode("utf-8")).hexdigest(), 16) % 100
    for name, buckets in SPLIT_BUCKETS.items():
        if bucket in buckets:
            return name
    raise AssertionError(f"bucket {bucket} outside 0-99")


@dataclass
class SplitStats:
    """Per-split totals, including the per-source and per-method breakdowns."""

    docs: int = 0
    chars: int = 0
    n_bytes: int = 0
    per_source: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    per_method: dict[str, int] = field(default_factory=lambda: defaultdict(int))

    def add(self, doc: Document) -> None:
        """Accumulate one document into these totals."""
        self.docs += 1
        self.chars += doc.n_chars
        self.n_bytes += doc.n_bytes
        self.per_source[doc.source] += 1
        self.per_method[doc.collection_method] += 1

    def as_dict(self) -> dict:
        """Return a JSON-serializable view."""
        return {
            "docs": self.docs,
            "chars": self.chars,
            "bytes": self.n_bytes,
            "per_source": dict(self.per_source),
            "per_method": dict(self.per_method),
        }


def split_corpus(clean_dir: Path, out_root: Path, manifest_path: Path) -> dict:
    """Partition a cleaned corpus into train/val/test shards and write the manifest.

    Safe to re-run as ``clean_dir`` grows: every existing split shard is scanned
    first to collect the ``doc_id``s already written, and ``clean_dir`` documents
    matching one of those ids are skipped rather than appended a second time. Without
    this, re-running on a grown ``clean/`` (the normal case once cleaning becomes
    incremental -- see :func:`~.clean.clean_corpus`) would duplicate every
    previously-split document, since :class:`~.sources.ShardWriter` only ever
    appends.

    Args:
        clean_dir: Directory of cleaned shards to partition.
        out_root: Destination root; each split gets an ``<out_root>/<split>``
            subdirectory of shards.
        manifest_path: Where to write ``splits.json``. This file is committed to the
            repository, so it must stay small -- counts only, never text.

    Returns:
        The manifest dictionary that was written. ``totals``/``splits`` cover the
        *complete* corpus (previously-split documents plus any newly added this run),
        even though only the new ones were physically written this call.
    """
    out_root = Path(out_root)
    stats = {name: SplitStats() for name in SPLIT_BUCKETS}
    already_split: set[str] = set()
    for name in SPLIT_BUCKETS:
        for doc in read_documents(out_root / name):
            already_split.add(doc.doc_id)
            stats[name].add(doc)

    writers = {
        name: ShardWriter(out_root / name) for name in SPLIT_BUCKETS
    }

    try:
        for doc in read_documents(Path(clean_dir)):
            if doc.doc_id in already_split:
                continue
            split = assign_split(doc.doc_id)
            writers[split].write(doc)
            stats[split].add(doc)
    finally:
        for writer in writers.values():
            writer.seal()

    total_docs = sum(s.docs for s in stats.values())
    manifest = {
        "hash_rule": "sha256(doc_id) as int % 100; train=0-97, val=98, test=99",
        "note": (
            "Document-level assignment: no article's text is split across sets. "
            "Exact deduplication runs in clean.py before splitting, so duplicates "
            "cannot appear on both sides."
        ),
        "totals": {
            "docs": total_docs,
            "chars": sum(s.chars for s in stats.values()),
            "bytes": sum(s.n_bytes for s in stats.values()),
        },
        "splits": {name: stat.as_dict() for name, stat in stats.items()},
        "split_fractions": {
            name: (stat.docs / total_docs if total_docs else 0.0)
            for name, stat in stats.items()
        },
    }

    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


#: SentencePiece silently *skips* input lines longer than its ``max_sentence_length``
#: (4192 bytes by default) rather than truncating them. Documents in this corpus
#: average several thousand characters, so exporting one document per line would drop
#: most of the training data without any error. Sentences are exported instead, and
#: the few that still exceed this are split on whitespace.
MAX_EXPORT_CHARS = 2_000

#: Sentence terminators: danda, double danda, and Latin-style punctuation that appears
#: in both corpora.
_SENTENCE_END = re.compile(r"(?<=[।॥?!])\s+|\n+")


def iter_sentences(text: str) -> Iterator[str]:
    """Split a document into sentence-like units for tokenizer training.

    Splits on danda (।), double danda (॥), question and exclamation marks, and line
    breaks. Any fragment still longer than :data:`MAX_EXPORT_CHARS` is broken on
    whitespace, since an over-long line would be discarded by SentencePiece.

    Args:
        text: Document text.

    Yields:
        Non-empty sentence strings.
    """
    for fragment in _SENTENCE_END.split(text):
        fragment = fragment.strip()
        if not fragment:
            continue
        if len(fragment) <= MAX_EXPORT_CHARS:
            yield fragment
            continue
        words = fragment.split()
        chunk: list[str] = []
        length = 0
        for word in words:
            if length + len(word) + 1 > MAX_EXPORT_CHARS and chunk:
                yield " ".join(chunk)
                chunk, length = [], 0
            chunk.append(word)
            length += len(word) + 1
        if chunk:
            yield " ".join(chunk)


def export_plain_text(
    shard_dir: Path, out_path: Path, max_docs: int | None = None
) -> int:
    """Write one sentence per line as plain text, for SentencePiece training input.

    Args:
        shard_dir: Split shard directory to export.
        out_path: Destination text file.
        max_docs: Optional cap on documents read, to bound sweep input size.

    Returns:
        Number of sentence lines written.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = 0
    docs = 0
    with out_path.open("w", encoding="utf-8") as handle:
        for doc in read_documents(Path(shard_dir)):
            for sentence in iter_sentences(doc.text):
                handle.write(sentence + "\n")
                lines += 1
            docs += 1
            if max_docs is not None and docs >= max_docs:
                break
    return lines
