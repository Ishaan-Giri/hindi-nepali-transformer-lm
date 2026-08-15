"""Corpus statistics computation for the Phase 1 report.

Computation only -- every function returns numbers or dictionaries. Rendering lives in
:mod:`.plots` (figures) and :mod:`.report` (Markdown), per the assignment's requirement
that visualization and computation stay in separate functions.

Token counts do **not** come from here. They require the trained tokenizer and are
produced by ``tokenizer/count_tokens.py``; this module reports documents, characters
and bytes, plus the byte-based token estimate used while collection is still running.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .sources import read_documents

#: Planning-only conversion for Devanagari text, measured from Hindi's actual trained
#: tokenizer (tokenizer/count_tokens.py: 1748MB -> 178.68M real tokens), not a guess --
#: see sources_hindi.yaml for the full derivation. Still only a planning aid: every
#: reported token figure that matters is recounted with the real tokenizer instead.
BYTES_PER_TOKEN_ESTIMATE = 10.8


@dataclass
class CorpusStats:
    """Document, character and byte totals for one corpus, with breakdowns."""

    lang: str
    docs: int = 0
    chars: int = 0
    n_bytes: int = 0
    words: int = 0
    docs_by_source: dict[str, int] = field(default_factory=dict)
    bytes_by_source: dict[str, int] = field(default_factory=dict)
    docs_by_method: dict[str, int] = field(default_factory=dict)
    bytes_by_method: dict[str, int] = field(default_factory=dict)
    length_histogram_sample: list[int] = field(default_factory=list)

    @property
    def estimated_tokens(self) -> int:
        """Byte-based token estimate, for progress tracking only."""
        return int(self.n_bytes / BYTES_PER_TOKEN_ESTIMATE)

    @property
    def estimated_manual_fraction(self) -> float:
        """Byte-based manual share, for progress tracking only."""
        manual = self.bytes_by_method.get("manual_scrape", 0)
        return manual / self.n_bytes if self.n_bytes else 0.0

    @property
    def mean_doc_chars(self) -> float:
        """Mean document length in characters."""
        return self.chars / self.docs if self.docs else 0.0

    def as_dict(self) -> dict:
        """Return a JSON-serializable view, excluding the raw histogram sample."""
        return {
            "lang": self.lang,
            "docs": self.docs,
            "chars": self.chars,
            "bytes": self.n_bytes,
            "words": self.words,
            "mean_doc_chars": self.mean_doc_chars,
            "estimated_tokens": self.estimated_tokens,
            "estimated_manual_fraction": self.estimated_manual_fraction,
            "docs_by_source": self.docs_by_source,
            "bytes_by_source": self.bytes_by_source,
            "docs_by_method": self.docs_by_method,
            "bytes_by_method": self.bytes_by_method,
        }


def compute_corpus_stats(
    lang: str, shard_dirs: list[Path], histogram_sample: int = 200_000
) -> CorpusStats:
    """Accumulate statistics over one or more shard directories in a single pass.

    Args:
        lang: Language name.
        shard_dirs: Directories to read.
        histogram_sample: Cap on document lengths retained for the length histogram,
            so the sample stays bounded on a multi-hundred-thousand-document corpus.

    Returns:
        Populated :class:`CorpusStats`.
    """
    stats = CorpusStats(lang=lang)
    for shard_dir in shard_dirs:
        for doc in read_documents(Path(shard_dir)):
            stats.docs += 1
            stats.chars += doc.n_chars
            stats.n_bytes += doc.n_bytes
            stats.words += len(doc.text.split())
            stats.docs_by_source[doc.source] = stats.docs_by_source.get(doc.source, 0) + 1
            stats.bytes_by_source[doc.source] = (
                stats.bytes_by_source.get(doc.source, 0) + doc.n_bytes
            )
            method = doc.collection_method
            stats.docs_by_method[method] = stats.docs_by_method.get(method, 0) + 1
            stats.bytes_by_method[method] = (
                stats.bytes_by_method.get(method, 0) + doc.n_bytes
            )
            if len(stats.length_histogram_sample) < histogram_sample:
                stats.length_histogram_sample.append(doc.n_chars)
    return stats


def corpus_hashes(shard_dir: Path) -> set[str]:
    """Return every ``text_sha256`` in a shard directory.

    Used to demonstrate -- rather than assume -- that the Hindi and Nepali corpora
    share no documents, which the assignment requires.
    """
    return {doc.text_sha256 for doc in read_documents(Path(shard_dir))}


def cross_corpus_overlap(hashes_a: set[str], hashes_b: set[str]) -> dict:
    """Measure document overlap between two corpora.

    Args:
        hashes_a: ``text_sha256`` values from the first corpus.
        hashes_b: ``text_sha256`` values from the second corpus.

    Returns:
        Counts and the overlap count, which must be zero.
    """
    shared = hashes_a & hashes_b
    return {
        "corpus_a_docs": len(hashes_a),
        "corpus_b_docs": len(hashes_b),
        "shared_docs": len(shared),
        "disjoint": len(shared) == 0,
    }


def script_variant_counts(shard_dirs: list[Path], max_docs: int = 50_000) -> dict:
    """Count orthographic variant pairs that coexist in the corpus.

    Both languages carry real spelling variation (anusvara vs conjunct nasal, व/ब
    alternation, sibilant choice). These are counted and reported rather than
    normalized away, because several of the distinctions are lexical and flattening
    them would destroy information the model should learn.

    Args:
        shard_dirs: Directories to sample.
        max_docs: Documents to sample.

    Returns:
        Frequency of each variant form, per variant pair.
    """
    pairs = {
        "anusvara_vs_conjunct": ("संभव", "सम्भव"),
        "va_vs_ba": ("विकास", "बिकास"),
        "sibilant_sha_vs_sa": ("शहर", "सहर"),
    }
    counts = {name: Counter() for name in pairs}

    seen = 0
    for shard_dir in shard_dirs:
        for doc in read_documents(Path(shard_dir)):
            if seen >= max_docs:
                break
            seen += 1
            for name, forms in pairs.items():
                for form in forms:
                    if form in doc.text:
                        counts[name][form] += doc.text.count(form)
        if seen >= max_docs:
            break

    return {
        "docs_sampled": seen,
        "variants": {name: dict(counter) for name, counter in counts.items()},
    }


def write_json(payload: dict, out_path: Path) -> Path:
    """Write a statistics payload as indented JSON."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return out_path
