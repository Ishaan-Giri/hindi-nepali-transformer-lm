"""Unicode normalization, quality filtering, and deduplication.

Implements the four preprocessing steps the assignment requires -- normalize Unicode,
remove invalid and duplicate data, and record the statistics needed to describe the
cleaning in prose -- as a single streaming pass so a multi-GB corpus never has to be
held in memory.

Two normalization decisions are worth stating explicitly, because both are easy to get
wrong for Devanagari:

*Nukta letters.* The precomposed forms U+0958-U+095F (क़ ख़ ग़ ज़ ड़ ढ़ फ़ य़) are on the
Unicode composition-exclusion list, so NFC does **not** produce them -- it leaves the
decomposed base + U+093C sequence, and maps any precomposed input to that same
sequence. NFC alone therefore unifies the two spellings, and no custom mapping is
needed. ``tests/test_clean.py`` pins this behaviour.

*Zero-width joiners.* U+200C (ZWNJ) and U+200D (ZWJ) are semantically meaningful in
Devanagari: they control whether a consonant cluster renders as a conjunct ligature or
as separate glyphs with an explicit virama. Blanket-stripping them corrupts real
orthographic distinctions, so they are removed only where they cannot be doing that job
-- adjacent to whitespace, or repeated.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

from .sources import Document, ShardWriter, read_documents

#: Minimum document length in characters. Shorter extractions are navigation chrome,
#: photo captions, or truncated pages rather than usable prose.
MIN_CHARS = 200

#: Minimum share of letters that must be Devanagari for a document to be in-language.
MIN_DEVANAGARI_RATIO = 0.70

#: Maximum share of letters that may be Latin, catching English-heavy pages that
#: still contain a Devanagari headline.
MAX_LATIN_RATIO = 0.15

#: Devanagari (U+0900-U+097F) and Devanagari Extended (U+A8E0-U+A8FF).
_DEVANAGARI = re.compile("[\u0900-\u097f\ua8e0-\ua8ff]")
#: Basic Latin plus Latin-1 Supplement / Extended-A letters.
_LATIN = re.compile("[A-Za-z\u00c0-\u024f]")

#: ZWNJ (U+200C) / ZWJ (U+200D) that cannot be joining anything: adjacent to
#: whitespace, or repeated. A joiner sitting between two letters is meaningful in
#: Devanagari conjuncts and is deliberately left alone.
_STRAY_ZW = re.compile(
    "(?<=\\s)[\u200c\u200d]+|[\u200c\u200d]+(?=\\s)|[\u200c\u200d]{2,}"
)

#: C0 controls, DEL, BOM, zero-width space and bidi marks: no textual meaning here.
_JUNK = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufeff\u200b\u200e\u200f]")

#: Runs of blank lines and horizontal whitespace left behind by HTML extraction.
_BLANK_LINES = re.compile(r"\n{3,}")
_SPACES = re.compile("[ \t\u00a0]{2,}")

#: Standalone ad-slot / boilerplate labels that some sites (jansatta, khabarhub,
#: annapurnapost, jagran, prabhatkhabar) occasionally leave inline where an ad unit
#: sat in the page -- measured at 0.8-1.5% of documents across all five domains kept
#: in the corpus. Matched only as a *standalone line* (optionally with surrounding
#: whitespace), so a word that happens to contain one of these as part of real prose
#: is left alone. This is a background-noise filter, not a substitute for excluding
#: a domain whose extraction is structurally broken -- amarujala.com and
#: hamrakura.com were dropped entirely rather than patched here; see
#: sources_hindi.yaml and sources_nepali.yaml for why.
_AD_LINE = re.compile(
    "(?:^|\n)[ \t]*(?:\u0935\u093f\u091c\u094d\u091e\u093e\u092a\u0928"
    "|Advertisement|\u092a\u094d\u0930\u093e\u092f\u094b\u091c\u093f\u0924"
    "|Sponsored)[ \t]*(?=\n|$)"
)


@dataclass
class FilterStats:
    """Survival counts at each cleaning stage, for the required cleaning-steps prose.

    Every field counts *documents entering* the next stage, so successive differences
    give the number removed by each filter. ``plots.py`` renders this as a funnel.
    """

    input_docs: int = 0
    after_empty: int = 0
    after_length: int = 0
    after_script: int = 0
    after_dedup: int = 0
    output_chars: int = 0
    output_bytes: int = 0
    per_source: dict[str, int] = field(default_factory=dict)
    per_method: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict:
        """Return a JSON-serializable view of the statistics."""
        return asdict(self)


def normalize(text: str) -> str:
    """Apply NFC and conservative whitespace/control-character cleanup.

    Args:
        text: Raw document text.

    Returns:
        NFC-normalized text with control characters and stray zero-width joiners
        removed, and runs of whitespace collapsed. Meaningful ZWJ/ZWNJ inside
        consonant clusters are preserved.
    """
    text = unicodedata.normalize("NFC", text)
    text = _JUNK.sub("", text)
    text = _STRAY_ZW.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _AD_LINE.sub("\n", text)  # must run before whitespace collapse
    text = _SPACES.sub(" ", text)
    text = _BLANK_LINES.sub("\n\n", text)
    return text.strip()


def script_ratios(text: str) -> tuple[float, float]:
    """Return the Devanagari and Latin share of the letters in ``text``.

    Ratios are computed over letters only, so digits, punctuation and whitespace do
    not dilute them -- a Hindi article full of numerals should not look less Hindi.

    Args:
        text: Text to measure.

    Returns:
        ``(devanagari_ratio, latin_ratio)``, both 0.0 if the text has no letters.
    """
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0, 0.0
    joined = "".join(letters)
    total = len(letters)
    return (
        len(_DEVANAGARI.findall(joined)) / total,
        len(_LATIN.findall(joined)) / total,
    )


def clean_documents(
    docs: Iterable[Document], stats: FilterStats, seen: set[str]
) -> Iterator[Document]:
    """Normalize, filter and dedup a document stream, updating ``stats`` in place.

    Args:
        docs: Input documents.
        stats: Accumulator mutated as documents pass or fail each stage.
        seen: Hashes already emitted. Shared across all input directories for a
            language so a document appearing in both the scraped and downloaded
            portions is kept only once. Mutated in place.

    Yields:
        Cleaned documents that survived every filter.
    """
    for doc in docs:
        stats.input_docs += 1

        text = normalize(doc.text)
        if not text:
            continue
        stats.after_empty += 1

        if len(text) < MIN_CHARS:
            continue
        stats.after_length += 1

        devanagari, latin = script_ratios(text)
        if devanagari < MIN_DEVANAGARI_RATIO or latin > MAX_LATIN_RATIO:
            continue
        stats.after_script += 1

        # Rebuild so doc_id, hash and lengths describe the *cleaned* text; normalizing
        # can merge two raw documents into the same cleaned text, which dedup catches.
        cleaned = Document.create(
            text=text,
            source=doc.source,
            collection_method=doc.collection_method,
            url=doc.doc_id,
        )
        if cleaned.text_sha256 in seen:
            continue
        seen.add(cleaned.text_sha256)
        stats.after_dedup += 1

        stats.output_chars += cleaned.n_chars
        stats.output_bytes += cleaned.n_bytes
        stats.per_source[cleaned.source] = stats.per_source.get(cleaned.source, 0) + 1
        stats.per_method[cleaned.collection_method] = (
            stats.per_method.get(cleaned.collection_method, 0) + 1
        )
        yield cleaned


def clean_corpus(
    input_dirs: list[Path], out_dir: Path, seed_hashes: set[str] | None = None
) -> tuple[FilterStats, set[str]]:
    """Clean every shard directory for one language into a single output directory.

    Incremental by design: passing ``seed_hashes`` (the previous run's returned
    hash set, persisted as ``text_hashes.txt``) makes this call additive rather than
    a full rebuild -- new shards are appended to ``out_dir`` (via
    :class:`~.sources.ShardWriter`'s existing continue-from-next-shard behaviour) and
    documents already represented in a prior run's hashes are skipped as duplicates
    rather than re-emitted. This is what makes it safe to delete ``raw_public`` shards
    after they have been folded into ``clean/`` once: a later call that only supplies
    the newly-collected increment in ``input_dirs``, seeded with the old hashes, still
    produces a correct, complete ``clean/`` -- the previously-cleaned content is not
    lost even though its raw source is gone. Omitting ``seed_hashes`` reprocesses
    ``input_dirs`` from scratch, appending on top of whatever ``out_dir`` already
    contains; pass a fresh/empty ``out_dir`` for a true first-time clean.

    Args:
        input_dirs: Shard directories to read, e.g. the scraped and downloaded ones.
            On an incremental run this should be *only the newly-collected* shards,
            not ones already folded into ``out_dir`` in a previous call.
        out_dir: Destination for cleaned shards. New shards are appended after
            whatever is already there.
        seed_hashes: ``text_sha256`` values already represented in ``out_dir`` from
            a previous run, so cross-run duplicates are caught. ``None`` starts empty.

    Returns:
        ``(stats, hashes)`` where ``hashes`` is the *complete* set of emitted
        ``text_sha256`` values (seeded + new), meant to be persisted as
        ``text_hashes.txt`` and passed back in as ``seed_hashes`` next time.
    """
    out_dir = Path(out_dir)
    stats = FilterStats()
    seen: set[str] = set(seed_hashes) if seed_hashes else set()

    def stream() -> Iterator[Document]:
        for directory in input_dirs:
            yield from read_documents(Path(directory))

    with ShardWriter(out_dir) as writer:
        for doc in clean_documents(stream(), stats, seen):
            writer.write(doc)

    return stats, seen
