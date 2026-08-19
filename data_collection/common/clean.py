"""Unicode normalization, quality filtering, and deduplication.

Implements the four preprocessing steps the assignment requires -- normalize Unicode,
remove invalid and duplicate data, and record the statistics needed to describe the
cleaning in prose -- as a single streaming pass so a multi-GB corpus never has to be
held in memory.

Two dedup layers run, in order: a repetition filter (drops documents where the same
paragraph or word n-gram is repeated far more than normal prose would, independent of
any other document -- catches templated/boilerplate pages the length and script filters
cannot see, since they only look at the *ratio* of letters, not repeated structure), and
after exact SHA-256 dedup, a MinHash/LSH near-duplicate pass across documents (catches
wire-service reprints and near-identical Sangraha entries that exact hashing misses
because they differ by a dateline, a byline, or a few edited words).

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

import hashlib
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

#: Word n-gram size for the repetition filter. 3-grams catch a repeated short phrase
#: ("शेयर करें शेयर करें ...") without being so long that ordinary prose with a common
#: 2-word collocation starts triggering it.
REPETITION_NGRAM = 3

#: Reject a document if any single word n-gram accounts for more than this share of
#: all n-grams in the document -- a templated share-bar, byline block, or scraped
#: table repeated across the page, not natural language.
MAX_NGRAM_REPETITION_RATIO = 0.20

#: Reject a document if its most-repeated paragraph (split on blank lines) accounts
#: for more than this share of all paragraphs -- catches a boilerplate block
#: (cookie notice, "related articles" list) duplicated many times on one page.
MAX_PARAGRAPH_REPETITION_RATIO = 0.30

#: A document needs at least this many paragraphs before the paragraph-repetition
#: check applies; a two-paragraph article can trivially have one paragraph repeat
#: "twice" without that meaning anything.
MIN_PARAGRAPHS_FOR_REPETITION_CHECK = 4

#: MinHash signature length (number of hash functions). 128 is the standard choice
#: in near-dedup pipelines (e.g. CCNet, RefinedWeb): the standard error of the
#: Jaccard estimate scales as ~1/sqrt(k), and 128 keeps that error under ~9% while
#: still being cheap to compute and store per document.
MINHASH_PERMUTATIONS = 128

#: LSH banding: b=16 bands of r=8 rows each (16*8=128, matching MINHASH_PERMUTATIONS).
#: The probability two documents become dedup candidates is 1-(1-s**r)**b, which for
#: this (b, r) crosses 50% around Jaccard similarity s ≈ (1/b)**(1/r) ≈ 0.72 -- close
#: enough to "the same article, lightly edited" to catch wire-service reprints without
#: also flagging two unrelated articles that merely share common phrasing.
LSH_BANDS = 16
LSH_ROWS_PER_BAND = 8

#: Word shingle size for MinHash near-dedup. Matches REPETITION_NGRAM's granularity;
#: shorter shingles would make unrelated documents look more similar than they are
#: (any two Hindi news articles share plenty of common 2-word phrases).
MINHASH_SHINGLE_SIZE = 3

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
    after_repetition: int = 0
    after_dedup: int = 0
    after_near_dedup: int = 0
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


def _word_ngrams(words: list[str], n: int) -> list[tuple[str, ...]]:
    """Return every contiguous ``n``-word tuple in ``words``, in order."""
    if len(words) < n:
        return []
    return [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]


def is_repetitive(text: str) -> bool:
    """Detect templated or boilerplate text via n-gram and paragraph repetition.

    Two independent checks, either of which is enough to reject a document:

    * **Word n-gram repetition.** If one :data:`REPETITION_NGRAM`-word phrase makes up
      more than :data:`MAX_NGRAM_REPETITION_RATIO` of all n-grams in the document, the
      text is almost certainly a repeated UI fragment ("शेयर करें" share-bar, a
      copy-pasted disclaimer) rather than prose -- ordinary writing does not repeat a
      3-word phrase a fifth of the time.
    * **Paragraph repetition.** If one paragraph (split on the blank lines
      :func:`normalize` already collapsed to ``\\n\\n``) makes up more than
      :data:`MAX_PARAGRAPH_REPETITION_RATIO` of all paragraphs, on a document with
      enough paragraphs for that to be meaningful, it is a duplicated boilerplate block
      (cookie notice, "related articles" list) rather than repeated argument in genuine
      prose.

    Args:
        text: Normalized document text.

    Returns:
        ``True`` if the document should be dropped as templated/repetitive.
    """
    words = text.split()
    ngrams = _word_ngrams(words, REPETITION_NGRAM)
    if ngrams:
        counts: dict[tuple[str, ...], int] = {}
        for gram in ngrams:
            counts[gram] = counts.get(gram, 0) + 1
        if max(counts.values()) / len(ngrams) > MAX_NGRAM_REPETITION_RATIO:
            return True

    paragraphs = [p for p in text.split("\n\n") if p.strip()]
    if len(paragraphs) >= MIN_PARAGRAPHS_FOR_REPETITION_CHECK:
        para_counts: dict[str, int] = {}
        for para in paragraphs:
            para_counts[para] = para_counts.get(para, 0) + 1
        if max(para_counts.values()) / len(paragraphs) > MAX_PARAGRAPH_REPETITION_RATIO:
            return True

    return False


def word_shingles(text: str, k: int = MINHASH_SHINGLE_SIZE) -> set[tuple[str, ...]]:
    """Return the set of contiguous ``k``-word shingles in ``text``.

    The MinHash/LSH near-dedup pipeline compares documents as sets of these shingles
    rather than raw text, following the standard shingling + Jaccard-similarity
    construction: two documents are considered near-duplicates when they share most of
    their k-word windows, which survives small edits (a changed byline, a swapped
    adjective) far better than comparing whole-document hashes.

    Args:
        text: Normalized document text.
        k: Shingle length in words.

    Returns:
        The set of distinct k-word shingles, empty if the document has fewer than
        ``k`` words.
    """
    return set(_word_ngrams(text.split(), k))


#: A large Mersenne prime (2^61 - 1), used as the modulus for MinHash's universal hash
#: family so hash values stay well-distributed regardless of the input hash's range.
_MERSENNE_PRIME = (1 << 61) - 1

#: Shingle hashes and the (a, b) coefficients are all masked/drawn to fit in 32 bits,
#: not the full 61-bit range _MERSENNE_PRIME implies. This is what keeps the numpy
#: implementation both vectorized and overflow-safe: with a, b, h all < 2**32, the
#: product a*h is < 2**64 and fits exactly in an unsigned 64-bit accumulator with no
#: intermediate overflow, so the hot loop can run in native numpy (uint64) rather than
#: falling back to Python-object arithmetic, which would be no faster than a plain
#: Python loop. 32 bits of hash entropy (4 billion buckets) is still far more than
#: enough to make a shingle-hash collision negligible at this corpus's document counts.
_HASH_MASK_32 = (1 << 32) - 1


def _stable_shingle_hash(shingle: tuple[str, ...]) -> int:
    """Hash a word shingle to a 32-bit int, stable across processes.

    Python's built-in ``hash()`` salts string hashing with a random per-process seed
    (``PYTHONHASHSEED``) unless that env var is pinned, so two runs of the cleaning
    pipeline in separate processes would compute different MinHash signatures for the
    same document -- silently breaking the reproducibility this module's signatures are
    supposed to guarantee. SHA-256 has no such per-process randomization.
    """
    digest = hashlib.sha256("\x1f".join(shingle).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def _permutations(num_perm: int, seed: int = 1) -> "np.ndarray":
    """Return ``num_perm`` deterministic ``(a, b)`` coefficient pairs for MinHash.

    A fixed seed makes signatures reproducible across runs -- two runs of the cleaning
    pipeline over the same input must find the same near-duplicates, or the corpus
    would not be reproducible from the manifest the way the rest of this pipeline is.
    Cached per ``num_perm`` since every document in a run uses the same coefficients;
    recomputing them per document would be wasted work at corpus scale.

    Returns:
        A ``(num_perm, 2)`` int64 array; column 0 is ``a``, column 1 is ``b``.
    """
    cached = _permutations_cache.get(num_perm)
    if cached is not None:
        return cached

    import numpy as np

    rng = np.random.default_rng(seed)
    a = rng.integers(1, _HASH_MASK_32, size=num_perm, dtype=np.uint64)
    b = rng.integers(0, _HASH_MASK_32, size=num_perm, dtype=np.uint64)
    coefficients = np.stack([a, b], axis=1)
    _permutations_cache[num_perm] = coefficients
    return coefficients


_permutations_cache: dict[int, "np.ndarray"] = {}


def minhash_signature(
    shingles: set[tuple[str, ...]], num_perm: int = MINHASH_PERMUTATIONS
) -> tuple[int, ...]:
    """Compute a MinHash signature over a shingle set.

    For each of ``num_perm`` independent hash functions, the signature keeps the
    minimum hash value seen across all shingles. This is the standard MinHash
    construction: for two documents A and B, the probability that a single hash
    function's minimum agrees between them is exactly their Jaccard similarity
    ``|A∩B| / |A∪B|``, so the *fraction* of the ``num_perm`` positions that agree is an
    unbiased estimator of Jaccard similarity without ever comparing the shingle sets
    directly.

    Each of the ``num_perm`` hash functions is one instance of the universal hash
    family ``(a * x + b) mod p`` over a fixed large prime ``p``, seeded so results are
    reproducible across runs -- not a cryptographic hash, since MinHash only needs
    hash values to be independent and uniform, not collision-resistant.

    Implemented with numpy rather than a pure-Python loop: for ``S`` shingles and
    ``num_perm`` hash functions the naive version is ``S * num_perm`` scalar Python
    modular-arithmetic operations per document, which measured at roughly 2.5ms/doc on
    this project's dev machine -- fine in isolation, but multiplied across ~1-1.4M
    documents per language that is 40+ minutes of single-threaded work for this one
    step alone, on a machine already tight on time and RAM (see the RAM/disk notes in
    CLAUDE.md). Broadcasting ``(a*h+b) % p`` as one ``(num_perm, S)`` array and taking
    ``min`` along the shingle axis does the same computation as one vectorized
    operation instead of ``S`` Python-level loop iterations per document.

    Args:
        shingles: A document's shingle set, from :func:`word_shingles`.
        num_perm: Number of hash functions (signature length).

    Returns:
        A tuple of ``num_perm`` integers; empty-shingle-set documents get a signature
        of all-``_MERSENNE_PRIME`` sentinels, which will simply never collide with a
        real document's signature in LSH banding.
    """
    if not shingles:
        return (_MERSENNE_PRIME,) * num_perm

    import numpy as np

    hashed = np.fromiter(
        (_stable_shingle_hash(s) for s in shingles),
        dtype=np.uint64,
        count=len(shingles),
    )
    coefficients = _permutations(num_perm)
    a = coefficients[:, 0][:, None]  # (num_perm, 1)
    b = coefficients[:, 1][:, None]  # (num_perm, 1)
    # (num_perm, 1) * (1, S) broadcasts to (num_perm, S). a, b, hashed are all < 2**32,
    # so a*h < 2**64 and never overflows uint64 before the modulus reduces it.
    products = (a * hashed[None, :] + b) % _MERSENNE_PRIME
    signature = products.min(axis=1)
    return tuple(int(x) for x in signature)


class LSHIndex:
    """Locality-sensitive hashing index for near-duplicate MinHash signatures.

    Bands a MinHash signature into :data:`LSH_BANDS` groups of
    :data:`LSH_ROWS_PER_BAND` rows and hashes each band. Two documents are compared
    directly only if at least one band hashes identically, which is what makes this
    sub-quadratic: instead of comparing every pair of documents (``O(n^2)``), only
    documents that land in the same bucket for some band are ever compared, and a
    well-chosen (bands, rows) split makes that a small fraction of all pairs once a
    corpus reaches hundreds of thousands of documents.

    Each band's ``rows_per_band``-int tuple is collapsed to a single Python ``int``
    (via ``hash``) before being used as a bucket key, and each bucket stores only a
    single sentinel rather than a growing list of every ``doc_id`` that ever landed
    there -- :meth:`is_duplicate` only needs to know *whether* the bucket is occupied,
    never *by which* documents, so keeping a full member list would be pure memory
    waste at corpus scale (millions of documents x 16 bands each). This matters
    concretely on this project's dev machine: an earlier version that kept the raw
    8-int tuple key and a growing doc_id list per bucket was estimated at ~8KB/document
    across all bands, which would have meant 8-11GB just for the index on Nepali's
    ~1.4M documents -- on a 13GB, no-swap machine (see the RAM notes in CLAUDE.md),
    that risks an OOM kill during the one pass that has to hold the whole corpus's
    signatures in memory at once. This design keeps it to two 8-byte ints per band per
    document (the hashed key and a placeholder value), an order of magnitude smaller.

    Not thread-safe; used single-threaded within one language's cleaning pass.
    """

    def __init__(
        self, bands: int = LSH_BANDS, rows_per_band: int = LSH_ROWS_PER_BAND
    ) -> None:
        """Create an empty index.

        Args:
            bands: Number of bands to split each signature into.
            rows_per_band: Rows (hash values) per band.
        """
        self.bands = bands
        self.rows_per_band = rows_per_band
        self._buckets: list[set[int]] = [set() for _ in range(bands)]

    def _band_hashes(self, signature: tuple[int, ...]) -> list[int]:
        """Collapse each band of a signature into one hashable integer.

        Uses SHA-256 rather than Python's built-in ``hash()``: the signature values
        are ints (stable under ``hash()`` regardless of ``PYTHONHASHSEED``), but
        :func:`minhash_signature` upstream used to depend on ``hash()`` of Devanagari
        shingle strings, which *is* seed-randomized -- fixed there via
        :func:`_stable_shingle_hash`. This is fixed the same way for consistency and so
        no part of the near-dedup path depends on process-local hash randomization.
        """
        width = self.rows_per_band
        return [
            int.from_bytes(
                hashlib.sha256(
                    ",".join(map(str, signature[i * width : (i + 1) * width])).encode(
                        "ascii"
                    )
                ).digest()[:8],
                "big",
            )
            for i in range(self.bands)
        ]

    def is_duplicate(self, doc_id: str, signature: tuple[int, ...]) -> bool:
        """Check whether any already-indexed document shares a band with this one.

        Does not insert ``doc_id`` -- call :meth:`insert` afterward once the caller
        has decided to keep the document, so a document that turns out to be a
        near-duplicate of something already rejected does not itself become a false
        anchor for further comparisons. ``doc_id`` is accepted for symmetry with
        :meth:`insert` and to keep the call sites self-documenting, but this
        space-saving index does not actually record *which* document occupied a
        bucket -- only that one did.

        Args:
            doc_id: Candidate document's id (unused; see above).
            signature: The candidate's MinHash signature.

        Returns:
            ``True`` if this document bands together with any previously inserted
            document (a near-duplicate candidate), else ``False``.
        """
        return any(h in bucket for h, bucket in zip(self._band_hashes(signature), self._buckets))

    def insert(self, doc_id: str, signature: tuple[int, ...]) -> None:
        """Add a document's signature to every band bucket it belongs to."""
        for band_index, h in enumerate(self._band_hashes(signature)):
            self._buckets[band_index].add(h)


def clean_documents(
    docs: Iterable[Document],
    stats: FilterStats,
    seen: set[str],
    lsh: LSHIndex | None = None,
) -> Iterator[Document]:
    """Normalize, filter and dedup a document stream, updating ``stats`` in place.

    Args:
        docs: Input documents.
        stats: Accumulator mutated as documents pass or fail each stage.
        seen: Hashes already emitted. Shared across all input directories for a
            language so a document appearing in both the scraped and downloaded
            portions is kept only once. Mutated in place.
        lsh: Near-duplicate index, mutated in place. ``None`` disables the
            MinHash/LSH pass (only exact dedup runs), which callers that need to
            reproduce Phase 1's original behavior exactly can rely on; a fresh
            :class:`LSHIndex` opts into it.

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

        if is_repetitive(text):
            continue
        stats.after_repetition += 1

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

        if lsh is not None:
            signature = minhash_signature(word_shingles(text))
            if lsh.is_duplicate(cleaned.doc_id, signature):
                continue
            lsh.insert(cleaned.doc_id, signature)
        stats.after_near_dedup += 1

        stats.output_chars += cleaned.n_chars
        stats.output_bytes += cleaned.n_bytes
        stats.per_source[cleaned.source] = stats.per_source.get(cleaned.source, 0) + 1
        stats.per_method[cleaned.collection_method] = (
            stats.per_method.get(cleaned.collection_method, 0) + 1
        )
        yield cleaned


def clean_corpus(
    input_dirs: list[Path],
    out_dir: Path,
    seed_hashes: set[str] | None = None,
    near_dedup: bool = True,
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

    The MinHash/LSH near-duplicate index is intentionally *not* made incremental the
    way exact-hash dedup is: it is rebuilt from scratch every call (empty ``LSHIndex``),
    so a full re-clean is required to catch near-duplicates between an old batch and a
    newly-added one. This matches how this function has actually been used so far --
    full reprocessing after each collection top-up, never a true incremental append --
    and keeps the near-dedup index from being yet another piece of cross-run state to
    persist and restore correctly.

    Args:
        input_dirs: Shard directories to read, e.g. the scraped and downloaded ones.
            On an incremental run this should be *only the newly-collected* shards,
            not ones already folded into ``out_dir`` in a previous call.
        out_dir: Destination for cleaned shards. New shards are appended after
            whatever is already there.
        seed_hashes: ``text_sha256`` values already represented in ``out_dir`` from
            a previous run, so cross-run duplicates are caught. ``None`` starts empty.
        near_dedup: Whether to run the MinHash/LSH near-duplicate pass in addition to
            exact-hash dedup. Defaults on; set ``False`` to reproduce the original
            Phase 1 behavior (exact dedup only) for comparison.

    Returns:
        ``(stats, hashes)`` where ``hashes`` is the *complete* set of emitted
        ``text_sha256`` values (seeded + new), meant to be persisted as
        ``text_hashes.txt`` and passed back in as ``seed_hashes`` next time.
    """
    out_dir = Path(out_dir)
    stats = FilterStats()
    seen: set[str] = set(seed_hashes) if seed_hashes else set()
    lsh = LSHIndex() if near_dedup else None

    def stream() -> Iterator[Document]:
        for directory in input_dirs:
            yield from read_documents(Path(directory))

    with ShardWriter(out_dir) as writer:
        for doc in clean_documents(stream(), stats, seen, lsh):
            writer.write(doc)

    return stats, seen
