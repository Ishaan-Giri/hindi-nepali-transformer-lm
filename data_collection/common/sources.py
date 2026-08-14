"""Document schema and append-safe JSONL shard I/O.

Every document in the project -- whether scraped by hand or streamed from a public
corpus -- is stored as one :class:`Document` per line of a JSONL shard. Using a single
schema for both collection methods is what makes the assignment's required
"manual vs downloaded" token table a one-line groupby over ``collection_method``.

Shards are written as plain JSONL while open and gzipped only once sealed. A gzip
stream killed mid-write is unreadable; a plain JSONL file loses at most its trailing
line, which :func:`read_documents` tolerates.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Iterator

#: Documents per shard before it is sealed and gzipped.
SHARD_SIZE = 50_000

#: Marks a document collected by our own scraper (counts toward the >=20% manual floor).
MANUAL = "manual_scrape"
#: Marks a document streamed from a public corpus such as AI4Bharat Sangraha.
DOWNLOADED = "downloaded"


@dataclass(frozen=True)
class Document:
    """A single text document plus the provenance needed for Phase 1 reporting.

    Attributes:
        doc_id: Stable 16-hex-char id, derived from the source URL where one exists
            and otherwise from the text, so re-running collection is idempotent.
        text: Document text. Raw at collection time; NFC-normalized after cleaning.
        source: Domain for scraped documents, or the corpus name for downloaded ones.
        collection_method: Either :data:`MANUAL` or :data:`DOWNLOADED`.
        n_chars: Length in Unicode codepoints.
        n_bytes: Length in UTF-8 bytes. Used for the pre-tokenizer token estimate,
            since Devanagari averages roughly 3.5 bytes per token.
        text_sha256: Full hex digest of the text, used for exact dedup within a corpus
            and for proving the two corpora share no documents.
    """

    doc_id: str
    text: str
    source: str
    collection_method: str
    n_chars: int
    n_bytes: int
    text_sha256: str

    @classmethod
    def create(
        cls, text: str, source: str, collection_method: str, url: str | None = None
    ) -> "Document":
        """Build a Document, computing every derived field from ``text``.

        Args:
            text: The document text.
            source: Domain name, or corpus name for downloaded documents.
            collection_method: :data:`MANUAL` or :data:`DOWNLOADED`.
            url: Source URL if the document was scraped. When given it seeds
                ``doc_id`` so the same URL always yields the same id.

        Returns:
            A fully populated, frozen Document.
        """
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        seed = url if url is not None else text
        return cls(
            doc_id=hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16],
            text=text,
            source=source,
            collection_method=collection_method,
            n_chars=len(text),
            n_bytes=len(text.encode("utf-8")),
            text_sha256=digest,
        )

    def to_json_line(self) -> str:
        """Serialize to one JSON line (no trailing newline)."""
        return json.dumps(asdict(self), ensure_ascii=False)


class ShardWriter:
    """Append-safe JSONL shard writer that seals and gzips full shards.

    Resumes by continuing after the highest-numbered existing shard, so re-running
    a collection stage never overwrites earlier output. Use as a context manager::

        with ShardWriter(Path("data/hindi/raw")) as w:
            w.write(doc)
    """

    def __init__(self, out_dir: Path, shard_size: int = SHARD_SIZE) -> None:
        """Open a writer over ``out_dir``, creating it if needed.

        Args:
            out_dir: Directory to hold ``part-NNNNN.jsonl[.gz]`` files.
            shard_size: Documents per shard before sealing.
        """
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.shard_size = shard_size
        self._index = self._next_shard_index()
        self._handle = None
        self._count = 0
        self.docs_written = 0

    def _next_shard_index(self) -> int:
        """Return the first unused shard index, so we append rather than clobber."""
        used = [
            int(p.name.split("-")[1].split(".")[0])
            for p in self.out_dir.glob("part-*.jsonl*")
        ]
        return max(used) + 1 if used else 0

    def _open(self) -> None:
        """Open the current shard for appending."""
        path = self.out_dir / f"part-{self._index:05d}.jsonl"
        self._handle = path.open("a", encoding="utf-8")
        self._count = 0

    def write(self, doc: Document) -> None:
        """Append one document, sealing the shard once it is full."""
        if self._handle is None:
            self._open()
        self._handle.write(doc.to_json_line() + "\n")
        self._count += 1
        self.docs_written += 1
        if self._count >= self.shard_size:
            self.seal()

    def flush(self) -> None:
        """Flush buffered writes and fsync to disk.

        Callers must flush *before* recording a URL as done, so that a crash can only
        ever cause a refetch and never a silently dropped document.
        """
        if self._handle is not None:
            self._handle.flush()
            os.fsync(self._handle.fileno())

    def seal(self) -> None:
        """Close the current shard, gzip it, and advance to the next index."""
        if self._handle is None:
            return
        self.flush()
        path = Path(self._handle.name)
        self._handle.close()
        self._handle = None
        if path.stat().st_size > 0:
            with path.open("rb") as src, gzip.open(f"{path}.gz", "wb") as dst:
                dst.writelines(src)
            path.unlink()
        self._index += 1
        self._count = 0

    def __enter__(self) -> "ShardWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.seal()


def read_documents(shard_dir: Path) -> Iterator[Document]:
    """Yield every Document in a shard directory, tolerating a torn trailing line.

    Reads plain and gzipped shards in filename order. A shard whose last line was
    truncated by a crash is not an error: the malformed line is skipped.

    Args:
        shard_dir: Directory containing ``part-*.jsonl`` / ``part-*.jsonl.gz``.

    Yields:
        Each stored Document.
    """
    shard_dir = Path(shard_dir)
    if not shard_dir.exists():
        return
    for path in sorted(shard_dir.glob("part-*.jsonl*")):
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield Document(**json.loads(line))
                except (json.JSONDecodeError, TypeError):
                    # Torn final line from an interrupted run; nothing follows it.
                    continue


def write_documents(shard_dir: Path, docs: Iterable[Document]) -> int:
    """Write documents to a fresh set of shards and return the count written."""
    with ShardWriter(shard_dir) as writer:
        for doc in docs:
            writer.write(doc)
        return writer.docs_written
