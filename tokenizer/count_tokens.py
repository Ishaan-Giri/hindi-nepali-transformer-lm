"""Recount corpus size in real tokens using the trained tokenizer.

Every token figure reported in Phase 1 has to come from here. Two reasons:

* The counts AI4Bharat publish for Sangraha were produced with *their* tokenizer, not
  ours. Quoting them would misstate our corpus size, typically by 10-20%.
* The pre-tokenizer ``bytes / 3.5`` estimate used to steer collection is only a
  planning aid, accurate to maybe ±30%.

This is also what substantiates the ≥20% manual requirement: the assignment defines it
as a fraction of *final training tokens*, so it can only be checked once the tokenizer
exists and the training split is fixed.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import sentencepiece as spm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_collection.common.sources import read_documents  # noqa: E402


@dataclass
class TokenCounts:
    """Real token totals for one split, broken down the way the report needs them."""

    split: str
    docs: int = 0
    tokens: int = 0
    chars: int = 0
    n_bytes: int = 0
    words: int = 0
    tokens_by_method: dict[str, int] = field(default_factory=dict)
    tokens_by_source: dict[str, int] = field(default_factory=dict)
    docs_by_method: dict[str, int] = field(default_factory=dict)

    @property
    def manual_fraction(self) -> float:
        """Share of tokens collected manually -- the assignment's >=20% requirement."""
        manual = self.tokens_by_method.get("manual_scrape", 0)
        return manual / self.tokens if self.tokens else 0.0

    @property
    def fertility(self) -> float:
        """Tokens per whitespace word."""
        return self.tokens / self.words if self.words else 0.0

    @property
    def chars_per_token(self) -> float:
        """Average characters per token."""
        return self.chars / self.tokens if self.tokens else 0.0

    def as_dict(self) -> dict:
        """Return a JSON-serializable view including the derived ratios."""
        return asdict(self) | {
            "manual_fraction": self.manual_fraction,
            "fertility": self.fertility,
            "chars_per_token": self.chars_per_token,
        }


def count_split(model_path: Path, shard_dir: Path, split: str) -> TokenCounts:
    """Tokenize every document in a split and accumulate real token counts.

    Args:
        model_path: Trained SentencePiece ``.model`` for this language.
        shard_dir: Directory of shards for the split.
        split: Split name, recorded on the result.

    Returns:
        Populated :class:`TokenCounts`.
    """
    processor = spm.SentencePieceProcessor(model_file=str(model_path))
    counts = TokenCounts(split=split)

    batch: list[str] = []
    meta: list[tuple[str, str]] = []

    def flush() -> None:
        """Tokenize the pending batch and fold it into the totals."""
        if not batch:
            return
        for ids, (method, source) in zip(processor.encode(batch), meta):
            n = len(ids)
            counts.tokens += n
            counts.tokens_by_method[method] = counts.tokens_by_method.get(method, 0) + n
            counts.tokens_by_source[source] = counts.tokens_by_source.get(source, 0) + n
        batch.clear()
        meta.clear()

    for doc in read_documents(shard_dir):
        counts.docs += 1
        counts.chars += doc.n_chars
        counts.n_bytes += doc.n_bytes
        counts.words += len(doc.text.split())
        counts.docs_by_method[doc.collection_method] = (
            counts.docs_by_method.get(doc.collection_method, 0) + 1
        )
        batch.append(doc.text)
        meta.append((doc.collection_method, doc.source))
        if len(batch) >= 1000:  # batching keeps SentencePiece calls efficient
            flush()
    flush()
    return counts


def top_tokens(model_path: Path, shard_dir: Path, limit: int = 50, max_docs: int = 50_000) -> dict:
    """Compute token-frequency statistics for the tokenizer report.

    Args:
        model_path: Trained ``.model`` file.
        shard_dir: Shards to sample from.
        limit: How many of the most frequent tokens to return.
        max_docs: Cap on documents sampled, to keep this fast on a large corpus.

    Returns:
        Dictionary with the top tokens, hapax count, and the full frequency list
        needed for a Zipf plot.
    """
    processor = spm.SentencePieceProcessor(model_file=str(model_path))
    counter: Counter[int] = Counter()

    for index, doc in enumerate(read_documents(shard_dir)):
        if index >= max_docs:
            break
        counter.update(processor.encode(doc.text))

    frequencies = sorted(counter.values(), reverse=True)
    return {
        "distinct_tokens_seen": len(counter),
        "vocab_size": processor.get_piece_size(),
        "coverage": len(counter) / processor.get_piece_size(),
        "hapax_count": sum(1 for c in counter.values() if c == 1),
        "top_tokens": [
            {"piece": processor.id_to_piece(i), "count": c}
            for i, c in counter.most_common(limit)
        ],
        "frequencies": frequencies,
    }


def tokenization_examples(model_path: Path, shard_dir: Path, n: int = 8) -> list[dict]:
    """Return worked tokenization examples on real sentences from the corpus.

    The assignment asks for these explicitly. Sentences are taken from the corpus
    itself rather than invented, so they show how the tokenizer behaves on the text it
    was actually trained for.
    """
    processor = spm.SentencePieceProcessor(model_file=str(model_path))
    examples = []
    for doc in read_documents(shard_dir):
        for line in doc.text.split("\n"):
            sentence = line.strip()
            if not 40 <= len(sentence) <= 160:
                continue
            pieces = processor.encode(sentence, out_type=str)
            examples.append(
                {
                    "text": sentence,
                    "pieces": pieces,
                    "n_tokens": len(pieces),
                    "n_words": len(sentence.split()),
                    "fertility": len(pieces) / max(1, len(sentence.split())),
                }
            )
            break
        if len(examples) >= n:
            break
    return examples


def main() -> None:
    """Recount one language's splits and write ``token_counts.json``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", required=True, choices=("hindi", "nepali"))
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--splits-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    report = {"lang": args.lang, "model": str(args.model), "splits": {}}
    for split in ("train", "val", "test"):
        shard_dir = args.splits_root / split
        if not shard_dir.exists():
            continue
        counts = count_split(args.model, shard_dir, split)
        report["splits"][split] = counts.as_dict()
        print(
            f"[{args.lang}/{split}] {counts.docs:,} docs  {counts.tokens:,} tokens  "
            f"manual={counts.manual_fraction:.1%}  "
            f"fertility={counts.fertility:.3f}",
            flush=True,
        )

    train = report["splits"].get("train")
    if train:
        report["manual_fraction_train"] = train["manual_fraction"]
        report["meets_20pct_manual"] = train["manual_fraction"] >= 0.20

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
