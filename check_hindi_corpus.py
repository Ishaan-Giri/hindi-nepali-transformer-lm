"""Ad-hoc check: clean + corpus_stats only, no split/tokenizer/figures/report.

Reuses the same clean_corpus / compute_corpus_stats functions build_phase1.py calls,
just stopping before the split/tokenizer stages -- for checking real (post-dedup)
token counts and manual fraction without paying for a full build.

    python check_hindi_corpus.py --lang hindi
"""

from __future__ import annotations

import argparse
from pathlib import Path

from data_collection.common.clean import clean_corpus
from data_collection.common.stats import compute_corpus_stats, write_json


def data_root() -> Path:
    import os

    return Path(os.environ.get("DATA_ROOT", "data"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", required=True)
    args = parser.parse_args()

    root = data_root() / args.lang
    input_dirs = [
        d
        for d in (
            root / "raw_manual_news",
            root / "raw_manual_wikipedia",
            root / "raw_public",
        )
        if d.exists()
    ]
    print(f"=== [{args.lang}] clean ===", flush=True)
    filters, hashes = clean_corpus(input_dirs, root / "clean")
    write_json(filters.as_dict(), root / "clean_stats.json")
    (root / "text_hashes.txt").write_text("\n".join(sorted(hashes)), encoding="utf-8")
    print(
        f"[{args.lang}] kept {filters.after_dedup:,} of {filters.input_docs:,} documents",
        flush=True,
    )

    print(f"=== [{args.lang}] corpus stats ===", flush=True)
    corpus = compute_corpus_stats(args.lang, [root / "clean"])
    write_json(corpus.as_dict(), root / "corpus_stats.json")

    print()
    print(f"docs: {corpus.docs:,}")
    print(f"bytes: {corpus.n_bytes:,}")
    print(f"estimated_tokens: {corpus.estimated_tokens:,}  (target ~500,000,000)")
    print(f"estimated_manual_fraction: {corpus.estimated_manual_fraction:.1%}  (need >=20%)")


if __name__ == "__main__":
    main()
