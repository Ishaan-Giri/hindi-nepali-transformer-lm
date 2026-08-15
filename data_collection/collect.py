"""Phase 1 data collection CLI.

Stages are run independently so each can be resumed or re-run on its own::

    python -m data_collection.collect --lang nepali --stage scrape
    python -m data_collection.collect --lang hindi  --stage public --target-tokens 375000000

``scrape`` and ``wikipedia`` both gather the manually-collected portion of the corpus
(>=20% of final training tokens, per the assignment) -- ``scrape`` from news sitemaps,
``wikipedia`` from each language's own Wikipedia via the MediaWiki API, which is far
faster per document and broadens the manual corpus beyond one genre (news). ``public``
streams the downloaded portion from AI4Bharat Sangraha. All three write the same
:class:`~.common.sources.Document` schema into ``<data_root>/<lang>/``, which is what
makes the required manual-vs-downloaded token table a single groupby.
"""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path

import yaml

from .common.scrape import DomainSpec, run_crawl

LANGUAGES = ("hindi", "nepali")

#: Sangraha language directory per project language. Verified against the dataset's
#: file tree: using ``data_dir="verified"`` alone streams all 22 languages mixed
#: together, which would violate the assignment's rule against concatenating corpora.
SANGRAHA_DIR = {"hindi": "verified/hin", "nepali": "verified/nep"}

#: Wikipedia subdomain code per project language (hi.wikipedia.org, ne.wikipedia.org).
WIKIPEDIA_LANG_CODE = {"hindi": "hi", "nepali": "ne"}


def data_root() -> Path:
    """Return the corpus root, overridable with ``DATA_ROOT`` (defaults to ``./data``)."""
    return Path(os.environ.get("DATA_ROOT", "data"))


def load_sources(lang: str) -> tuple[list[DomainSpec], int, float]:
    """Load ``sources_<lang>.yaml`` into domain specs and the language token target.

    Args:
        lang: ``hindi`` or ``nepali``.

    Returns:
        ``(domain_specs, target_tokens, bytes_per_token)``.
    """
    path = Path(__file__).parent / f"sources_{lang}.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    specs = [DomainSpec(**entry) for entry in config["domains"]]
    return specs, int(config["target_tokens"]), float(config["bytes_per_token"])


def stage_scrape(lang: str, target_tokens: int | None) -> None:
    """Run the sitemap-driven news crawl for one language.

    Resumable: URLs already recorded in ``done.txt`` are skipped, so re-running after
    an interruption continues rather than restarting.
    """
    specs, default_target, bytes_per_token = load_sources(lang)
    tokens = target_tokens if target_tokens is not None else default_target
    target_bytes = int(tokens * bytes_per_token)
    print(
        f"[{lang}] scrape target ~{tokens:,} tokens "
        f"(~{target_bytes / 1e6:.0f} MB of text) across {len(specs)} domains",
        flush=True,
    )
    state = asyncio.run(run_crawl(lang, specs, data_root(), target_bytes))
    print(
        f"[{lang}] scrape stopped: {state.docs:,} documents, "
        f"{state.bytes_collected / 1e6:.1f} MB "
        f"(~{state.bytes_collected / bytes_per_token / 1e6:.1f}M est. tokens)",
        flush=True,
    )


def stage_wikipedia(lang: str, target_tokens: int | None) -> None:
    """Ingest that language's Wikipedia into the manually-collected portion.

    Resumable: shares the same byte-budget accounting as ``scrape`` (both count
    ``raw_manual_news`` + ``raw_manual_wikipedia`` together, but write to their own
    separate directories -- see ``wikipedia.py``'s module docstring for why sharing
    one directory between concurrent collectors is unsafe), so running this after a
    partial news crawl tops up toward the same manual-collection target rather than
    adding to it on top.
    """
    from .common.wikipedia import run_wikipedia_ingest

    _, default_target, bytes_per_token = load_sources(lang)
    tokens = target_tokens if target_tokens is not None else default_target
    target_bytes = int(tokens * bytes_per_token)
    api_lang_code = WIKIPEDIA_LANG_CODE[lang]
    print(
        f"[{lang}] wikipedia ({api_lang_code}.wikipedia.org) target ~{tokens:,} "
        f"tokens (~{target_bytes / 1e6:.0f} MB of text, shared with scrape's manual "
        "budget)",
        flush=True,
    )
    state = asyncio.run(
        run_wikipedia_ingest(lang, api_lang_code, data_root(), target_bytes)
    )
    print(
        f"[{lang}] wikipedia stopped: {state.docs:,} documents this run, "
        f"{state.bytes_collected / 1e6:.1f} MB total manual "
        f"(~{state.bytes_collected / bytes_per_token / 1e6:.1f}M est. tokens)",
        flush=True,
    )


def stage_public(lang: str, target_tokens: int | None) -> None:
    """Stream the downloaded portion of the corpus from Sangraha."""
    from .common.public import ingest_sangraha

    _, manual_target, bytes_per_token = load_sources(lang)
    # Public portion fills the remainder of the corpus target, plus ~15% buffer:
    # cleaning removes ~1% of raw documents, and the real tokenizer's fertility can
    # land on either side of the 3.5-bytes/token planning estimate used here, so
    # stopping exactly at 500M raw risks landing under 500M *real* tokens after the
    # recount in tokenizer/count_tokens.py. Only the public side is padded, since
    # padding manual would mean crawling for its own sake past the >=20% requirement.
    default_target = int((500_000_000 - manual_target) * 1.15)
    tokens = target_tokens if target_tokens is not None else default_target
    ingest_sangraha(
        lang=lang,
        data_dir=SANGRAHA_DIR[lang],
        out_dir=data_root() / lang / "raw_public",
        target_bytes=int(tokens * bytes_per_token),
    )


def stage_clean(lang: str) -> None:
    """Normalize, filter and deduplicate a language's raw shards into ``clean/``.

    Safe to re-run as more raw data is collected, *including* after raw_public has
    been deleted to reclaim disk once folded in: this seeds the dedup hash set from
    ``text_hashes.txt`` (written at the end of every run), so documents already in
    ``clean/`` from a prior run are recognized and skipped rather than needing their
    raw source to still be on disk. Only genuinely new raw content -- whatever
    currently exists under ``raw_manual_news``/``raw_manual_wikipedia``/
    ``raw_public`` -- gets appended.
    """
    from .common.clean import clean_corpus
    from .common.stats import write_json

    root = data_root() / lang
    hashes_path = root / "text_hashes.txt"
    seed_hashes = (
        set(hashes_path.read_text(encoding="utf-8").splitlines())
        if hashes_path.exists()
        else None
    )
    input_dirs = [
        d
        for d in (
            root / "raw_manual_news",
            root / "raw_manual_wikipedia",
            root / "raw_public",
        )
        if d.exists()
    ]
    stats, hashes = clean_corpus(input_dirs, root / "clean", seed_hashes=seed_hashes)
    write_json(stats.as_dict(), root / "clean_stats.json")
    hashes_path.write_text("\n".join(sorted(hashes)), encoding="utf-8")

    print(
        f"[{lang}] cleaned {stats.after_dedup:,} of {stats.input_docs:,} documents "
        f"this run ({stats.output_bytes / 1e6:.0f} MB newly added, "
        f"{len(hashes):,} total documents in clean/ across all runs)",
        flush=True,
    )
    for method, count in sorted(stats.per_method.items()):
        print(f"    {method}: {count:,} docs (this run)")


def stage_split(lang: str) -> None:
    """Partition the cleaned corpus into train/val/test and write the manifest."""
    from .common.split import split_corpus

    root = data_root() / lang
    manifest = split_corpus(
        clean_dir=root / "clean",
        out_root=root / "splits",
        manifest_path=Path(lang) / "data" / "splits.json",
    )
    for name, split in manifest["splits"].items():
        print(f"[{lang}/{name}] {split['docs']:,} docs, {split['bytes'] / 1e6:.1f} MB")


def stage_stats(lang: str) -> None:
    """Compute corpus statistics over the cleaned shards and write JSON."""
    from .common.stats import compute_corpus_stats, script_variant_counts, write_json

    root = data_root() / lang
    stats = compute_corpus_stats(lang, [root / "clean"])
    payload = stats.as_dict()
    payload["orthographic_variants"] = script_variant_counts([root / "clean"])
    write_json(payload, root / "corpus_stats.json")
    write_json(
        {"lengths": stats.length_histogram_sample}, root / "length_sample.json"
    )
    print(
        f"[{lang}] {stats.docs:,} docs, {stats.chars:,} chars, "
        f"~{stats.estimated_tokens / 1e6:.0f}M est. tokens, "
        f"manual~{stats.estimated_manual_fraction:.1%}"
    )


STAGES = {
    "scrape": lambda lang, target: stage_scrape(lang, target),
    "wikipedia": lambda lang, target: stage_wikipedia(lang, target),
    "public": lambda lang, target: stage_public(lang, target),
    "clean": lambda lang, target: stage_clean(lang),
    "split": lambda lang, target: stage_split(lang),
    "stats": lambda lang, target: stage_stats(lang),
}


def main() -> None:
    """Parse arguments and dispatch to the requested stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", required=True, choices=LANGUAGES)
    parser.add_argument("--stage", required=True, choices=tuple(STAGES))
    parser.add_argument(
        "--target-tokens",
        type=int,
        default=None,
        help="Override the stage's token target from sources_<lang>.yaml.",
    )
    args = parser.parse_args()
    STAGES[args.stage](args.lang, args.target_tokens)


if __name__ == "__main__":
    main()
