"""Phase 1 data collection CLI.

Stages are run independently so each can be resumed or re-run on its own::

    python -m data_collection.collect --lang nepali --stage scrape
    python -m data_collection.collect --lang hindi  --stage public --target-tokens 375000000

``scrape`` gathers the manually-collected portion of the corpus (>=20% of final
training tokens, per the assignment); ``public`` streams the downloaded portion from
AI4Bharat Sangraha. Both write the same :class:`~.common.sources.Document` schema into
``<data_root>/<lang>/``, which is what makes the required manual-vs-downloaded token
table a single groupby.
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

    Idempotent: it is a pure function of the raw shards, so it is safe to re-run as
    the crawl collects more data.
    """
    from .common.clean import clean_corpus
    from .common.stats import write_json

    root = data_root() / lang
    stats, hashes = clean_corpus(
        [root / "raw_manual", root / "raw_public"], root / "clean"
    )
    write_json(stats.as_dict(), root / "clean_stats.json")
    (root / "text_hashes.txt").write_text("\n".join(sorted(hashes)), encoding="utf-8")

    print(
        f"[{lang}] cleaned {stats.after_dedup:,} of {stats.input_docs:,} documents "
        f"({stats.output_bytes / 1e6:.0f} MB, ~{stats.output_bytes / 3.5 / 1e6:.0f}M "
        f"est. tokens)",
        flush=True,
    )
    for method, count in sorted(stats.per_method.items()):
        print(f"    {method}: {count:,} docs")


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
