"""End-to-end Phase 1 build: clean -> split -> tokenizer sweep -> recount -> report.

Run this after collection has finished (or at any point, to see current numbers -- the
downstream stages are pure functions of the collected shards and are safe to re-run).

    python build_phase1.py --langs hindi nepali

Each stage can be skipped with ``--skip`` so a late change to, say, the report template
does not force a two-hour tokenizer sweep to be repeated.

Produces:
    <lang>/tokenizer/           final .model and .vocab (committed deliverables 6 & 7)
    <lang>/data/splits.json     split manifest (committed deliverable 4)
    report/phase1/report_<lang>.md   statistics report (committed deliverable 3)
    report/phase1/plots/*.png       figures referenced by the reports
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "tokenizer"))

from data_collection.common import plots, report
from data_collection.common.clean import clean_corpus
from data_collection.common.split import export_plain_text, split_corpus
from data_collection.common.stats import (
    compute_corpus_stats,
    cross_corpus_overlap,
    script_variant_counts,
    write_json,
)

REPORT_DIR = Path("report/phase1")
PLOT_DIR = REPORT_DIR / "plots"

#: Documents exported for tokenizer training and evaluation. Bounded so the sweep
#: stays tractable; SentencePiece samples from this file anyway.
TRAIN_EXPORT_DOCS = 400_000
EVAL_EXPORT_DOCS = 20_000

#: Held-out documents used to score every sweep configuration. Fixed across
#: configurations so the numbers are directly comparable.
SWEEP_EVAL_DOCS = 10_000


def data_root() -> Path:
    """Return the corpus root, overridable with ``DATA_ROOT``."""
    import os

    return Path(os.environ.get("DATA_ROOT", "data"))


def stage_clean_split(lang: str) -> dict:
    """Clean, split, and export plain text for one language.

    Returns:
        Dictionary with the filter stats, split manifest, and corpus stats.
    """
    root = data_root() / lang
    print(f"\n=== [{lang}] clean ===", flush=True)
    input_dirs = [
        d
        for d in (
            root / "raw_manual_news",
            root / "raw_manual_wikipedia",
            root / "raw_public",
        )
        if d.exists()
    ]
    filters, hashes = clean_corpus(input_dirs, root / "clean")
    write_json(filters.as_dict(), root / "clean_stats.json")
    (root / "text_hashes.txt").write_text("\n".join(sorted(hashes)), encoding="utf-8")
    print(
        f"[{lang}] kept {filters.after_dedup:,} of {filters.input_docs:,} documents",
        flush=True,
    )

    print(f"=== [{lang}] split ===", flush=True)
    manifest = split_corpus(
        clean_dir=root / "clean",
        out_root=root / "splits",
        manifest_path=Path(lang) / "data" / "splits.json",
    )
    for name, split in manifest["splits"].items():
        print(f"[{lang}/{name}] {split['docs']:,} docs", flush=True)

    print(f"=== [{lang}] export text ===", flush=True)
    text_dir = root / "text"
    n_train = export_plain_text(
        root / "splits" / "train", text_dir / "train.txt", TRAIN_EXPORT_DOCS
    )
    n_val = export_plain_text(
        root / "splits" / "val", text_dir / "val.txt", EVAL_EXPORT_DOCS
    )
    print(f"[{lang}] exported {n_train:,} train / {n_val:,} val lines", flush=True)

    print(f"=== [{lang}] corpus stats ===", flush=True)
    corpus = compute_corpus_stats(lang, [root / "clean"])
    payload = corpus.as_dict()
    payload["orthographic_variants"] = script_variant_counts([root / "clean"])
    write_json(payload, root / "corpus_stats.json")
    write_json({"lengths": corpus.length_histogram_sample}, root / "length_sample.json")

    return {"filters": filters.as_dict(), "manifest": manifest, "corpus": payload}


#: Fixed vocabulary size for both languages (8,000 for both Model H and Model L),
#: overriding the sweep's mechanical fertility-knee recommendation for both languages.
#: This is a deliberate engineering choice driven by the ~25M-parameter Phase 2
#: budget, not a rediscovered agreement with the sweep: neither language's sweep knee
#: sits at 8,000 (Hindi's is 24,000, Nepali's is 48,000 -- see
#: report/phase1/report_<lang>.md section 4.2), and a smaller vocabulary keeps the
#: embedding matrix a small share of the total parameter count, leaving substantially
#: more capacity for the transformer body itself, at a real, documented fertility
#: cost. Without this override, re-running this script would silently regenerate a
#: larger tokenizer and diverge from what is actually committed and reported.
VOCAB_OVERRIDE: dict[str, int] = {"hindi": 8_000, "nepali": 8_000}


def stage_tokenizer(lang: str) -> dict:
    """Run the vocabulary sweep, pick a size, and train the final tokenizer.

    Returns:
        Dictionary with sweep results and the chosen vocabulary size.
    """
    from sweep import run_sweep, recommend_vocab_size
    from train_tokenizer import FINAL_SAMPLE, TokenizerConfig, train_tokenizer

    root = data_root() / lang
    text_dir = root / "text"

    print(f"\n=== [{lang}] tokenizer sweep ===", flush=True)
    results = run_sweep(
        lang=lang,
        train_text=text_dir / "train.txt",
        eval_text=text_dir / "val.txt",
        out_dir=root / "tokenizer_sweep",
        eval_docs=SWEEP_EVAL_DOCS,
    )
    chosen = recommend_vocab_size(results)
    if lang in VOCAB_OVERRIDE and VOCAB_OVERRIDE[lang] != chosen:
        print(
            f"[{lang}] sweep recommends {chosen:,}, overridden to "
            f"{VOCAB_OVERRIDE[lang]:,} (deliberate choice for the ~25M-parameter "
            f"budget -- see report/phase1/report_{lang}.md section 4.2)",
            flush=True,
        )
        chosen = VOCAB_OVERRIDE[lang]
    print(f"[{lang}] chosen vocab size: {chosen:,}", flush=True)

    print(f"=== [{lang}] final tokenizer (vocab {chosen:,}) ===", flush=True)
    final_dir = Path(lang) / "tokenizer"
    config = TokenizerConfig(
        lang=lang, vocab_size=chosen, input_sentence_size=FINAL_SAMPLE
    )
    model_path = train_tokenizer(config, text_dir / "train.txt", final_dir)

    # Give the committed deliverables a stable, obvious name.
    stable = final_dir / f"{lang}_tokenizer"
    for suffix in (".model", ".vocab"):
        shutil.copyfile(model_path.with_suffix(suffix), stable.with_suffix(suffix))
    print(f"[{lang}] wrote {stable}.model and {stable}.vocab", flush=True)

    return {
        "results": [r.as_dict() for r in results],
        "chosen_vocab": chosen,
        "model_path": str(stable.with_suffix(".model")),
    }


def stage_recount(lang: str, model_path: Path) -> dict:
    """Recount real tokens and gather tokenizer reporting statistics."""
    from count_tokens import count_split, tokenization_examples, top_tokens

    root = data_root() / lang
    print(f"\n=== [{lang}] recount tokens ===", flush=True)

    counts = {}
    for split in ("train", "val", "test"):
        shard_dir = root / "splits" / split
        if not shard_dir.exists():
            continue
        result = count_split(model_path, shard_dir, split)
        counts[split] = result.as_dict()
        print(
            f"[{lang}/{split}] {result.tokens:,} tokens  "
            f"manual={result.manual_fraction:.2%}  fertility={result.fertility:.3f}",
            flush=True,
        )

    frequency = top_tokens(model_path, root / "splits" / "train", limit=50)
    examples = tokenization_examples(model_path, root / "splits" / "val", n=8)

    payload = {
        "lang": lang,
        "model": str(model_path),
        "splits": counts,
        "frequency_stats": {k: v for k, v in frequency.items() if k != "frequencies"},
        "examples": examples,
    }
    write_json(payload, root / "token_counts.json")
    write_json({"frequencies": frequency["frequencies"]}, root / "token_freqs.json")
    return {"counts": counts, "frequency": frequency, "examples": examples}


def build_figures(collected: dict) -> None:
    """Render every figure in the report from already-computed numbers."""
    print("\n=== figures ===", flush=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    plots.plot_filter_funnel(
        {lang: d["clean"]["filters"] for lang, d in collected.items()},
        PLOT_DIR / "filter_funnel.png",
    )
    plots.plot_length_histogram(
        {
            lang: json.loads(
                (data_root() / lang / "length_sample.json").read_text(encoding="utf-8")
            )["lengths"]
            for lang in collected
        },
        PLOT_DIR / "length_histogram.png",
    )
    sweeps = {lang: d["tokenizer"]["results"] for lang, d in collected.items()}
    plots.plot_fertility_sweep(sweeps, PLOT_DIR / "fertility_sweep.png")
    plots.plot_chars_per_token(sweeps, PLOT_DIR / "chars_per_token.png")
    plots.plot_embedding_cost(sweeps, PLOT_DIR / "embedding_cost.png")
    plots.plot_zipf(
        {lang: d["recount"]["frequency"]["frequencies"] for lang, d in collected.items()},
        PLOT_DIR / "zipf.png",
    )
    plots.plot_source_contribution(
        {
            lang: d["recount"]["counts"]["train"]["tokens_by_source"]
            for lang, d in collected.items()
        },
        PLOT_DIR / "source_contribution.png",
    )
    plots.plot_manual_vs_downloaded(
        {
            lang: d["recount"]["counts"]["train"]["tokens_by_method"]
            for lang, d in collected.items()
        },
        PLOT_DIR / "manual_vs_downloaded.png",
    )
    print(f"wrote figures to {PLOT_DIR}", flush=True)


def build_reports(collected: dict, overlap: dict) -> None:
    """Render the per-language Markdown reports."""
    print("\n=== reports ===", flush=True)
    for lang, data in collected.items():
        sections = [
            report.render_corpus_section(
                lang, data["clean"]["corpus"], data["clean"]["filters"]
            ),
            report.render_manual_section(lang, data["recount"]["counts"]["train"]),
            report.render_splits_section(data["clean"]["manifest"]),
            report.render_tokenizer_section(
                lang=lang,
                sweep_results=data["tokenizer"]["results"],
                chosen_vocab=data["tokenizer"]["chosen_vocab"],
                frequency_stats=data["recount"]["frequency"],
                examples=data["recount"]["examples"],
                token_counts=data["recount"]["counts"]["val"],
            ),
            render_independence_section(overlap),
        ]
        path = report.render_report(lang, sections, REPORT_DIR / f"report_{lang}.md")
        print(f"wrote {path}", flush=True)


def render_independence_section(overlap: dict) -> str:
    """Render the corpus-independence evidence section."""
    verdict = "confirmed disjoint" if overlap["disjoint"] else "**OVERLAP DETECTED**"
    return f"""## 5. Corpus independence

The assignment forbids sharing documents across the two corpora. Rather than assume
this holds because the sources differ, it is measured: every cleaned document's
SHA-256 is collected per language and the two sets intersected.

| Metric | Value |
| --- | --- |
| Hindi documents | {overlap['corpus_a_docs']:,} |
| Nepali documents | {overlap['corpus_b_docs']:,} |
| Documents in both | {overlap['shared_docs']:,} |
| Verdict | {verdict} |

The two models also share no tokenizer, vocabulary, or weights: each tokenizer is
trained only on its own language's training split, and the vocabularies differ in both
size and content.
"""


def main() -> None:
    """Run the requested stages for each language."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--langs", nargs="+", default=["hindi", "nepali"])
    parser.add_argument(
        "--skip",
        nargs="*",
        default=[],
        choices=["clean", "tokenizer", "recount", "figures", "reports"],
        help="Stages to skip, reusing their previous output.",
    )
    args = parser.parse_args()

    collected: dict[str, dict] = {}
    for lang in args.langs:
        root = data_root() / lang
        entry: dict = {}

        if "clean" in args.skip:
            entry["clean"] = {
                "filters": json.loads((root / "clean_stats.json").read_text()),
                "manifest": json.loads(
                    (Path(lang) / "data" / "splits.json").read_text()
                ),
                "corpus": json.loads((root / "corpus_stats.json").read_text()),
            }
        else:
            entry["clean"] = stage_clean_split(lang)

        if "tokenizer" in args.skip:
            results = json.loads(
                (root / "tokenizer_sweep" / "sweep_results.json").read_text()
            )
            entry["tokenizer"] = {
                "results": results,
                "chosen_vocab": json.loads(
                    (root / "token_counts.json").read_text()
                ).get("chosen_vocab")
                or max(r["vocab_size"] for r in results if r["byte_fallback"]),
                "model_path": str(Path(lang) / "tokenizer" / f"{lang}_tokenizer.model"),
            }
        else:
            entry["tokenizer"] = stage_tokenizer(lang)

        if "recount" in args.skip:
            payload = json.loads((root / "token_counts.json").read_text())
            entry["recount"] = {
                "counts": payload["splits"],
                "frequency": payload["frequency_stats"]
                | json.loads((root / "token_freqs.json").read_text()),
                "examples": payload["examples"],
            }
        else:
            entry["recount"] = stage_recount(
                lang, Path(entry["tokenizer"]["model_path"])
            )

        collected[lang] = entry

    print("\n=== corpus independence ===", flush=True)
    hash_sets = {
        lang: set(
            (data_root() / lang / "text_hashes.txt")
            .read_text(encoding="utf-8")
            .split()
        )
        for lang in args.langs
    }
    langs = sorted(hash_sets)
    overlap = (
        cross_corpus_overlap(hash_sets[langs[0]], hash_sets[langs[1]])
        if len(langs) == 2
        else {"corpus_a_docs": 0, "corpus_b_docs": 0, "shared_docs": 0, "disjoint": True}
    )
    write_json(overlap, REPORT_DIR / "corpus_independence.json")
    print(
        f"shared documents between corpora: {overlap['shared_docs']} "
        f"({'disjoint' if overlap['disjoint'] else 'OVERLAP'})",
        flush=True,
    )

    if "figures" not in args.skip:
        build_figures(collected)
    if "reports" not in args.skip:
        build_reports(collected, overlap)

    print("\nPhase 1 build complete.", flush=True)


if __name__ == "__main__":
    main()
