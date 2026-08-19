"""Visualization for the Phase 1 report.

Kept strictly separate from computation (assignment guideline 4): every function here
takes already-computed numbers and returns a saved figure path. Nothing in this module
reads a corpus or tokenizes anything.

Every figure carries a title, an x-label, a y-label, and a legend wherever more than
one series is drawn -- the assignment awards zero for a plot missing these.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: no display available and none needed
import matplotlib.pyplot as plt  # noqa: E402

#: Consistent language colours across every figure in the report.
LANG_COLORS = {"hindi": "#C2571A", "nepali": "#1F6F8B"}

_FIGSIZE = (8, 5)
_DPI = 150


def _save(fig: plt.Figure, out_path: Path) -> Path:
    """Write a figure to disk and close it."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=_DPI, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_filter_funnel(stats_by_lang: dict[str, dict], out_path: Path) -> Path:
    """Plot how many documents survive each cleaning stage, per language.

    Args:
        stats_by_lang: ``{lang: FilterStats.as_dict()}``.
        out_path: Destination image path.

    Returns:
        The path written.
    """
    stages = [
        ("input_docs", "Collected"),
        ("after_empty", "Non-empty\nafter NFC"),
        ("after_length", f"≥200 chars"),
        ("after_script", "Devanagari\n≥0.70"),
        ("after_repetition", "Not\nrepetitive"),
        ("after_dedup", "Exact\ndedup"),
        ("after_near_dedup", "Near-dedup\n(MinHash/LSH)"),
    ]
    fig, ax = plt.subplots(figsize=_FIGSIZE)
    width = 0.38

    for offset, (lang, stats) in enumerate(sorted(stats_by_lang.items())):
        values = [stats[key] for key, _ in stages]
        positions = [i + (offset - 0.5) * width for i in range(len(stages))]
        ax.bar(
            positions,
            values,
            width=width,
            label=lang.capitalize(),
            color=LANG_COLORS.get(lang, "#666666"),
        )

    ax.set_xticks(range(len(stages)))
    ax.set_xticklabels([label for _, label in stages])
    ax.set_title("Document survival through the cleaning pipeline")
    ax.set_xlabel("Cleaning stage (applied left to right)")
    ax.set_ylabel("Documents remaining")
    ax.legend(title="Corpus")
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, out_path)


def plot_fertility_sweep(
    results_by_lang: dict[str, list[dict]], out_path: Path
) -> Path:
    """Plot fertility against vocabulary size -- the evidence for the vocab choice.

    Args:
        results_by_lang: ``{lang: [SweepResult.as_dict(), ...]}``. Entries with
            ``byte_fallback=False`` are excluded so the curve is comparable.
        out_path: Destination image path.

    Returns:
        The path written.
    """
    fig, ax = plt.subplots(figsize=_FIGSIZE)

    for lang, results in sorted(results_by_lang.items()):
        curve = sorted(
            (r for r in results if r.get("byte_fallback", True)),
            key=lambda r: r["vocab_size"],
        )
        ax.plot(
            [r["vocab_size"] for r in curve],
            [r["fertility"] for r in curve],
            marker="o",
            label=lang.capitalize(),
            color=LANG_COLORS.get(lang, "#666666"),
        )

    ax.set_title("Tokenizer fertility vs. vocabulary size (held-out validation split)")
    ax.set_xlabel("Vocabulary size (tokens)")
    ax.set_ylabel("Fertility (tokens per whitespace word)")
    ax.legend(title="Language")
    ax.grid(alpha=0.3)
    return _save(fig, out_path)


def plot_chars_per_token(
    results_by_lang: dict[str, list[dict]], out_path: Path
) -> Path:
    """Plot average characters per token against vocabulary size."""
    fig, ax = plt.subplots(figsize=_FIGSIZE)

    for lang, results in sorted(results_by_lang.items()):
        curve = sorted(
            (r for r in results if r.get("byte_fallback", True)),
            key=lambda r: r["vocab_size"],
        )
        ax.plot(
            [r["vocab_size"] for r in curve],
            [r["chars_per_token"] for r in curve],
            marker="s",
            label=lang.capitalize(),
            color=LANG_COLORS.get(lang, "#666666"),
        )

    ax.set_title("Average characters per token vs. vocabulary size")
    ax.set_xlabel("Vocabulary size (tokens)")
    ax.set_ylabel("Characters per token")
    ax.legend(title="Language")
    ax.grid(alpha=0.3)
    return _save(fig, out_path)


#: Distinct line styles per language so identical-valued curves (same d_model, same
#: vocab_size sweep) stay visually distinguishable instead of one line hiding the
#: other.
_LANG_LINESTYLES = {"hindi": "-", "nepali": "--"}
_LANG_MARKERS = {"hindi": "^", "nepali": "v"}


def plot_embedding_cost(
    results_by_lang: dict[str, list[dict]],
    out_path: Path,
    budget: int = 25_000_000,
    chosen_vocab_by_lang: dict[str, int] | None = None,
) -> Path:
    """Plot embedding-matrix parameters against vocabulary size, with the budget line.

    This is the other half of the vocabulary trade-off: fertility falls monotonically
    with vocabulary size, but the embedding matrix grows linearly and dominates a
    ~25M-parameter model. Both languages swept the same vocabulary sizes at the same
    d_model, so their cost curves coincide exactly -- line style/marker differ per
    language so one curve does not visually hide the other. ``chosen_vocab_by_lang``
    marks each language's actually-selected size, which is where the two languages
    genuinely diverge (e.g. Hindi and Nepali choosing different points on the same
    curve for different reasons).
    """
    fig, ax = plt.subplots(figsize=_FIGSIZE)

    for lang, results in sorted(results_by_lang.items()):
        curve = sorted(
            (r for r in results if r.get("byte_fallback", True)),
            key=lambda r: r["vocab_size"],
        )
        ax.plot(
            [r["vocab_size"] for r in curve],
            [r["embedding_params"] / 1e6 for r in curve],
            marker=_LANG_MARKERS.get(lang, "^"),
            linestyle=_LANG_LINESTYLES.get(lang, "-"),
            label=f"{lang.capitalize()} sweep",
            color=LANG_COLORS.get(lang, "#666666"),
            alpha=0.85,
        )

    if chosen_vocab_by_lang:
        for lang, vocab in sorted(chosen_vocab_by_lang.items()):
            for r in results_by_lang.get(lang, []):
                if r["vocab_size"] == vocab and r.get("byte_fallback", True):
                    ax.scatter(
                        [vocab],
                        [r["embedding_params"] / 1e6],
                        s=140,
                        marker="o",
                        facecolors="none",
                        edgecolors=LANG_COLORS.get(lang, "#666666"),
                        linewidths=2,
                        zorder=5,
                        label=f"{lang.capitalize()} chosen ({vocab:,})",
                    )
                    break

    ax.axhline(
        budget / 1e6,
        linestyle=":",
        color="#444444",
        label=f"Total model budget ({budget / 1e6:.0f}M)",
    )
    ax.set_title("Embedding-matrix cost vs. vocabulary size (d_model = 384)")
    ax.set_xlabel("Vocabulary size (tokens)")
    ax.set_ylabel("Embedding parameters (millions)")
    ax.legend(title="Series", fontsize=8)
    ax.grid(alpha=0.3)
    return _save(fig, out_path)


def plot_param_budget_split(
    embedding_params_by_lang: dict[str, int],
    out_path: Path,
    budget: int = 25_000_000,
) -> Path:
    """Plot embedding vs. remaining transformer-body parameters at the model budget.

    Makes the section 4.2 tradeoff (why Nepali's vocabulary was overridden away from
    the sweep's own fertility-knee recommendation) visible as a picture, not just
    prose: at a fixed total budget, a bigger embedding table directly subtracts from
    how much is left to spend on attention/FFN layers.
    """
    fig, ax = plt.subplots(figsize=_FIGSIZE)
    langs = sorted(embedding_params_by_lang)
    embedding = [embedding_params_by_lang[l] / 1e6 for l in langs]
    body = [budget / 1e6 - e for e in embedding]

    ax.bar(langs, embedding, label="Embedding matrix (tied in/out)", color="#8C3B12")
    ax.bar(
        langs,
        body,
        bottom=embedding,
        label="Remaining for transformer body",
        color="#3A8FA8",
    )

    for index, lang in enumerate(langs):
        ax.text(
            index,
            embedding[index] / 2,
            f"{embedding[index]:.1f}M\n({100 * embedding[index] / (budget / 1e6):.0f}%)",
            ha="center",
            va="center",
            color="white",
            fontsize=9,
        )
        ax.text(
            index,
            embedding[index] + body[index] / 2,
            f"{body[index]:.1f}M",
            ha="center",
            va="center",
            color="white",
            fontsize=9,
        )

    ax.axhline(budget / 1e6, linestyle=":", color="#444444")
    ax.set_title(
        f"Parameter budget split: embeddings vs. transformer body (~{budget // 1_000_000}M total)"
    )
    ax.set_xlabel("Configuration")
    ax.set_ylabel("Parameters (millions)")
    ax.set_ylim(0, budget / 1e6 * 1.18)
    ax.legend(title="Budget component", loc="upper center", ncol=2, fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, out_path)


def plot_zipf(frequencies_by_lang: dict[str, list[int]], out_path: Path) -> Path:
    """Plot token rank against frequency on log-log axes.

    Args:
        frequencies_by_lang: ``{lang: [count, ...]}`` sorted descending.
        out_path: Destination image path.

    Returns:
        The path written.
    """
    fig, ax = plt.subplots(figsize=_FIGSIZE)

    for lang, frequencies in sorted(frequencies_by_lang.items()):
        ranks = range(1, len(frequencies) + 1)
        ax.loglog(
            ranks,
            frequencies,
            label=lang.capitalize(),
            color=LANG_COLORS.get(lang, "#666666"),
        )

    ax.set_title("Token frequency distribution (Zipf plot)")
    ax.set_xlabel("Token rank (log scale)")
    ax.set_ylabel("Token frequency (log scale)")
    ax.legend(title="Language")
    ax.grid(alpha=0.3, which="both")
    return _save(fig, out_path)


def plot_length_histogram(
    lengths_by_lang: dict[str, list[int]], out_path: Path, bins: int = 60
) -> Path:
    """Plot the distribution of document lengths in characters."""
    fig, ax = plt.subplots(figsize=_FIGSIZE)

    for lang, lengths in sorted(lengths_by_lang.items()):
        ax.hist(
            lengths,
            bins=bins,
            alpha=0.6,
            label=lang.capitalize(),
            color=LANG_COLORS.get(lang, "#666666"),
        )

    ax.set_yscale("log")
    ax.set_title("Document length distribution after cleaning")
    ax.set_xlabel("Document length (characters)")
    ax.set_ylabel("Number of documents (log scale)")
    ax.legend(title="Corpus")
    ax.grid(alpha=0.3)
    return _save(fig, out_path)


def plot_source_contribution(
    tokens_by_source: dict[str, dict[str, int]], out_path: Path
) -> Path:
    """Plot each source's share of training tokens, per language.

    Makes source concentration visible -- relevant because the Hindi manual corpus is
    dominated by the one outlet found to expose a deep date-partitioned archive.
    """
    fig, axes = plt.subplots(
        1, len(tokens_by_source), figsize=(6 * len(tokens_by_source), 5)
    )
    if len(tokens_by_source) == 1:
        axes = [axes]

    for ax, (lang, sources) in zip(axes, sorted(tokens_by_source.items())):
        ordered = sorted(sources.items(), key=lambda kv: kv[1], reverse=True)
        labels = [name for name, _ in ordered]
        values = [count / 1e6 for _, count in ordered]
        ax.barh(labels, values, color=LANG_COLORS.get(lang, "#666666"))
        ax.invert_yaxis()
        ax.set_title(f"{lang.capitalize()}: token contribution by source")
        ax.set_xlabel("Training tokens (millions)")
        ax.set_ylabel("Source")
        ax.grid(axis="x", alpha=0.3)

    return _save(fig, out_path)


def plot_manual_vs_downloaded(
    tokens_by_method: dict[str, dict[str, int]], out_path: Path
) -> Path:
    """Plot the manual vs downloaded token split against the 20% requirement."""
    fig, ax = plt.subplots(figsize=_FIGSIZE)
    langs = sorted(tokens_by_method)

    manual = [tokens_by_method[l].get("manual_scrape", 0) / 1e6 for l in langs]
    downloaded = [tokens_by_method[l].get("downloaded", 0) / 1e6 for l in langs]

    ax.bar(langs, manual, label="Manually collected", color="#C2571A")
    ax.bar(langs, downloaded, bottom=manual, label="Downloaded corpus", color="#1F6F8B")

    for index, lang in enumerate(langs):
        total = manual[index] + downloaded[index]
        if total:
            ax.text(
                index,
                total,
                f"{100 * manual[index] / total:.1f}% manual",
                ha="center",
                va="bottom",
            )

    ax.set_title("Training tokens by collection method (20% manual required)")
    ax.set_xlabel("Language")
    ax.set_ylabel("Training tokens (millions)")
    ax.legend(title="Collection method")
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, out_path)
