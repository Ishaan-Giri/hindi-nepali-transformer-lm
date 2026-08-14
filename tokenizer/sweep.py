"""Vocabulary-size sweep: choose vocab size from fertility and UNK rate, with evidence.

The assignment requires the vocabulary size to be chosen *using fertility / unknown-token
rate on held-out text*, so the deliverable is this sweep and its plot rather than an
asserted number.

Metrics, all measured on the held-out **validation** split (never on training text):

fertility
    Tokens per whitespace-delimited word. The primary axis: it converts directly into
    how much text fits in a fixed context window.

chars_per_token
    Average characters per token; the same quantity from the other direction, and the
    figure the assignment asks to be reported per language.

byte_fallback_rate
    Share of tokens that are UTF-8 byte pieces. With ``byte_fallback=True`` a true
    ``<unk>`` is structurally impossible, so this -- not the UNK rate -- is the honest
    measure of vocabulary coverage failure. A no-fallback configuration is trained
    separately to report a genuine ``unk_rate`` alongside it.

embedding_params
    ``vocab_size * d_model``. At a ~25M-parameter budget the embedding matrix dominates,
    so the largest vocabulary is rarely the right choice even though it always has the
    lowest fertility. The knee of the curve is what we want, not the minimum.

Computation lives here; plotting lives in ``data_collection/common/plots.py``, per the
assignment's requirement to keep visualization and computation separate.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import sentencepiece as spm

# Allow running as `python tokenizer/sweep.py` from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_tokenizer import SWEEP_SAMPLE, TokenizerConfig, train_tokenizer  # noqa: E402

#: Vocabulary sizes to evaluate. Spans the "tens of thousands" the assignment
#: recommends, with 8k below it to show the fertility penalty of going too small.
VOCAB_SIZES = (8_000, 16_000, 24_000, 32_000, 48_000, 64_000)

#: Model dimension assumed for the Phase 2 ~25M-parameter budget, used to price
#: the embedding matrix at each vocabulary size.
D_MODEL = 384


@dataclass
class SweepResult:
    """Measurements for one trained vocabulary size."""

    lang: str
    vocab_size: int
    byte_fallback: bool
    fertility: float
    chars_per_token: float
    tokens_per_doc: float
    byte_fallback_rate: float
    unk_rate: float
    embedding_params: int
    eval_docs: int
    eval_words: int
    eval_tokens: int

    def as_dict(self) -> dict:
        """Return a JSON-serializable view."""
        return asdict(self)


def evaluate_tokenizer(
    model_path: Path, eval_lines: list[str], d_model: int = D_MODEL
) -> dict:
    """Measure fertility, coverage and cost for one tokenizer on held-out text.

    Args:
        model_path: Path to a trained ``.model`` file.
        eval_lines: Held-out documents, one per line.
        d_model: Model dimension used to price the embedding matrix.

    Returns:
        Dictionary of the metrics described in the module docstring.
    """
    processor = spm.SentencePieceProcessor(model_file=str(model_path))
    vocab_size = processor.get_piece_size()

    # Byte-fallback pieces are written as <0xNN> by SentencePiece.
    byte_piece_ids = {
        i for i in range(vocab_size) if processor.id_to_piece(i).startswith("<0x")
    }
    unk_id = processor.unk_id()

    total_tokens = total_words = total_chars = 0
    byte_tokens = unk_tokens = 0

    for line in eval_lines:
        ids = processor.encode(line, out_type=int)
        total_tokens += len(ids)
        total_words += len(line.split())
        total_chars += len(line)
        byte_tokens += sum(1 for i in ids if i in byte_piece_ids)
        unk_tokens += sum(1 for i in ids if i == unk_id)

    return {
        "fertility": total_tokens / total_words if total_words else 0.0,
        "chars_per_token": total_chars / total_tokens if total_tokens else 0.0,
        "tokens_per_doc": total_tokens / len(eval_lines) if eval_lines else 0.0,
        "byte_fallback_rate": byte_tokens / total_tokens if total_tokens else 0.0,
        "unk_rate": unk_tokens / total_tokens if total_tokens else 0.0,
        "embedding_params": vocab_size * d_model,
        "eval_docs": len(eval_lines),
        "eval_words": total_words,
        "eval_tokens": total_tokens,
    }


def run_sweep(
    lang: str,
    train_text: Path,
    eval_text: Path,
    out_dir: Path,
    vocab_sizes: tuple[int, ...] = VOCAB_SIZES,
    sample: int = SWEEP_SAMPLE,
    eval_docs: int = 10_000,
) -> list[SweepResult]:
    """Train each vocabulary size and evaluate it on held-out text.

    Also trains one no-byte-fallback model at the median vocabulary size, so a genuine
    UNK rate can be reported next to the byte-fallback trigger rate.

    Args:
        lang: Language name.
        train_text: Plain-text training corpus, one document per line.
        eval_text: Held-out validation text, one document per line.
        out_dir: Directory for sweep models and ``sweep_results.json``.
        vocab_sizes: Vocabulary sizes to evaluate.
        sample: Sentences sampled per training run.
        eval_docs: Documents from ``eval_text`` used for evaluation. Fixed across all
            configurations so the numbers are directly comparable.

    Returns:
        One :class:`SweepResult` per trained configuration.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with Path(eval_text).open(encoding="utf-8") as handle:
        eval_lines = [
            line.strip() for _, line in zip(range(eval_docs), handle) if line.strip()
        ]
    print(f"[{lang}] evaluating on {len(eval_lines):,} held-out documents", flush=True)

    configs = [
        TokenizerConfig(lang=lang, vocab_size=v, input_sentence_size=sample)
        for v in vocab_sizes
    ]
    # One no-fallback run at the median size, purely to report a real UNK rate.
    median_vocab = sorted(vocab_sizes)[len(vocab_sizes) // 2]
    configs.append(
        TokenizerConfig(
            lang=lang,
            vocab_size=median_vocab,
            input_sentence_size=sample,
            byte_fallback=False,
        )
    )

    results: list[SweepResult] = []
    for config in configs:
        print(f"[{lang}] training {config.name}...", flush=True)
        model_path = train_tokenizer(config, train_text, out_dir)
        metrics = evaluate_tokenizer(model_path, eval_lines)
        result = SweepResult(
            lang=lang,
            vocab_size=config.vocab_size,
            byte_fallback=config.byte_fallback,
            **metrics,
        )
        results.append(result)
        print(
            f"[{lang}] vocab={config.vocab_size:,} "
            f"fertility={result.fertility:.3f} "
            f"chars/tok={result.chars_per_token:.3f} "
            f"byte_fb={result.byte_fallback_rate:.5f} "
            f"unk={result.unk_rate:.5f}",
            flush=True,
        )

    (out_dir / "sweep_results.json").write_text(
        json.dumps([r.as_dict() for r in results], indent=2), encoding="utf-8"
    )
    return results


def recommend_vocab_size(results: list[SweepResult]) -> int:
    """Pick the knee of the fertility curve: the last size with a worthwhile gain.

    Walking from smallest to largest, we keep accepting a larger vocabulary while it
    still buys at least a 2% relative fertility reduction over the previous step. Once
    the gain falls below that, the extra embedding parameters are no longer paying for
    themselves at a ~25M-parameter budget.

    Args:
        results: Sweep results; no-byte-fallback runs are ignored.

    Returns:
        The recommended vocabulary size.
    """
    curve = sorted(
        (r for r in results if r.byte_fallback), key=lambda r: r.vocab_size
    )
    if not curve:
        raise ValueError("no byte-fallback results to choose from")

    chosen = curve[0].vocab_size
    for previous, current in zip(curve, curve[1:]):
        gain = (previous.fertility - current.fertility) / previous.fertility
        if gain < 0.02:
            break
        chosen = current.vocab_size
    return chosen


def main() -> None:
    """Run a sweep for one language from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", required=True, choices=("hindi", "nepali"))
    parser.add_argument("--train-text", required=True, type=Path)
    parser.add_argument("--eval-text", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--sample", type=int, default=SWEEP_SAMPLE)
    args = parser.parse_args()

    results = run_sweep(
        lang=args.lang,
        train_text=args.train_text,
        eval_text=args.eval_text,
        out_dir=args.out_dir,
        sample=args.sample,
    )
    print(f"\nrecommended vocab_size = {recommend_vocab_size(results):,}")


if __name__ == "__main__":
    main()
