"""SentencePiece tokenizer training, one independent tokenizer per language.

Model choice: **Unigram**, not BPE. Hindi and Nepali are morphologically rich
Indo-Aryan languages where a word carries several stacked suffixes. BPE builds its
vocabulary by greedily merging the most frequent adjacent pair, which tends to glue
frequent suffixes onto frequent stems and produce segments that do not line up with
morpheme boundaries. Unigram instead starts from a large candidate set and prunes it
by likelihood under a unigram LM, which recovers morpheme-like units more often and
degrades more gracefully on rare inflected forms.

Settings worth justifying:

``normalization_rule_name="identity"``
    The corpus is already NFC-normalized by :mod:`data_collection.common.clean`.
    SentencePiece's default ``nmt_nfkc`` rule would apply a *second*, different
    normalization behind our back -- NFKC folds distinctions we deliberately kept, and
    the tokenizer's view of the text would no longer match the cleaned corpus.

``byte_fallback=True``
    Any character the vocabulary cannot represent decomposes into UTF-8 byte tokens
    rather than becoming ``<unk>``. This makes true unknowns structurally impossible,
    which is why the sweep reports a byte-fallback *trigger* rate and separately
    trains a no-fallback configuration to obtain a genuine UNK rate.

``character_coverage=0.9995``
    Standard for scripts with a long tail of rare characters. The remaining 0.05% is
    absorbed by byte fallback.

Vocabularies are never shared between languages -- each model gets its own tokenizer
trained only on its own training split.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import sentencepiece as spm

#: Sentences sampled for a sweep run. Small enough that 6 vocab sizes per language
#: finish in reasonable time; the chosen configuration is retrained at FINAL_SAMPLE.
SWEEP_SAMPLE = 2_000_000

#: Sentences sampled when training the final tokenizer for each language.
FINAL_SAMPLE = 10_000_000


@dataclass(frozen=True)
class TokenizerConfig:
    """Hyperparameters for one SentencePiece training run.

    Attributes:
        lang: Language name, used for output naming only.
        vocab_size: Target vocabulary size.
        input_sentence_size: Sentences sampled from the input file.
        byte_fallback: Whether unrepresentable characters decompose to byte tokens.
        model_type: SentencePiece algorithm; ``unigram`` throughout this project.
        character_coverage: Fraction of characters the vocabulary must cover.
    """

    lang: str
    vocab_size: int
    input_sentence_size: int = SWEEP_SAMPLE
    byte_fallback: bool = True
    model_type: str = "unigram"
    character_coverage: float = 0.9995

    @property
    def name(self) -> str:
        """Return the model file stem, e.g. ``hindi_unigram_32000`` (+``_nofallback``)."""
        suffix = "" if self.byte_fallback else "_nofallback"
        return f"{self.lang}_{self.model_type}_{self.vocab_size}{suffix}"


def train_tokenizer(config: TokenizerConfig, input_path: Path, out_dir: Path) -> Path:
    """Train one SentencePiece model and write its ``.model``, ``.vocab`` and config.

    SentencePiece training is atomic -- it cannot resume from a partial run -- so the
    sample size is kept bounded rather than feeding the full corpus. Sampling with
    ``shuffle_input_sentence`` is standard practice and costs no measurable quality.

    Args:
        config: Hyperparameters for this run.
        input_path: Plain-text file, one sentence (one document) per line.
        out_dir: Directory to write ``<name>.model``, ``<name>.vocab`` and
            ``<name>.config.json``.

    Returns:
        Path to the trained ``.model`` file.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = out_dir / config.name

    spm.SentencePieceTrainer.train(
        input=str(input_path),
        model_prefix=str(prefix),
        vocab_size=config.vocab_size,
        model_type=config.model_type,
        character_coverage=config.character_coverage,
        input_sentence_size=config.input_sentence_size,
        shuffle_input_sentence=True,
        byte_fallback=config.byte_fallback,
        split_digits=True,
        # The corpus is already NFC-normalized; do not let SentencePiece normalize again.
        normalization_rule_name="identity",
        unk_id=0,
        bos_id=1,
        eos_id=2,
        pad_id=3,
        num_threads=max(1, (os.cpu_count() or 2) - 1),
    )

    (prefix.with_suffix(".config.json")).write_text(
        json.dumps(asdict(config) | {"input": str(input_path)}, indent=2),
        encoding="utf-8",
    )
    return prefix.with_suffix(".model")


def main() -> None:
    """Train a single tokenizer from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", required=True, choices=("hindi", "nepali"))
    parser.add_argument("--input", required=True, type=Path, help="Plain-text corpus.")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--vocab-size", required=True, type=int)
    parser.add_argument("--input-sentence-size", type=int, default=FINAL_SAMPLE)
    parser.add_argument(
        "--no-byte-fallback",
        action="store_true",
        help="Train without byte fallback, to measure a genuine UNK rate.",
    )
    args = parser.parse_args()

    config = TokenizerConfig(
        lang=args.lang,
        vocab_size=args.vocab_size,
        input_sentence_size=args.input_sentence_size,
        byte_fallback=not args.no_byte_fallback,
    )
    model = train_tokenizer(config, args.input, args.out_dir)
    print(f"wrote {model}")


if __name__ == "__main__":
    main()
