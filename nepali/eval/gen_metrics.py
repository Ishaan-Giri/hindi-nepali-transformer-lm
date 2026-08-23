"""Generation-quality and diversity metrics for Model L (Nepali).

BLEU and chrF come from sacrebleu (the reference implementation, so scores
are comparable to published numbers rather than to a hand-rolled variant).
ROUGE-L is implemented here directly: the common `rouge_score` package
applies English-specific tokenization and Porter stemming, which is simply
wrong for Devanagari, whereas ROUGE-L itself is just an LCS-based F-measure
that is trivially language-agnostic once you fix the tokenization.

A caveat that belongs in the report rather than buried here: for open-ended
language-model continuations, all three of these n-gram/LCS overlap metrics
are weak signals. There is no single correct continuation of a prefix, so a
fluent, entirely reasonable continuation that simply differs from the one
reference scores near zero. They are reported because the assignment asks
for them and because they are still useful *relatively* (Model L vs Model L,
or across decoding temperatures), not because a low absolute BLEU here means
the model is bad.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import sacrebleu


def _lcs_length(a: list[str], b: list[str]) -> int:
    """Length of the longest common subsequence of two token lists.

    Standard dynamic program, but kept to two rows instead of a full
    len(a) x len(b) table: continuations here are short, yet this is called
    once per generated sample and the quadratic memory buys nothing.
    """
    if not a or not b:
        return 0
    previous = [0] * (len(b) + 1)
    for token_a in a:
        current = [0]
        for j, token_b in enumerate(b):
            if token_a == token_b:
                current.append(previous[j] + 1)
            else:
                current.append(max(current[j], previous[j + 1]))
        previous = current
    return previous[-1]


def rouge_l(hypotheses: list[str], references: list[str], beta: float = 1.2) -> float:
    """Corpus-level ROUGE-L F-measure over whitespace-tokenized text.

    Args:
        hypotheses: Generated continuations.
        references: Reference continuations, aligned with `hypotheses`.
        beta: Weight favouring recall over precision, following the original
            ROUGE paper's default of 1.2.

    Returns:
        ROUGE-L F-measure in [0, 100], scaled to match sacrebleu's convention
        so all reported metrics share one scale.
    """
    if len(hypotheses) != len(references):
        raise ValueError("hypotheses and references must be the same length")

    scores = []
    for hypothesis, reference in zip(hypotheses, references):
        hyp_tokens, ref_tokens = hypothesis.split(), reference.split()
        lcs = _lcs_length(hyp_tokens, ref_tokens)
        if lcs == 0:
            scores.append(0.0)
            continue
        precision = lcs / len(hyp_tokens)
        recall = lcs / len(ref_tokens)
        beta_sq = beta**2
        scores.append(((1 + beta_sq) * precision * recall) / (recall + beta_sq * precision))

    return 100.0 * sum(scores) / max(1, len(scores))


def distinct_n(texts: list[str], n: int) -> float:
    """Distinct-n: unique n-grams as a fraction of all n-grams generated.

    Measures lexical diversity across the whole set of generations; a model
    that degenerates into repeating the same phrase scores near zero.
    """
    total = 0
    unique: set[tuple[str, ...]] = set()
    for text in texts:
        tokens = text.split()
        grams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
        total += len(grams)
        unique.update(grams)
    return len(unique) / max(1, total)


def repetition_rate(texts: list[str], n: int = 4) -> float:
    """Fraction of generated n-grams that are repeats within their own text.

    Computed per text and averaged, not pooled across texts: pooling would
    count two different samples happening to share a common phrase as
    "repetition", when the degeneration this is meant to detect is a single
    sample looping on itself.
    """
    rates = []
    for text in texts:
        tokens = text.split()
        grams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
        if not grams:
            continue
        counts = Counter(grams)
        repeated = sum(count - 1 for count in counts.values())
        rates.append(repeated / len(grams))
    return sum(rates) / max(1, len(rates))


@dataclass
class GenerationMetrics:
    """All generation-quality numbers for one decoding setting."""

    setting: str
    n_samples: int
    bleu: float
    chrf: float
    chrf_pp: float
    rouge_l: float
    distinct_1: float
    distinct_2: float
    repetition_rate_4gram: float

    def as_dict(self) -> dict:
        """JSON-serializable view, for writing into the Phase 2 report."""
        return {
            "setting": self.setting,
            "n_samples": self.n_samples,
            "bleu": self.bleu,
            "chrf": self.chrf,
            "chrf_pp": self.chrf_pp,
            "rouge_l": self.rouge_l,
            "distinct_1": self.distinct_1,
            "distinct_2": self.distinct_2,
            "repetition_rate_4gram": self.repetition_rate_4gram,
        }


def compute_generation_metrics(
    hypotheses: list[str], references: list[str], setting: str
) -> GenerationMetrics:
    """Compute every generation metric for one decoding setting.

    Args:
        hypotheses: Generated continuations.
        references: Held-out reference continuations, aligned with hypotheses.
        setting: Label for this decoding configuration, e.g. "greedy" or
            "temperature=1.0", recorded on the result.

    Returns:
        Populated :class:`GenerationMetrics`.
    """
    # sacrebleu's corpus_* functions take references as a list of reference
    # *streams*; there is one reference per hypothesis here, hence [references].
    bleu = sacrebleu.corpus_bleu(hypotheses, [references])
    chrf = sacrebleu.corpus_chrf(hypotheses, [references])
    chrf_pp = sacrebleu.corpus_chrf(hypotheses, [references], word_order=2)

    return GenerationMetrics(
        setting=setting,
        n_samples=len(hypotheses),
        bleu=bleu.score,
        chrf=chrf.score,
        chrf_pp=chrf_pp.score,
        rouge_l=rouge_l(hypotheses, references),
        distinct_1=distinct_n(hypotheses, 1),
        distinct_2=distinct_n(hypotheses, 2),
        repetition_rate_4gram=repetition_rate(hypotheses),
    )
