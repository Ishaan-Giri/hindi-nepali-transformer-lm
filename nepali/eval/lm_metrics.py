"""Intrinsic language-modeling metrics for Model L (Nepali): cross-entropy,
perplexity, and bits-per-byte on a held-out split.

Why bits-per-byte and not just perplexity: perplexity is per *token*, and
the two models in this project have different tokenizers, so their
perplexities are not directly comparable -- a tokenizer that splits text
into more, shorter tokens makes each token easier to predict and so reports
a lower perplexity for the same underlying modeling quality. Bits-per-byte
renormalizes the same total held-out log-likelihood onto UTF-8 bytes, a unit
that is identical across both languages' pipelines, which is exactly what
the assignment asks for when it says BPB makes the two languages "more
comparable when tokenizers differ".
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from nepali.model.transformer import TransformerLM  # noqa: E402


@dataclass
class LMMetrics:
    """Held-out language-modeling results for one model on one split."""

    split: str
    n_tokens_scored: int
    n_bytes: int
    cross_entropy_nats: float
    perplexity: float
    bits_per_byte: float

    def as_dict(self) -> dict:
        """JSON-serializable view, for writing into the Phase 2 report."""
        return {
            "split": self.split,
            "n_tokens_scored": self.n_tokens_scored,
            "n_bytes": self.n_bytes,
            "cross_entropy_nats": self.cross_entropy_nats,
            "perplexity": self.perplexity,
            "bits_per_byte": self.bits_per_byte,
        }


@torch.no_grad()
def evaluate_lm(
    model: TransformerLM,
    loader,
    device: torch.device,
    tokenizer,
    split: str = "val",
    max_batches: int | None = None,
) -> LMMetrics:
    """Score a held-out split and return cross-entropy, perplexity, and BPB.

    Cross-entropy is accumulated as a *sum* over predicted positions and
    divided once at the end, rather than averaging per-batch means: batches
    can differ in how many positions they contribute, and averaging means of
    means would silently weight a short final batch equally with a full one.

    Args:
        model: The trained language model.
        loader: DataLoader yielding (input_ids, target_ids) blocks.
        device: Device to run on.
        tokenizer: SentencePieceProcessor for this language, used to convert
            scored token ids back to text so the byte count that BPB divides
            by is the true UTF-8 length of the evaluated text.
        split: Name recorded on the result ("val" or "test").
        max_batches: Optional cap for a quick estimate; None scores everything.

    Returns:
        Populated :class:`LMMetrics`.
    """
    model.eval()
    total_nll = 0.0  # summed negative log-likelihood, in nats
    total_tokens = 0
    total_bytes = 0

    for batch_index, (input_ids, targets) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        input_ids, targets = input_ids.to(device), targets.to(device)
        logits, _ = model(input_ids)

        # reduction="sum" so the running total is a true sum of per-position
        # NLLs, matching how total_tokens is accumulated.
        nll = F.cross_entropy(
            logits.reshape(-1, model.vocab_size), targets.reshape(-1), reduction="sum"
        )
        total_nll += nll.item()
        total_tokens += targets.numel()

        # BPB's denominator must be the byte length of the text actually
        # scored. The scored positions are exactly `targets`, so decode those
        # ids (not the inputs, which are offset by one) to measure bytes.
        for row in targets.tolist():
            total_bytes += len(tokenizer.decode(row).encode("utf-8"))

    cross_entropy = total_nll / max(1, total_tokens)
    # Perplexity is exp of the per-token cross-entropy in nats.
    perplexity = math.exp(cross_entropy)
    # Bits per byte: convert summed nats to bits, then divide by bytes.
    bits_per_byte = (total_nll / math.log(2)) / max(1, total_bytes)

    return LMMetrics(
        split=split,
        n_tokens_scored=total_tokens,
        n_bytes=total_bytes,
        cross_entropy_nats=cross_entropy,
        perplexity=perplexity,
        bits_per_byte=bits_per_byte,
    )
