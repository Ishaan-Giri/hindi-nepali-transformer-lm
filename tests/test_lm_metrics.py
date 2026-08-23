"""Tests for intrinsic LM metrics and held-out generation setup
(hindi/eval/{lm_metrics,generate}.py and the identical nepali/eval copies;
tested once via Hindi's).

Perplexity and bits-per-byte are easy to get subtly wrong (averaging means
of means, dividing bits by tokens instead of bytes, decoding the inputs
instead of the scored targets), so these check against values derived
independently rather than against the implementation's own output.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hindi" / "model"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hindi" / "eval"))

import sentencepiece as spm  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from generate import PromptPair, generate_continuations  # noqa: E402
from lm_metrics import evaluate_lm  # noqa: E402
from transformer import TransformerLM  # noqa: E402

TOKENIZER_PATH = Path(__file__).resolve().parents[1] / "hindi" / "tokenizer" / "hindi_tokenizer.model"
VOCAB_SIZE = 8000


@pytest.fixture(scope="module")
def tokenizer():
    return spm.SentencePieceProcessor(model_file=str(TOKENIZER_PATH))


def _tiny_model() -> TransformerLM:
    torch.manual_seed(0)
    return TransformerLM(
        vocab_size=VOCAB_SIZE, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_seq_len=64
    )


def test_metrics_match_independent_computation(tokenizer):
    """Recompute cross-entropy, PPL and BPB from scratch and compare."""
    model = _tiny_model()
    torch.manual_seed(1)
    ids = torch.randint(0, VOCAB_SIZE, (2, 17))
    inputs, targets = ids[:, :-1], ids[:, 1:]

    result = evaluate_lm(model, [(inputs, targets)], torch.device("cpu"), tokenizer, split="test")

    with torch.no_grad():
        logits, _ = model(inputs)
        summed_nll = F.cross_entropy(
            logits.reshape(-1, VOCAB_SIZE), targets.reshape(-1), reduction="sum"
        ).item()
    n_tokens = targets.numel()
    n_bytes = sum(len(tokenizer.decode(row).encode("utf-8")) for row in targets.tolist())

    assert result.cross_entropy_nats == pytest.approx(summed_nll / n_tokens)
    assert result.perplexity == pytest.approx(math.exp(summed_nll / n_tokens))
    assert result.bits_per_byte == pytest.approx((summed_nll / math.log(2)) / n_bytes)
    assert result.n_tokens_scored == n_tokens
    assert result.n_bytes == n_bytes


def test_untrained_model_cross_entropy_is_near_uniform(tokenizer):
    """An untrained model spreads probability roughly uniformly, so its
    cross-entropy should sit near ln(vocab_size). A value far from this
    means the loss is being computed against the wrong targets."""
    model = _tiny_model()
    torch.manual_seed(2)
    ids = torch.randint(0, VOCAB_SIZE, (4, 33))
    result = evaluate_lm(
        model, [(ids[:, :-1], ids[:, 1:])], torch.device("cpu"), tokenizer, split="val"
    )
    assert result.cross_entropy_nats == pytest.approx(math.log(VOCAB_SIZE), abs=0.5)


def test_perplexity_is_exp_of_cross_entropy(tokenizer):
    model = _tiny_model()
    torch.manual_seed(3)
    ids = torch.randint(0, VOCAB_SIZE, (2, 9))
    result = evaluate_lm(
        model, [(ids[:, :-1], ids[:, 1:])], torch.device("cpu"), tokenizer, split="val"
    )
    assert result.perplexity == pytest.approx(math.exp(result.cross_entropy_nats))


def test_summing_not_averaging_across_uneven_batches(tokenizer):
    """Two batches with different position counts must contribute in
    proportion to their size. Averaging per-batch means would weight the
    small batch equally and give a different answer."""
    model = _tiny_model()
    torch.manual_seed(4)
    big = torch.randint(0, VOCAB_SIZE, (4, 17))
    small = torch.randint(0, VOCAB_SIZE, (1, 9))
    batches = [(big[:, :-1], big[:, 1:]), (small[:, :-1], small[:, 1:])]

    result = evaluate_lm(model, batches, torch.device("cpu"), tokenizer, split="val")

    with torch.no_grad():
        total_nll = 0.0
        total_tokens = 0
        for inputs, targets in batches:
            logits, _ = model(inputs)
            total_nll += F.cross_entropy(
                logits.reshape(-1, VOCAB_SIZE), targets.reshape(-1), reduction="sum"
            ).item()
            total_tokens += targets.numel()

    assert result.cross_entropy_nats == pytest.approx(total_nll / total_tokens)
    assert result.n_tokens_scored == total_tokens


def test_max_batches_caps_evaluation(tokenizer):
    model = _tiny_model()
    torch.manual_seed(5)
    batches = []
    for _ in range(5):
        ids = torch.randint(0, VOCAB_SIZE, (2, 9))
        batches.append((ids[:, :-1], ids[:, 1:]))

    capped = evaluate_lm(
        model, batches, torch.device("cpu"), tokenizer, split="val", max_batches=2
    )
    assert capped.n_tokens_scored == 2 * 2 * 8


def test_generation_strips_prompt_from_output(tokenizer):
    """Metrics must compare continuation against continuation. If the prompt
    leaked into the hypothesis, every overlap score would be inflated by the
    shared prefix."""
    model = _tiny_model()
    torch.manual_seed(6)
    prefix_ids = tokenizer.encode("भारत एक विशाल देश है और यहाँ अनेक भाषाएँ बोली जाती हैं")[:8]
    pairs = [
        PromptPair(
            prefix_ids=prefix_ids,
            reference_ids=[1, 2, 3],
            prefix_text=tokenizer.decode(prefix_ids),
            reference_text="संदर्भ",
        )
    ]

    outputs = generate_continuations(
        model, pairs, tokenizer, torch.device("cpu"), max_new_tokens=5, greedy=True
    )

    assert len(outputs) == 1
    # The decoded prompt must not be a prefix of the returned continuation.
    assert not outputs[0].startswith(pairs[0].prefix_text)


def test_generation_returns_one_output_per_pair_across_batches(tokenizer):
    """Ordering and count must survive batching -- an off-by-one in the
    batch loop would silently drop or duplicate samples."""
    model = _tiny_model()
    torch.manual_seed(7)
    prefix_ids = tokenizer.encode("यह एक परीक्षण वाक्य है जो पर्याप्त लंबा है")[:8]
    pairs = [
        PromptPair(
            prefix_ids=prefix_ids,
            reference_ids=[1],
            prefix_text="p",
            reference_text=f"ref{i}",
        )
        for i in range(7)
    ]

    outputs = generate_continuations(
        model, pairs, tokenizer, torch.device("cpu"), max_new_tokens=3, greedy=True, batch_size=3
    )
    assert len(outputs) == 7


def test_greedy_generation_is_deterministic(tokenizer):
    model = _tiny_model()
    prefix_ids = tokenizer.encode("नमस्ते दुनिया यह एक परीक्षण है")[:6]
    pairs = [
        PromptPair(prefix_ids=prefix_ids, reference_ids=[1], prefix_text="p", reference_text="r")
    ]
    first = generate_continuations(
        model, pairs, tokenizer, torch.device("cpu"), max_new_tokens=6, greedy=True
    )
    second = generate_continuations(
        model, pairs, tokenizer, torch.device("cpu"), max_new_tokens=6, greedy=True
    )
    assert first == second
