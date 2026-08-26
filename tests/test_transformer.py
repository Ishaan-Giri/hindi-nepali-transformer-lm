"""Tests for the from-scratch decoder-only Transformer (hindi/model/transformer.py
and nepali/model/transformer.py -- identical code, tested once via Hindi's copy
since the two are kept in sync by hand, not by import).

The causal-mask test is the important one: it is the spec's own required
verification that the model cannot see the future (changing token t+1 must not
change the logits at position t).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hindi" / "model"))

import torch  # noqa: E402

from transformer import TransformerLM  # noqa: E402

VOCAB_SIZE = 8000


def _tiny_model() -> TransformerLM:
    # Small dims so tests run in well under a second on CPU.
    return TransformerLM(
        vocab_size=VOCAB_SIZE, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_seq_len=64
    )


def test_param_count_matches_25m_config():
    model = TransformerLM(vocab_size=8000, d_model=512, n_layers=8, n_heads=8, d_ff=1536, max_seq_len=512)
    n_params = model.num_parameters()
    assert 24_000_000 <= n_params <= 26_000_000, n_params


def test_tied_embeddings_not_double_counted():
    model = _tiny_model()
    assert model.lm_head.weight is model.token_emb.weight
    manual_total = sum(p.numel() for p in {id(p): p for p in model.parameters()}.values())
    assert model.num_parameters(trainable_only=False) == manual_total


def test_forward_shapes_and_loss():
    model = _tiny_model()
    B, T = 3, 16
    ids = torch.randint(0, VOCAB_SIZE, (B, T))
    targets = torch.randint(0, VOCAB_SIZE, (B, T))
    logits, loss = model(ids, targets)
    assert logits.shape == (B, T, VOCAB_SIZE)
    assert loss is not None and loss.ndim == 0
    assert torch.isfinite(loss)


def test_forward_without_targets_returns_none_loss():
    model = _tiny_model()
    ids = torch.randint(0, VOCAB_SIZE, (2, 8))
    logits, loss = model(ids)
    assert loss is None
    assert logits.shape == (2, 8, VOCAB_SIZE)


def test_sequence_longer_than_max_seq_len_raises():
    model = _tiny_model()
    ids = torch.randint(0, VOCAB_SIZE, (1, model.max_seq_len + 1))
    with pytest.raises(AssertionError):
        model(ids)


def test_causal_mask_future_token_does_not_affect_past_logits():
    """The spec's required empirical check: perturbing token t+1 must leave
    the logits at position <= t unchanged, proving position t cannot attend
    to position t+1 or beyond."""
    torch.manual_seed(0)
    model = _tiny_model()
    model.eval()

    B, T = 2, 20
    ids = torch.randint(0, VOCAB_SIZE, (B, T))
    perturb_at = 10

    ids_perturbed = ids.clone()
    ids_perturbed[:, perturb_at] = (ids_perturbed[:, perturb_at] + 1) % VOCAB_SIZE

    with torch.no_grad():
        logits_a, _ = model(ids)
        logits_b, _ = model(ids_perturbed)

    # Positions strictly before the perturbed index must be bit-identical:
    # they have no causal path to position `perturb_at`.
    before = (logits_a[:, :perturb_at] - logits_b[:, :perturb_at]).abs().max().item()
    assert before == 0.0, f"causal mask leaked future information: max diff {before}"

    # The perturbed position itself (and anything after it) should change --
    # otherwise the test would be vacuous (e.g. a bug that ignores input_ids).
    at_and_after = (logits_a[:, perturb_at:] - logits_b[:, perturb_at:]).abs().max().item()
    assert at_and_after > 0.0, "perturbing a token had no effect anywhere -- test is vacuous"


def test_generate_produces_requested_length():
    model = _tiny_model()
    prompt = torch.randint(0, VOCAB_SIZE, (2, 4))
    out = model.generate(prompt, max_new_tokens=10, greedy=True)
    assert out.shape == (2, 4 + 10)
    # Greedy decoding from the same prompt must be deterministic.
    out2 = model.generate(prompt, max_new_tokens=10, greedy=True)
    assert torch.equal(out, out2)


def test_generate_respects_max_seq_len_window():
    model = _tiny_model()
    prompt = torch.randint(0, VOCAB_SIZE, (1, model.max_seq_len - 2))
    # Generating past max_seq_len must not crash -- forward() only ever sees
    # the last max_seq_len tokens of the growing sequence.
    out = model.generate(prompt, max_new_tokens=5, greedy=True)
    assert out.shape[1] == model.max_seq_len - 2 + 5


def test_forward_with_attention_matches_plain_forward_logits():
    """forward_with_attention must be a strict superset of forward: same
    logits, plus attention weights -- not a separate code path that could
    silently diverge from what training actually used."""
    model = _tiny_model()
    model.eval()
    ids = torch.randint(0, VOCAB_SIZE, (2, 10))
    with torch.no_grad():
        logits_plain, _ = model(ids)
        logits_with_attn, attn_weights = model.forward_with_attention(ids)
    assert torch.equal(logits_plain, logits_with_attn)
    assert len(attn_weights) == 2  # n_layers from _tiny_model


def test_forward_with_attention_shapes_and_causality():
    n_heads = 4
    model = TransformerLM(
        vocab_size=VOCAB_SIZE, d_model=32, n_layers=3, n_heads=n_heads, d_ff=64, max_seq_len=64
    )
    model.eval()
    B, T = 2, 12
    ids = torch.randint(0, VOCAB_SIZE, (B, T))
    with torch.no_grad():
        _, attn_weights = model.forward_with_attention(ids)

    assert len(attn_weights) == 3
    for weights in attn_weights:
        assert weights.shape == (B, n_heads, T, T)
        # Causal: zero weight on any (query, key) pair where key > query.
        future_weight = torch.triu(weights, diagonal=1)
        assert future_weight.max().item() == 0.0
        # Each attention row is a valid probability distribution.
        row_sums = weights.sum(dim=-1)
        assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)
