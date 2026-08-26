"""Tests for attention-analysis metrics (hindi/eval/attention.py and
nepali/eval/attention.py -- identical code, tested once via Hindi's copy).

Entropy and mean-attention-distance are checked against hand-derived values
on two known attention patterns (perfectly uniform, perfectly one-hot on
self) rather than against the implementation's own output, since a formula
bug (e.g. dividing by the wrong axis) could easily be self-consistent but
wrong.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hindi" / "eval"))

import torch  # noqa: E402

from attention import attention_entropy, mean_attention_distance  # noqa: E402


def _causal_uniform_and_onehot_attn(T: int) -> torch.Tensor:
    """(1, 2, T, T) attention: head 0 uniform over allowed causal keys,
    head 1 one-hot on the query's own position -- both respecting causality."""
    attn = torch.zeros(1, 2, T, T)
    for q in range(T):
        attn[0, 0, q, : q + 1] = 1.0 / (q + 1)
        attn[0, 1, q, q] = 1.0
    return attn


def test_entropy_matches_hand_computed_values():
    T = 4
    attn = _causal_uniform_and_onehot_attn(T)
    entropy = attention_entropy(attn)

    expected_uniform = sum(math.log2(q + 1) if q > 0 else 0.0 for q in range(T)) / T
    assert entropy[0].item() == pytest.approx(expected_uniform, abs=1e-5)
    # One-hot attention has zero entropy at every query position.
    assert entropy[1].item() == pytest.approx(0.0, abs=1e-6)


def test_distance_matches_hand_computed_values():
    T = 4
    attn = _causal_uniform_and_onehot_attn(T)
    distance = mean_attention_distance(attn)

    expected_uniform = sum(
        sum(q - k for k in range(q + 1)) / (q + 1) for q in range(T)
    ) / T
    assert distance[0].item() == pytest.approx(expected_uniform, abs=1e-5)
    # Attending only to self means distance 0 always.
    assert distance[1].item() == pytest.approx(0.0, abs=1e-6)


def test_entropy_is_nonnegative_and_bounded_by_log2_seqlen():
    """Shannon entropy of a distribution over T outcomes is in [0, log2(T)]."""
    torch.manual_seed(0)
    T, n_heads = 8, 3
    logits = torch.randn(2, n_heads, T, T)
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    logits = logits.masked_fill(mask, float("-inf"))
    attn = torch.softmax(logits, dim=-1)

    entropy = attention_entropy(attn)
    assert (entropy >= 0).all()
    assert (entropy <= math.log2(T) + 1e-4).all()


def test_distance_is_nonnegative():
    torch.manual_seed(1)
    T, n_heads = 8, 3
    logits = torch.randn(2, n_heads, T, T)
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    logits = logits.masked_fill(mask, float("-inf"))
    attn = torch.softmax(logits, dim=-1)

    distance = mean_attention_distance(attn)
    assert (distance >= 0).all()


def test_shapes_match_number_of_heads():
    T, n_heads = 6, 5
    attn = torch.softmax(torch.randn(3, n_heads, T, T), dim=-1)
    assert attention_entropy(attn).shape == (n_heads,)
    assert mean_attention_distance(attn).shape == (n_heads,)
