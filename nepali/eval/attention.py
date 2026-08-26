"""Attention analysis for Model L (Nepali): heatmaps, per-head/layer entropy,
and mean attention distance.

Computation (this module) and visualization (plot_attention_heatmap) are
kept separate per the assignment's guideline. Every plot has a title, axis
labels, and a colorbar/legend, since the assignment can zero a plot's marks
for missing any of these.

Definitions used throughout:
  - "Attention entropy" of a query position is the Shannon entropy (in bits)
    of that row's post-softmax distribution over key positions -- higher
    means the head spreads attention diffusely across many positions,
    lower means it concentrates on one or a few positions.
  - "Mean attention distance" of a query position is the attention-weighted
    average of |query_index - key_index| -- how far, on average, that head
    looks back along the sequence. A pure "attend to the previous token"
    head has mean distance ~1; a head that averages over the whole context
    has a mean distance close to half the sequence length.
Both are computed per (layer, head) by averaging over query positions and
batch, so each number is one scalar per head -- this is what the entropy/
distance heatmaps and summary tables plot.
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import torch

# Matplotlib's default font (DejaVu Sans) has no Devanagari glyphs, so tick
# labels showing Nepali/Nepali tokens would silently render as empty boxes
# without this -- Noto Sans Devanagari is installed system-wide on this
# project's dev machine and covers the full script.
plt.rcParams["font.family"] = ["Noto Sans Devanagari", "DejaVu Sans"]


def attention_entropy(attn_weights: torch.Tensor) -> torch.Tensor:
    """Per-(layer already selected, head) mean attention entropy, in bits.

    Args:
        attn_weights: (B, n_heads, T, T) post-softmax attention weights for
            one layer (as returned per-layer by `TransformerLM.
            forward_with_attention`).

    Returns:
        (n_heads,) tensor: mean entropy across batch and query position.
        Query position 0 (which can only attend to itself, entropy always
        exactly 0) is included deliberately, not masked out -- it is a real,
        if trivial, part of what the head does at that position, and
        excluding it would bias the mean toward artificially higher entropy.
    """
    eps = 1e-12
    # Shannon entropy per query row: -sum(p * log2(p)), safe at p=0 since
    # p*log(p) -> 0 in the limit; adding eps avoids log(0) without
    # meaningfully changing the result (weights are float32 softmax outputs,
    # never exactly representable as sub-eps except at true zeros from the
    # causal mask, which contribute ~0 to the sum either way).
    row_entropy = -(attn_weights * torch.log2(attn_weights + eps)).sum(dim=-1)  # (B, n_heads, T)
    return row_entropy.mean(dim=(0, 2))  # (n_heads,)


def mean_attention_distance(attn_weights: torch.Tensor) -> torch.Tensor:
    """Per-head mean attention distance: how far back each head looks.

    Args:
        attn_weights: (B, n_heads, T, T) post-softmax attention weights for
            one layer.

    Returns:
        (n_heads,) tensor: attention-weighted mean |query_pos - key_pos|,
        averaged over batch and query position.
    """
    B, n_heads, T, _ = attn_weights.shape
    query_pos = torch.arange(T, device=attn_weights.device).view(T, 1)
    key_pos = torch.arange(T, device=attn_weights.device).view(1, T)
    distance = (query_pos - key_pos).abs().float()  # (T, T)

    # Weighted average distance per query row, then mean over batch/query.
    weighted_distance = (attn_weights * distance).sum(dim=-1)  # (B, n_heads, T)
    return weighted_distance.mean(dim=(0, 2))  # (n_heads,)


def plot_attention_heatmap(
    attn_weights: torch.Tensor,
    layer_idx: int,
    head_indices: list[int],
    tokens: list[str],
    out_path,
    language: str,
):
    """Plot query-vs-key attention heatmaps for several heads of one layer.

    Args:
        attn_weights: (n_heads, T, T) attention weights for ONE example
            (batch already indexed out) at one layer.
        layer_idx: Which layer this is, for the title.
        head_indices: Which heads to plot (one subplot each).
        tokens: The T token strings (in order) this attention was computed
            over -- used as tick labels so query/key positions are readable
            text, not just integer indices.
        out_path: Destination PNG path.
        language: Label for the title (e.g. "Nepali (Model L)").

    Returns:
        `out_path`.
    """
    n_plots = len(head_indices)
    fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 6))
    if n_plots == 1:
        axes = [axes]

    for ax, head_idx in zip(axes, head_indices):
        weights = attn_weights[head_idx].numpy()
        im = ax.imshow(weights, cmap="viridis", vmin=0.0, vmax=weights.max())
        ax.set_title(f"Layer {layer_idx}, Head {head_idx}")
        ax.set_xlabel("Key position")
        ax.set_ylabel("Query position")
        if len(tokens) <= 20:
            ax.set_xticks(range(len(tokens)))
            ax.set_xticklabels(tokens, rotation=90, fontsize=7)
            ax.set_yticks(range(len(tokens)))
            ax.set_yticklabels(tokens, fontsize=7)
        fig.colorbar(im, ax=ax, label="Attention weight", fraction=0.046, pad=0.04)

    fig.suptitle(f"{language}: attention weights, layer {layer_idx}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_entropy_distance_summary(
    entropy_by_layer: dict[int, np.ndarray],
    distance_by_layer: dict[int, np.ndarray],
    out_path,
    language: str,
):
    """Plot per-head entropy and mean attention distance across all layers.

    Args:
        entropy_by_layer: {layer_idx: (n_heads,) array of mean entropy (bits)}.
        distance_by_layer: {layer_idx: (n_heads,) array of mean distance}.
        out_path: Destination PNG path.
        language: Label for the title.

    Returns:
        `out_path`.
    """
    layers = sorted(entropy_by_layer.keys())
    n_heads = len(entropy_by_layer[layers[0]])

    fig, (ax_entropy, ax_distance) = plt.subplots(1, 2, figsize=(14, 6))

    for head in range(n_heads):
        entropy_series = [entropy_by_layer[layer][head] for layer in layers]
        distance_series = [distance_by_layer[layer][head] for layer in layers]
        ax_entropy.plot(layers, entropy_series, marker="o", label=f"Head {head}")
        ax_distance.plot(layers, distance_series, marker="o", label=f"Head {head}")

    ax_entropy.set_title(f"{language}: mean attention entropy by layer")
    ax_entropy.set_xlabel("Layer")
    ax_entropy.set_ylabel("Mean entropy (bits)")
    ax_entropy.legend(fontsize=7, ncol=2)
    ax_entropy.grid(alpha=0.3)

    ax_distance.set_title(f"{language}: mean attention distance by layer")
    ax_distance.set_xlabel("Layer")
    ax_distance.set_ylabel("Mean attention distance (positions)")
    ax_distance.legend(fontsize=7, ncol=2)
    ax_distance.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path
