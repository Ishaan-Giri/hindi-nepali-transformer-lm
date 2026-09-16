"""Plot the perplexity vs. bits-per-byte reversal between Model H (Hindi)
and Model L (Nepali) on the test split.

Two small bar charts side by side, since perplexity and BPB live on very
different scales (~30-40 vs ~0.5) and cannot share one y-axis without
hiding the BPB gap. Numbers are copied from report/phase2/eval_results_*.json
(the actual driver output), not recomputed here -- this script is only the
visualization step.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

# Test-split numbers, from report/phase2/eval_results_hindi.json / _nepali.json.
PERPLEXITY = {"Hindi (H)": 31.45, "Nepali (L)": 38.58}
BPB = {"Hindi (H)": 0.5568, "Nepali (L)": 0.4792}


def plot_ppl_vs_bpb(out_path: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3.6))
    colors = ["#C2571A", "#1F6F8B"]

    ax1.bar(list(PERPLEXITY.keys()), list(PERPLEXITY.values()), color=colors)
    ax1.set_title("Perplexity (test)")
    ax1.set_ylabel("Perplexity (lower = better)")
    ax1.grid(axis="y", alpha=0.3)

    ax2.bar(list(BPB.keys()), list(BPB.values()), color=colors)
    ax2.set_title("Bits-per-byte (test)")
    ax2.set_ylabel("Bits per byte (lower = better)")
    ax2.grid(axis="y", alpha=0.3)

    fig.suptitle("Model H vs. Model L: perplexity and BPB rank them oppositely")
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    out = plot_ppl_vs_bpb(Path(__file__).parent / "plots" / "ppl_vs_bpb.png")
    print(f"wrote {out}")
