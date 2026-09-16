"""Plot Nepali pretraining loss, standard model vs. no-positional-embedding
ablation, from their respective train_log files.

Same load/plot split as report/phase2/plot_loss_curves.py: parsing (compute)
and matplotlib calls (visualize) are kept in separate functions.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt


@dataclass
class LossHistory:
    label: str
    train_steps: list[int]
    train_losses: list[float]
    val_steps: list[int]
    val_losses: list[float]


def load_loss_history(log_path: Path, label: str) -> LossHistory:
    """Parse a JSONL train log (one dict per line) into train/val series."""
    train_steps, train_losses = [], []
    val_steps, val_losses = [], []
    with open(log_path, encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            if "train_loss" in record:
                train_steps.append(record["step"])
                train_losses.append(record["train_loss"])
            if "val_loss" in record:
                val_steps.append(record["step"])
                val_losses.append(record["val_loss"])
    return LossHistory(label, train_steps, train_losses, val_steps, val_losses)


def plot_loss_curves(histories: list[LossHistory], out_path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 6))
    colors = {"Nepali -- standard": "#1F6F8B", "Nepali -- no positional embedding": "#C2571A"}

    for history in histories:
        color = colors.get(history.label)
        ax.plot(
            history.train_steps, history.train_losses,
            color=color, linestyle="-", alpha=0.8, label=f"{history.label} (train)",
        )
        ax.plot(
            history.val_steps, history.val_losses,
            color=color, linestyle="--", marker="o", markersize=4,
            label=f"{history.label} (validation)",
        )

    ax.set_title("Nepali pretraining loss: standard model vs. no-positional-embedding ablation")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Cross-entropy loss (nats)")
    ax.legend()
    ax.grid(alpha=0.3)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    standard = load_loss_history(
        repo_root / "checkpoints" / "nepali" / "train_log.jsonl", "Nepali -- standard"
    )
    ablation = load_loss_history(
        repo_root / "bonus" / "train_log.txt", "Nepali -- no positional embedding"
    )
    out = plot_loss_curves([standard, ablation], Path(__file__).parent / "plots" / "ablation_vs_standard_loss.png")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
