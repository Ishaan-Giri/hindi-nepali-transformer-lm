"""Plot pretraining loss curves for Model H and Model L from their
train_log.jsonl files (written incrementally by hindi/train/train.py and
nepali/train/train.py during pretraining).

Computation (parsing the JSONL logs) and visualization (matplotlib) are kept
in separate functions per the assignment's guideline. Every plot includes a
title, axis labels, and a legend distinguishing train/val and the two
languages, since the assignment can zero a plot's marks for missing any of
these.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt


@dataclass
class LossHistory:
    """One model's parsed training log, split into train/val series."""

    language: str
    train_steps: list[int]
    train_losses: list[float]
    val_steps: list[int]
    val_losses: list[float]


def load_loss_history(log_path: Path, language: str) -> LossHistory:
    """Parse a train_log.jsonl file into separate train/val loss series.

    Args:
        log_path: Path to the `train_log.jsonl` written by `train.py`.
        language: Label recorded on the result (e.g. "Hindi (Model H)").

    Returns:
        Populated :class:`LossHistory`, in step order (the log is already
        append-only and monotonic in step, so no sorting is needed).
    """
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

    return LossHistory(
        language=language,
        train_steps=train_steps,
        train_losses=train_losses,
        val_steps=val_steps,
        val_losses=val_losses,
    )


def plot_loss_curves(histories: list[LossHistory], out_path: Path) -> Path:
    """Plot train and validation loss curves for one or more models.

    Args:
        histories: One :class:`LossHistory` per model to overlay.
        out_path: Destination PNG path; parent directories are created.

    Returns:
        `out_path`, for convenient chaining.
    """
    fig, ax = plt.subplots(figsize=(9, 6))

    # A distinct color per language, solid line for train and dashed for
    # val, so all four series (2 languages x train/val) stay visually
    # distinguishable without relying on color alone.
    colors = {"Hindi (Model H)": "#C2571A", "Nepali (Model L)": "#1F6F8B"}

    for history in histories:
        color = colors.get(history.language, None)
        if history.train_steps:
            ax.plot(
                history.train_steps,
                history.train_losses,
                color=color,
                linestyle="-",
                alpha=0.8,
                label=f"{history.language} -- train",
            )
        if history.val_steps:
            ax.plot(
                history.val_steps,
                history.val_losses,
                color=color,
                linestyle="--",
                marker="o",
                markersize=4,
                label=f"{history.language} -- validation",
            )

    ax.set_title("Pretraining loss: Model H (Hindi) vs. Model L (Nepali)")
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
    """Load both languages' logs (if present) and write the comparison plot."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hindi-log", type=Path, default=None)
    parser.add_argument("--nepali-log", type=Path, default=None)
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).parent / "plots" / "pretrain_loss_curves.png"
    )
    args = parser.parse_args()

    histories = []
    if args.hindi_log and args.hindi_log.exists():
        histories.append(load_loss_history(args.hindi_log, "Hindi (Model H)"))
    if args.nepali_log and args.nepali_log.exists():
        histories.append(load_loss_history(args.nepali_log, "Nepali (Model L)"))

    if not histories:
        raise SystemExit("no log files found -- pass --hindi-log and/or --nepali-log")

    out = plot_loss_curves(histories, args.out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
