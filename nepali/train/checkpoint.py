"""Checkpoint save/resume for pretraining.

The assignment requires that a checkpoint bundle model weights, optimizer
state, scheduler state, the current training step, and the run's
configuration together, so that an interrupted Colab session can resume
training from exactly where it left off (same step count, same optimizer
momentum/variance estimates, same point on the LR schedule) rather than
restarting cold.

Everything lives in a single `.pt` file per checkpoint -- no separate
sidecar files to keep in sync, which is exactly the kind of split state that
made past cleaning-pipeline reruns error-prone in Phase 1 (see CLAUDE.md).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    step: int,
    config: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> None:
    """Write one resumable checkpoint.

    Args:
        path: Destination `.pt` file. Parent directory is created if needed.
        model: The model being trained.
        optimizer: Its optimizer (AdamW), so momentum/variance estimates
            survive a resume instead of resetting to zero.
        scheduler: The LR scheduler, so a resumed run continues from the
            correct point on the schedule rather than restarting warmup.
        step: Current global training step (number of optimizer steps taken
            so far), used both to resume and to name/sort checkpoints.
        config: The run's hyperparameters/config, saved alongside the weights
            so the checkpoint is self-describing and reproducible without the
            original launch command.
        extra: Optional additional fields (e.g. best validation loss so far)
            to persist across a resume.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "config": config,
    }
    if extra:
        payload["extra"] = extra
    # Write to a temp file and rename, so a crash mid-write (Colab
    # disconnects, OOM kill) can never leave a corrupt/truncated checkpoint
    # at the canonical path -- the resume path always sees either the old
    # checkpoint or a fully-written new one, never a half-written one.
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def load_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load a checkpoint written by :func:`save_checkpoint`, in place.

    Args:
        path: Checkpoint `.pt` file to load.
        model: Model to load weights into (mutated in place).
        optimizer: If given, its state is restored in place (so momentum/
            variance estimates resume rather than reset).
        scheduler: If given, its state is restored in place (so the LR
            schedule resumes rather than restarting warmup).
        map_location: Passed to `torch.load`; use "cpu" then `.to(device)`
            on the model afterwards to avoid assuming the checkpoint's
            original device is available on the resuming machine.

    Returns:
        Dict with at least `step` (int) and `config` (dict), so the caller's
        training loop knows exactly which step to resume from.
    """
    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in payload:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in payload:
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    return {
        "step": payload["step"],
        "config": payload["config"],
        "extra": payload.get("extra", {}),
    }


def find_latest_checkpoint(checkpoint_dir: Path) -> Path | None:
    """Return the highest-step checkpoint in a directory, or None if empty.

    Checkpoints are named `step_<N>.pt`; sorting by the numeric step (not by
    filename string or mtime) avoids ambiguity if a directory was copied and
    mtimes don't reflect training order.
    """
    checkpoint_dir = Path(checkpoint_dir)
    if not checkpoint_dir.exists():
        return None
    candidates = []
    for p in checkpoint_dir.glob("step_*.pt"):
        try:
            step = int(p.stem.split("_")[1])
        except (IndexError, ValueError):
            continue
        candidates.append((step, p))
    if not candidates:
        return None
    return max(candidates, key=lambda pair: pair[0])[1]
