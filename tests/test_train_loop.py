"""Tests for the training loop's scheduler, optimizer grouping, and resume
guards (hindi/train/train.py and nepali/train/train.py -- identical code,
tested once via Hindi's copy).

Each test here pins a bug that was actually present in the first version of
the training loop and found during review, so these are regression tests in
the literal sense rather than speculative coverage.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hindi" / "model"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hindi" / "train"))

import torch  # noqa: E402

from transformer import TransformerLM  # noqa: E402
from train import (  # noqa: E402
    _check_resume_config_matches,
    build_lr_scheduler,
    build_param_groups,
)


def _lr_trajectory(warmup_steps: int, total_steps: int, peak_lr: float = 3e-4) -> list[float]:
    """LR actually in force at each optimizer step, in order."""
    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.AdamW([param], lr=peak_lr)
    scheduler = build_lr_scheduler(optimizer, warmup_steps, total_steps)
    trajectory = []
    for _ in range(total_steps):
        trajectory.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    return trajectory


def test_first_optimizer_step_has_nonzero_lr():
    """Regression: the original `step / warmup_steps` lambda made the very
    first optimizer step run at exactly LR 0 -- a wasted no-op update."""
    trajectory = _lr_trajectory(warmup_steps=10, total_steps=50)
    assert trajectory[0] > 0.0


def test_warmup_reaches_peak_exactly_at_warmup_steps():
    warmup_steps, peak_lr = 10, 3e-4
    trajectory = _lr_trajectory(warmup_steps, total_steps=50, peak_lr=peak_lr)
    assert trajectory[warmup_steps - 1] == pytest.approx(peak_lr)
    # Strictly increasing through warmup, and never above peak afterwards.
    assert all(a < b for a, b in zip(trajectory[: warmup_steps - 1], trajectory[1:warmup_steps]))
    assert max(trajectory) == pytest.approx(peak_lr)


def test_cosine_decays_to_min_lr_ratio():
    peak_lr, warmup_steps, total_steps = 3e-4, 5, 40
    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.AdamW([param], lr=peak_lr)
    scheduler = build_lr_scheduler(optimizer, warmup_steps, total_steps)

    trajectory = []
    for _ in range(total_steps):
        trajectory.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()

    # `trajectory` holds the LR *before* each step, so the schedule's final
    # value is the one in force once all total_steps steps have completed.
    # Default min_lr_ratio is 0.1, so the floor is 10% of peak.
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1 * peak_lr, rel=1e-6)
    # Monotonically non-increasing after warmup.
    post = trajectory[warmup_steps:]
    assert all(a >= b - 1e-15 for a, b in zip(post, post[1:]))


def test_layernorm_and_bias_params_are_excluded_from_weight_decay():
    """Regression: a blanket `weight_decay` on model.parameters() also decays
    LayerNorm gains toward zero, fighting the normalization itself."""
    model = TransformerLM(vocab_size=256, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_seq_len=32)
    groups = build_param_groups(model, weight_decay=0.1)

    assert len(groups) == 2
    decay_group = next(g for g in groups if g["weight_decay"] > 0)
    no_decay_group = next(g for g in groups if g["weight_decay"] == 0)

    assert all(p.dim() >= 2 for p in decay_group["params"])
    assert all(p.dim() < 2 for p in no_decay_group["params"])
    assert len(no_decay_group["params"]) > 0, "expected LayerNorm/bias params to exist"

    # Every LayerNorm weight/bias must be in the no-decay group specifically.
    no_decay_ids = {id(p) for p in no_decay_group["params"]}
    for name, param in model.named_parameters():
        if "ln" in name or name.endswith(".bias"):
            assert id(param) in no_decay_ids, f"{name} should not be weight-decayed"


def test_param_groups_cover_every_parameter_exactly_once():
    """The tied lm_head/token_emb weight must not appear in both groups (or
    twice in one), which would double-apply decay and inflate the count."""
    model = TransformerLM(vocab_size=256, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_seq_len=32)
    groups = build_param_groups(model, weight_decay=0.1)

    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids)), "a parameter appears in more than one group"
    assert sum(p.numel() for g in groups for p in g["params"]) == model.num_parameters()


def _config(**overrides) -> dict:
    base = {
        "model": {"d_model": 512, "n_layers": 8},
        "total_steps": 1000,
        "warmup_steps": 100,
        "peak_lr": 3e-4,
        "grad_accum_steps": 4,
        "batch_size": 32,
        "seed": 0,
    }
    base.update(overrides)
    return base


def test_resume_rejects_changed_total_steps():
    """Regression: relaunching with a different --total-steps silently
    re-shaped the cosine schedule mid-run, so the two halves of the run
    followed different LR curves with nothing flagging it."""
    with pytest.raises(ValueError, match="total_steps"):
        _check_resume_config_matches(_config(), _config(total_steps=2000), Path("ckpt.pt"))


def test_resume_rejects_changed_model_shape():
    with pytest.raises(ValueError, match="model"):
        _check_resume_config_matches(
            _config(), _config(model={"d_model": 256, "n_layers": 8}), Path("ckpt.pt")
        )


def test_resume_allows_changed_batch_size_and_seed():
    """These don't define the LR curve or the weights' shape, so changing
    them across a resume is legitimate (e.g. moving to a smaller GPU)."""
    _check_resume_config_matches(_config(), _config(batch_size=8, seed=123), Path("ckpt.pt"))


def test_resume_accepts_identical_config():
    _check_resume_config_matches(_config(), _config(), Path("ckpt.pt"))
