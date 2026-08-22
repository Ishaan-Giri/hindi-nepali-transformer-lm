"""Tests for checkpoint save/resume (hindi/train/checkpoint.py and
nepali/train/checkpoint.py -- identical code, tested once via Hindi's copy).

The spec makes resumable checkpointing mandatory: "A run that cannot resume
after interruption will lose marks." These tests pin the actual guarantee
that matters -- that resuming restores model weights, optimizer state (so
Adam's momentum/variance don't reset to zero), scheduler state (so the LR
schedule continues rather than restarting), and the training step counter,
byte-for-bit, not just approximately.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hindi" / "model"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hindi" / "train"))

import torch  # noqa: E402

from transformer import TransformerLM  # noqa: E402
from checkpoint import find_latest_checkpoint, load_checkpoint, save_checkpoint  # noqa: E402


def _tiny_model() -> TransformerLM:
    return TransformerLM(vocab_size=100, d_model=16, n_layers=2, n_heads=2, d_ff=32, max_seq_len=16)


def _make_run(seed: int):
    torch.manual_seed(seed)
    model = _tiny_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda step: 1.0 / (step + 1))
    return model, optimizer, scheduler


def _take_optimizer_step(model, optimizer, scheduler, seed: int):
    torch.manual_seed(seed)
    ids = torch.randint(0, 100, (2, 8))
    targets = torch.randint(0, 100, (2, 8))
    _, loss = model(ids, targets)
    loss.backward()
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad()


def test_save_creates_single_file_with_all_required_fields(tmp_path):
    model, optimizer, scheduler = _make_run(seed=0)
    _take_optimizer_step(model, optimizer, scheduler, seed=1)

    ckpt_path = tmp_path / "step_1.pt"
    save_checkpoint(ckpt_path, model, optimizer, scheduler, step=1, config={"lr": 1e-3})

    assert ckpt_path.exists()
    payload = torch.load(ckpt_path, weights_only=False)
    for key in ("step", "model_state_dict", "optimizer_state_dict", "scheduler_state_dict", "config"):
        assert key in payload, f"missing required checkpoint field: {key}"
    assert payload["step"] == 1
    assert payload["config"] == {"lr": 1e-3}


def test_load_restores_weights_optimizer_and_scheduler_exactly(tmp_path):
    model_a, opt_a, sched_a = _make_run(seed=0)
    _take_optimizer_step(model_a, opt_a, sched_a, seed=1)
    _take_optimizer_step(model_a, opt_a, sched_a, seed=2)

    ckpt_path = tmp_path / "step_2.pt"
    save_checkpoint(ckpt_path, model_a, opt_a, sched_a, step=2, config={})

    # Fresh model/optimizer/scheduler, deliberately different init seed, to
    # prove restoration comes from the checkpoint and not from a lucky seed match.
    model_b, opt_b, sched_b = _make_run(seed=999)
    state = load_checkpoint(ckpt_path, model_b, opt_b, sched_b)

    assert state["step"] == 2

    for (na, pa), (nb, pb) in zip(model_a.state_dict().items(), model_b.state_dict().items()):
        assert na == nb
        assert torch.equal(pa, pb), f"weight mismatch after load: {na}"

    # Adam's per-parameter running moment estimates must survive the resume --
    # otherwise a resumed run's early updates behave like a cold restart.
    sd_a = opt_a.state_dict()["state"]
    sd_b = opt_b.state_dict()["state"]
    assert len(sd_a) == len(sd_b) and len(sd_a) > 0
    for k in sd_a:
        assert torch.equal(sd_a[k]["exp_avg"], sd_b[k]["exp_avg"])
        assert torch.equal(sd_a[k]["exp_avg_sq"], sd_b[k]["exp_avg_sq"])

    assert sched_a.state_dict()["_step_count"] == sched_b.state_dict()["_step_count"]
    assert sched_a.get_last_lr() == sched_b.get_last_lr()


def test_resumed_training_matches_uninterrupted_training_step_by_step(tmp_path):
    """The real end-to-end guarantee: train 4 steps in one process, save at
    step 2, reload into a fresh process-like state, and continue for the
    remaining 2 steps -- the final weights must exactly match a run that
    never stopped, given the same data order and RNG draws throughout."""
    # Uninterrupted reference run: 4 steps straight through.
    model_ref, opt_ref, sched_ref = _make_run(seed=0)
    for i in range(4):
        _take_optimizer_step(model_ref, opt_ref, sched_ref, seed=100 + i)

    # Interrupted run: 2 steps, checkpoint, "restart" into new objects, resume.
    model_a, opt_a, sched_a = _make_run(seed=0)
    for i in range(2):
        _take_optimizer_step(model_a, opt_a, sched_a, seed=100 + i)
    ckpt_path = tmp_path / "step_2.pt"
    rng_state = torch.get_rng_state()
    save_checkpoint(
        ckpt_path, model_a, opt_a, sched_a, step=2, config={}, extra={"rng_state": rng_state}
    )

    model_b, opt_b, sched_b = _make_run(seed=0)  # simulates a fresh process re-running the same launch command
    state = load_checkpoint(ckpt_path, model_b, opt_b, sched_b)
    torch.set_rng_state(state["extra"]["rng_state"])
    for i in range(2, 4):
        _take_optimizer_step(model_b, opt_b, sched_b, seed=100 + i)

    for (na, pa), (nb, pb) in zip(model_ref.state_dict().items(), model_b.state_dict().items()):
        assert torch.equal(pa, pb), f"resumed run diverged from uninterrupted run at weight: {na}"


def test_find_latest_checkpoint_picks_highest_step_not_newest_mtime(tmp_path):
    model, optimizer, scheduler = _make_run(seed=0)
    save_checkpoint(tmp_path / "step_100.pt", model, optimizer, scheduler, step=100, config={})
    save_checkpoint(tmp_path / "step_20.pt", model, optimizer, scheduler, step=20, config={})
    save_checkpoint(tmp_path / "step_5.pt", model, optimizer, scheduler, step=5, config={})

    latest = find_latest_checkpoint(tmp_path)
    assert latest is not None
    assert latest.name == "step_100.pt"


def test_find_latest_checkpoint_returns_none_when_empty(tmp_path):
    assert find_latest_checkpoint(tmp_path) is None
    assert find_latest_checkpoint(tmp_path / "does_not_exist") is None


def test_save_is_atomic_no_partial_file_left_on_crash(tmp_path, monkeypatch):
    """save_checkpoint must never leave a corrupt file at the canonical path
    if the write is interrupted partway -- the temp-file-then-rename pattern
    is what guarantees this."""
    model, optimizer, scheduler = _make_run(seed=0)
    ckpt_path = tmp_path / "step_1.pt"

    real_save = torch.save

    def crashing_save(obj, f, *a, **kw):
        real_save(obj, f, *a, **kw)
        raise RuntimeError("simulated crash mid-write")

    monkeypatch.setattr(torch, "save", crashing_save)
    with pytest.raises(RuntimeError):
        save_checkpoint(ckpt_path, model, optimizer, scheduler, step=1, config={})

    # The canonical path must not exist (only the .tmp file does) -- a
    # resume attempt must not pick up a half-written checkpoint.
    assert not ckpt_path.exists()
    assert (tmp_path / "step_1.pt.tmp").exists()
