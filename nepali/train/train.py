"""Pretraining loop for the Nepali (Model L) decoder-only Transformer.

AdamW + cosine LR schedule with linear warmup, periodic validation, and
mandatory resumable checkpointing (weights + optimizer state + scheduler
state + step + config in one file, see checkpoint.py). Designed to run
unattended on a Colab GPU session that may be interrupted at any time --
re-running this script with the same --checkpoint-dir picks up from the
latest saved step rather than restarting.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from nepali.model.transformer import TransformerLM  # noqa: E402
from nepali.train.checkpoint import (  # noqa: E402
    find_latest_checkpoint,
    load_checkpoint,
    save_checkpoint,
)
from nepali.train.data import build_dataloader  # noqa: E402


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer, warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.1
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup followed by cosine decay to `min_lr_ratio` * peak LR.

    Returned as a LambdaLR (a pure function of step count) rather than
    chaining separate warmup/decay scheduler objects, so its entire state is
    just the step counter -- trivial to checkpoint and resume exactly.
    """

    def lr_lambda(step: int) -> float:
        # `step` is LambdaLR's 0-based counter, consulted *before* optimizer
        # step number `step + 1` runs. Using `(step + 1) / warmup_steps`
        # rather than `step / warmup_steps` matters: the latter makes the
        # very first optimizer step run at exactly LR 0, i.e. a wasted
        # no-op update, and only reaches peak LR one step late.
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(1.0, progress)
        cosine = 0.5 * (1 + torch.cos(torch.tensor(progress * 3.141592653589793)).item())
        return min_lr_ratio + (1 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def build_param_groups(model: torch.nn.Module, weight_decay: float) -> list[dict]:
    """Split parameters into decayed and non-decayed groups.

    Weight decay belongs on the weight matrices (embeddings, attention and
    FFN projections) but not on LayerNorm gains/biases or any bias vector:
    decaying a LayerNorm's learned gain toward zero directly fights the
    normalization it is supposed to perform, and biases have no
    scale-regularization rationale. Applying one blanket `weight_decay` to
    `model.parameters()` silently does both.

    Tensors are classified by dimensionality (>=2 -> matrix -> decay) rather
    than by name matching, so the rule keeps working if layers are renamed.
    """
    decay_params = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    no_decay_params = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    return [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]


@torch.no_grad()
def evaluate(
    model: TransformerLM, val_loader, device: torch.device, max_batches: int, use_amp: bool = False
) -> float:
    """Mean cross-entropy loss over up to `max_batches` validation batches."""
    model.eval()
    total_loss = 0.0
    n_batches = 0
    for input_ids, targets in val_loader:
        input_ids, targets = input_ids.to(device), targets.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            _, loss = model(input_ids, targets)
        total_loss += loss.item()
        n_batches += 1
        if n_batches >= max_batches:
            break
    model.train()
    return total_loss / max(1, n_batches)


#: Config fields that define the shape of the run itself. Changing any of
#: them partway through means the resumed half is a different experiment from
#: the first half -- most importantly `total_steps` and `warmup_steps`, which
#: define the LR curve, and the model dims, which must match the saved weights.
_RESUME_CRITICAL_FIELDS = ("model", "total_steps", "warmup_steps", "peak_lr", "grad_accum_steps")


def _check_resume_config_matches(saved: dict, current: dict, checkpoint_path: Path) -> None:
    """Refuse to resume when the run's defining hyperparameters have changed.

    Without this check a resumed run silently continues on a *different* LR
    schedule (e.g. relaunching with a different --total-steps re-shapes the
    cosine decay), producing a training curve that no single config
    describes and that nothing in the logs would flag.
    """
    mismatches = [
        f"  {field}: checkpoint has {saved.get(field)!r}, this run passed {current.get(field)!r}"
        for field in _RESUME_CRITICAL_FIELDS
        if saved.get(field) != current.get(field)
    ]
    if mismatches:
        raise ValueError(
            f"cannot resume from {checkpoint_path}: run configuration changed.\n"
            + "\n".join(mismatches)
            + "\n\nRelaunch with the original values, or start a fresh run in a new "
            "--checkpoint-dir. (Fields that may safely differ across a resume: "
            "batch_size, seed, and all logging/eval/save intervals.)"
        )


def train(args: argparse.Namespace) -> None:
    """Run (or resume) a full pretraining loop from a parsed CLI namespace."""
    # Seeded before anything else touches the RNG (model weight init,
    # dropout masks, DataLoader shuffling if ever added) so a from-scratch
    # run is reproducible run-to-run given the same seed and inputs.
    torch.manual_seed(args.seed)

    with open(args.config) as f:
        model_cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_dir = Path(args.checkpoint_dir)
    log_path = checkpoint_dir / "train_log.jsonl"

    model = TransformerLM(
        vocab_size=model_cfg["vocab_size"],
        d_model=model_cfg["d_model"],
        n_layers=model_cfg["n_layers"],
        n_heads=model_cfg["n_heads"],
        d_ff=model_cfg["d_ff"],
        max_seq_len=model_cfg["max_seq_len"],
        dropout=model_cfg["dropout"],
        attn_dropout=model_cfg["attn_dropout"],
        # Optional-bonus ablation. Absent from the standard configs, so it
        # defaults to True and every existing config/checkpoint is unaffected;
        # the ablation config sets it False. Read from the config (not a CLI
        # flag) so it is recorded in every checkpoint's saved config and the
        # eval scripts can rebuild the right architecture without being told.
        use_pos_emb=model_cfg.get("use_pos_emb", True),
    ).to(device)

    optimizer = torch.optim.AdamW(
        build_param_groups(model, args.weight_decay), lr=args.peak_lr, betas=(0.9, 0.95)
    )
    scheduler = build_lr_scheduler(optimizer, args.warmup_steps, args.total_steps)

    # AMP (fp16 autocast + gradient scaling) matters most on a free-tier T4:
    # it roughly halves activation memory and uses the GPU's fp16 tensor
    # cores, which is the difference between fitting this model/batch size
    # on 15GB VRAM or not. Disabled by default and a no-op on CPU regardless
    # of the flag, since CPU autocast+GradScaler is unsupported/pointless.
    use_amp = args.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    run_config = {
        "model": model_cfg,
        "peak_lr": args.peak_lr,
        "weight_decay": args.weight_decay,
        "warmup_steps": args.warmup_steps,
        "total_steps": args.total_steps,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "seed": args.seed,
    }

    start_step = 0
    latest = find_latest_checkpoint(checkpoint_dir)
    if latest is not None:
        state = load_checkpoint(latest, model, optimizer, scheduler, map_location=device)
        _check_resume_config_matches(state["config"], run_config, latest)
        start_step = state["step"]
        rng_state = state["extra"].get("rng_state")
        if rng_state is not None:
            # Restore the RNG's own state (not re-seed) so dropout draws
            # continue from where the interrupted run left off, instead of
            # replaying the same sequence of draws already consumed before
            # the checkpoint was written.
            torch.set_rng_state(rng_state.cpu())
        scaler_state = state["extra"].get("scaler_state")
        if scaler_state is not None and use_amp:
            # Restores the scale factor GradScaler had converged to, so a
            # resumed run doesn't repeat the initial ramp-up/down cycle it
            # takes to find a stable loss-scale.
            scaler.load_state_dict(scaler_state)
        print(f"resumed from {latest} at step {start_step}", flush=True)
    else:
        print("no checkpoint found, starting from scratch", flush=True)

    train_loader = build_dataloader(
        args.train_shards, args.tokenizer, model_cfg["max_seq_len"], args.batch_size
    )
    val_loader = build_dataloader(
        args.val_shards, args.tokenizer, model_cfg["max_seq_len"], args.batch_size
    )

    model.train()
    step = start_step
    accum_loss = 0.0
    accum_count = 0
    last_log_time = time.time()

    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # NOTE on resume fidelity: a resumed run always restarts the training
    # DataLoader from the first document in `--train-shards`, not from
    # whatever document the interrupted run had reached. Model weights,
    # optimizer/scheduler state, step count, and the dropout RNG state all
    # resume exactly; only "position within the current pass over the
    # corpus" does not. At this corpus size (~500M tokens/language) and with
    # `total_steps` set well below one full epoch, this means a resumed run
    # may briefly re-see some already-trained documents rather than skipping
    # ahead -- equivalent in effect to slightly oversampling the start of
    # the shard order, not a correctness bug. Byte-exact resume would require
    # persisting a per-shard read offset, which is not worth the added
    # complexity for that effect size.
    train_iter = iter(train_loader)
    optimizer.zero_grad()

    # `with` rather than a bare open()/close() pair: on a Colab interruption
    # (KeyboardInterrupt, OOM kill of a child worker, any exception) the log
    # file must still be flushed and closed, otherwise the final buffered
    # log lines -- exactly the ones describing what happened just before the
    # failure -- are lost.
    with open(log_path, "a") as log_file:

        def log_record(record: dict) -> None:
            """Emit one JSONL record to both stdout and the run's log file."""
            line = json.dumps(record)
            print(line, flush=True)
            log_file.write(line + "\n")
            log_file.flush()

        while step < args.total_steps:
            for micro_step in range(args.grad_accum_steps):
                try:
                    input_ids, targets = next(train_iter)
                except StopIteration:
                    # Epoch boundary: PackedTokenDataset re-reads the shard
                    # directory from the start on the next iteration.
                    train_iter = iter(train_loader)
                    input_ids, targets = next(train_iter)

                input_ids, targets = input_ids.to(device), targets.to(device)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    _, loss = model(input_ids, targets)
                    scaled_loss = loss / args.grad_accum_steps
                # GradScaler multiplies the loss before backward so fp16
                # gradients don't underflow to zero; disabled (use_amp=False)
                # this is a plain no-op backward.
                scaler.scale(scaled_loss).backward()
                accum_loss += loss.item()
                accum_count += 1

            # Gradients must be unscaled before clipping -- clipping the
            # still-scaled gradients against max_norm=1.0 would clip almost
            # everything, since the scaled gradients are ~2^16x too large.
            # scaler.unscale_ is a no-op when use_amp is False.
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()
            step += 1

            if step % args.log_every == 0:
                mean_loss = accum_loss / max(1, accum_count)
                accum_loss, accum_count = 0.0, 0
                now = time.time()
                log_record(
                    {
                        "step": step,
                        "train_loss": mean_loss,
                        "lr": scheduler.get_last_lr()[0],
                        "seconds_per_log_interval": now - last_log_time,
                    }
                )
                last_log_time = now

            if step % args.eval_every == 0 or step == args.total_steps:
                log_record(
                    {
                        "step": step,
                        "val_loss": evaluate(model, val_loader, device, args.eval_batches, use_amp),
                    }
                )

            if step % args.save_every == 0 or step == args.total_steps:
                ckpt_path = checkpoint_dir / f"step_{step}.pt"
                save_checkpoint(
                    ckpt_path, model, optimizer, scheduler, step, run_config,
                    extra={
                        "rng_state": torch.get_rng_state(),
                        "scaler_state": scaler.state_dict() if use_amp else None,
                    },
                )
                print(f"saved checkpoint: {ckpt_path}", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    """CLI for pretraining. Every hyperparameter here is also written into
    each checkpoint's `config`, so a run is reproducible from the checkpoint
    alone even if this command line is lost."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Model architecture YAML config")
    parser.add_argument("--tokenizer", type=Path, required=True, help="SentencePiece .model file")
    parser.add_argument("--train-shards", type=Path, required=True)
    parser.add_argument("--val-shards", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--peak-lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--total-steps", type=int, required=True)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-batches", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--amp", action="store_true",
        help="Enable fp16 mixed precision (autocast + GradScaler). Ignored on CPU.",
    )
    return parser


if __name__ == "__main__":
    train(build_arg_parser().parse_args())
