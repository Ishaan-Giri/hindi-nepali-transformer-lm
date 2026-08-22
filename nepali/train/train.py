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
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(1.0, progress)
        cosine = 0.5 * (1 + torch.cos(torch.tensor(progress * 3.141592653589793)).item())
        return min_lr_ratio + (1 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def evaluate(model: TransformerLM, val_loader, device: torch.device, max_batches: int) -> float:
    """Mean cross-entropy loss over up to `max_batches` validation batches."""
    model.eval()
    total_loss = 0.0
    n_batches = 0
    for input_ids, targets in val_loader:
        input_ids, targets = input_ids.to(device), targets.to(device)
        _, loss = model(input_ids, targets)
        total_loss += loss.item()
        n_batches += 1
        if n_batches >= max_batches:
            break
    model.train()
    return total_loss / max(1, n_batches)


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
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.peak_lr, betas=(0.9, 0.95), weight_decay=args.weight_decay
    )
    scheduler = build_lr_scheduler(optimizer, args.warmup_steps, args.total_steps)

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
        start_step = state["step"]
        rng_state = state["extra"].get("rng_state")
        if rng_state is not None:
            # Restore the RNG's own state (not re-seed) so dropout draws
            # continue from where the interrupted run left off, instead of
            # replaying the same sequence of draws already consumed before
            # the checkpoint was written.
            torch.set_rng_state(rng_state.cpu())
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
    log_file = open(log_path, "a")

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
            _, loss = model(input_ids, targets)
            (loss / args.grad_accum_steps).backward()
            accum_loss += loss.item()
            accum_count += 1

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        step += 1

        if step % args.log_every == 0:
            mean_loss = accum_loss / max(1, accum_count)
            accum_loss, accum_count = 0.0, 0
            now = time.time()
            record = {
                "step": step,
                "train_loss": mean_loss,
                "lr": scheduler.get_last_lr()[0],
                "seconds_per_log_interval": now - last_log_time,
            }
            last_log_time = now
            print(json.dumps(record), flush=True)
            log_file.write(json.dumps(record) + "\n")
            log_file.flush()

        if step % args.eval_every == 0 or step == args.total_steps:
            val_loss = evaluate(model, val_loader, device, args.eval_batches)
            record = {"step": step, "val_loss": val_loss}
            print(json.dumps(record), flush=True)
            log_file.write(json.dumps(record) + "\n")
            log_file.flush()

        if step % args.save_every == 0 or step == args.total_steps:
            ckpt_path = checkpoint_dir / f"step_{step}.pt"
            save_checkpoint(
                ckpt_path, model, optimizer, scheduler, step, run_config,
                extra={"rng_state": torch.get_rng_state()},
            )
            print(f"saved checkpoint: {ckpt_path}", flush=True)

        if step >= args.total_steps:
            break

    log_file.close()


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
    return parser


if __name__ == "__main__":
    train(build_arg_parser().parse_args())
