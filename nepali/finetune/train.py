"""Reasoning finetuning loop for Model L (Nepali).

Starts from the Phase 2 pretrained checkpoint, keeps the tokenizer/vocab and
architecture completely fixed (same `TransformerLM`, same config), and
trains on the Phase 3 synthetic comparative-reasoning dataset with the loss
masked to the answer tokens only (see `nepali/finetune/data.py`). Uses the
same AdamW + warmup/cosine schedule and the same single-file
weights+optimizer+scheduler+step+config checkpoint format as pretraining
(`nepali/train/checkpoint.py`, reused unchanged) -- finetuning resumability
is not a separate mechanism, it is the same one.

Deliberately NOT reusing nepali/train/train.py's `train()` directly: that
function is wired to `PackedTokenDataset` (streamed, packed, no loss
masking) and pretraining-scale defaults (large `--total-steps`, no concept
of "epoch" since the corpus is a continuous stream). Finetuning's dataset is
small enough (~6000 examples) to iterate by epoch, and needs per-example
loss masking pretraining never does -- different enough to warrant its own
loop rather than bolting exceptions onto the pretraining one.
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

from nepali.finetune.data import (  # noqa: E402
    build_finetune_dataloader,
    build_staged_finetune_dataloader,
)
from nepali.model.transformer import TransformerLM  # noqa: E402
from nepali.train.checkpoint import (  # noqa: E402
    find_latest_checkpoint,
    load_checkpoint,
    save_checkpoint,
)
from nepali.train.train import build_lr_scheduler, build_param_groups  # noqa: E402


@torch.no_grad()
def evaluate(model: TransformerLM, loader, device: torch.device) -> float:
    """Mean answer-token cross-entropy loss over an entire split."""
    model.eval()
    total_loss = 0.0
    n_batches = 0
    for input_ids, targets in loader:
        input_ids, targets = input_ids.to(device), targets.to(device)
        _, loss = model(input_ids, targets)
        total_loss += loss.item()
        n_batches += 1
    model.train()
    return total_loss / max(1, n_batches)


def load_pretrained_model(checkpoint_path: Path, device: torch.device) -> tuple[TransformerLM, dict]:
    """Load Phase 2's pretrained weights into a freshly constructed model.

    Returns the model plus the pretraining config dict it was built from
    (`model` sub-dict of the checkpoint's `config`), so the caller can
    verify the finetuning run's own `--config` matches it exactly -- passing
    a different architecture config than the checkpoint was trained with
    would silently corrupt every weight tensor's shape mapping.
    """
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    pretrain_model_cfg = payload["config"]["model"]
    model = TransformerLM(
        vocab_size=pretrain_model_cfg["vocab_size"],
        d_model=pretrain_model_cfg["d_model"],
        n_layers=pretrain_model_cfg["n_layers"],
        n_heads=pretrain_model_cfg["n_heads"],
        d_ff=pretrain_model_cfg["d_ff"],
        max_seq_len=pretrain_model_cfg["max_seq_len"],
        dropout=pretrain_model_cfg["dropout"],
        attn_dropout=pretrain_model_cfg["attn_dropout"],
    )
    model.load_state_dict(payload["model_state_dict"])
    return model.to(device), pretrain_model_cfg


def finetune(args: argparse.Namespace) -> None:
    """Run (or resume) a full reasoning-finetuning loop from a parsed CLI namespace."""
    torch.manual_seed(args.seed)

    with open(args.config) as f:
        model_cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_dir = Path(args.checkpoint_dir)
    log_path = checkpoint_dir / "finetune_log.jsonl"

    model, pretrain_model_cfg = load_pretrained_model(args.pretrained_checkpoint, device)
    # The finetuning config file must describe the exact same architecture
    # the pretrained checkpoint was built with -- tokenizer/vocab are meant
    # to stay frozen (spec protocol requirement), and every other dimension
    # must match for the loaded state_dict to even apply.
    mismatches = [
        f"  {k}: pretrained checkpoint has {pretrain_model_cfg.get(k)!r}, "
        f"--config has {model_cfg.get(k)!r}"
        for k in ("vocab_size", "d_model", "n_layers", "n_heads", "d_ff", "max_seq_len")
        if pretrain_model_cfg.get(k) != model_cfg.get(k)
    ]
    if mismatches:
        raise ValueError(
            "finetuning --config does not match the pretrained checkpoint's "
            "architecture:\n" + "\n".join(mismatches)
        )

    optimizer = torch.optim.AdamW(
        build_param_groups(model, args.weight_decay), lr=args.peak_lr, betas=(0.9, 0.95)
    )
    total_steps = args.epochs * ((args.train_size + args.batch_size - 1) // args.batch_size)
    scheduler = build_lr_scheduler(optimizer, args.warmup_steps, total_steps)

    run_config = {
        "model": model_cfg,
        "pretrained_checkpoint": str(args.pretrained_checkpoint),
        "peak_lr": args.peak_lr,
        "weight_decay": args.weight_decay,
        "warmup_steps": args.warmup_steps,
        "total_steps": total_steps,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "max_len": args.max_len,
        "seed": args.seed,
    }

    start_step = 0
    latest = find_latest_checkpoint(checkpoint_dir)
    if latest is not None:
        state = load_checkpoint(latest, model, optimizer, scheduler, map_location=device)
        start_step = state["step"]
        print(f"resumed finetuning from {latest} at step {start_step}", flush=True)
    else:
        print("no finetune checkpoint found, starting from the pretrained checkpoint", flush=True)

    if args.curriculum:
        # Two-phase curriculum + replay: three_way_attr is withheld until
        # `introduce_at_step`, then mixed in alongside continued replay of
        # the two task types that already finetune well -- see
        # nepali/finetune/data.py::StagedBatchSampler for the full rationale
        # (a real 0% exact-match result on three_way_attr under flat random
        # shuffling, not reproduced by more data of the same shape alone).
        introduce_at_step = round(total_steps * args.curriculum_easy_fraction)
        train_loader = build_staged_finetune_dataloader(
            args.train_data, args.tokenizer, args.max_len, args.batch_size,
            easy_types=("pairwise_attr", "transitive_order"),
            hard_types=("three_way_attr",),
            total_steps=total_steps - start_step,
            introduce_at_step=max(0, introduce_at_step - start_step),
            seed=args.seed,
        )
        run_config["curriculum"] = {
            "easy_fraction": args.curriculum_easy_fraction,
            "introduce_at_step": introduce_at_step,
        }
    else:
        train_loader = build_finetune_dataloader(
            args.train_data, args.tokenizer, args.max_len, args.batch_size, shuffle=True
        )
    val_loader = build_finetune_dataloader(
        args.val_data, args.tokenizer, args.max_len, args.batch_size, shuffle=False
    )

    model.train()
    step = start_step
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    with open(log_path, "a") as log_file:

        def log_record(record: dict) -> None:
            line = json.dumps(record)
            print(line, flush=True)
            log_file.write(line + "\n")
            log_file.flush()

        steps_per_epoch = (args.train_size + args.batch_size - 1) // args.batch_size

        def epoch_of(current_step: int) -> int:
            # Derived from the true step count (not a resume-local loop
            # counter), so the logged epoch number is correct across a
            # resume too -- a loop-local `for epoch in range(args.epochs)`
            # would restart at 0 every time training resumes partway
            # through, misreporting how much training the model has
            # actually seen.
            return min(args.epochs - 1, current_step // max(1, steps_per_epoch))

        last_log_time = time.time()
        while step < total_steps:
            made_progress = False
            for input_ids, targets in train_loader:
                if step >= total_steps:
                    break
                made_progress = True
                input_ids, targets = input_ids.to(device), targets.to(device)
                _, loss = model(input_ids, targets)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                step += 1

                if step % args.log_every == 0:
                    now = time.time()
                    log_record(
                        {
                            "step": step,
                            "epoch": epoch_of(step),
                            "train_loss": loss.item(),
                            "lr": scheduler.get_last_lr()[0],
                            "seconds_per_log_interval": now - last_log_time,
                        }
                    )
                    last_log_time = now

                if step % steps_per_epoch == 0 or step == total_steps:
                    val_loss = evaluate(model, val_loader, device)
                    log_record({"step": step, "epoch": epoch_of(step), "val_loss": val_loss})

                    # Validation runs every epoch (it is cheap), but a
                    # checkpoint is ~278MB of weights + optimizer state, so
                    # saving every epoch costs 5.3GB per language at 20
                    # epochs -- more than 10GB across both, which a single
                    # Kaggle session's working directory cannot comfortably
                    # hold, let alone download. Decoupled so the run can
                    # train long without the disk becoming the limit. The
                    # final step always saves, so the finished weights exist
                    # regardless of the interval.
                    completed_epochs = step // steps_per_epoch
                    if step >= total_steps or completed_epochs % args.save_every_epochs == 0:
                        ckpt_path = checkpoint_dir / f"step_{step}.pt"
                        save_checkpoint(ckpt_path, model, optimizer, scheduler, step, run_config)
                        print(f"saved finetune checkpoint: {ckpt_path}", flush=True)

            if not made_progress:
                # train_loader is exhausted and step never advanced this
                # pass (can only happen if total_steps > epochs *
                # steps_per_epoch due to a mismatched --train-size) --
                # break rather than loop forever.
                break


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Model architecture YAML config (must match the pretrained checkpoint)")
    parser.add_argument("--tokenizer", type=Path, required=True, help="Same frozen SentencePiece .model used in pretraining")
    parser.add_argument("--pretrained-checkpoint", type=Path, required=True)
    parser.add_argument("--train-data", type=Path, required=True, help="reasoning train.jsonl")
    parser.add_argument("--val-data", type=Path, required=True, help="reasoning val.jsonl")
    parser.add_argument("--train-size", type=int, required=True, help="Number of examples in --train-data (used to size the LR schedule)")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--peak-lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument(
        "--save-every-epochs", type=int, default=1,
        help="Write a checkpoint every N epochs (the final step always writes one). "
        "Each checkpoint is ~278MB, so raise this for long runs to keep the "
        "checkpoint directory small enough to fit and download.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--curriculum", action="store_true",
        help="Two-phase curriculum + replay: train on pairwise_attr/transitive_order "
        "only for the first --curriculum-easy-fraction of steps, then introduce "
        "three_way_attr while continuing to replay the two easy task types. "
        "See nepali/finetune/data.py::StagedBatchSampler.",
    )
    parser.add_argument(
        "--curriculum-easy-fraction", type=float, default=0.4,
        help="Fraction of total_steps spent on easy task types only before "
        "three_way_attr is introduced. Ignored unless --curriculum is set.",
    )
    return parser


if __name__ == "__main__":
    finetune(build_arg_parser().parse_args())
