"""Post-finetune language-modelling metrics: does reasoning finetuning
degrade general LM ability?

Phase 3's own eval (`run_reasoning_eval.py`) only measures exact-match on the
synthetic reasoning test set. It never checks whether finetuning on 6,000
narrow templated examples costs the model anything on ordinary held-out text
-- a real risk (catastrophic forgetting) that the reasoning numbers alone
cannot reveal. This driver closes that gap by reusing Phase 2's own
`lm_metrics.evaluate_lm` (unchanged) against the finetuned checkpoint, on the
same Phase 1 held-out val/test splits the pretrained model was scored on, so
the two numbers are directly comparable.

Deliberately narrower than report/phase2/run_eval.py: only intrinsic LM
metrics (perplexity, BPB, cross-entropy), not the generation-quality suite
(BLEU/chrF/ROUGE-L under 4 decoding settings). That comparison answers a
different question (does finetuning change generation style), was not asked
for, and would cost real GPU time for no payoff here.

    python report/phase3/run_finetuned_lm_metrics.py --langs hindi nepali \
        --pretrained-checkpoint-root checkpoints \
        --finetuned-checkpoint-root checkpoints_finetuned \
        --data-root data \
        --out-dir report/phase3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import sentencepiece as spm
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))


def load_model(lang: str, checkpoint_path: Path, device: torch.device):
    sys.path.insert(0, str(REPO_ROOT / lang / "model"))
    from transformer import TransformerLM  # noqa: E402

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = checkpoint["config"]["model"]
    model = TransformerLM(
        vocab_size=cfg["vocab_size"], d_model=cfg["d_model"], n_layers=cfg["n_layers"],
        n_heads=cfg["n_heads"], d_ff=cfg["d_ff"], max_seq_len=cfg["max_seq_len"],
        dropout=cfg["dropout"], attn_dropout=cfg["attn_dropout"],
        use_pos_emb=cfg.get("use_pos_emb", True),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval().to(device)
    return model, cfg, checkpoint["step"]


def evaluate_checkpoint(
    lang: str, checkpoint_path: Path, splits_root: Path, tokenizer_path: Path,
    device: torch.device, max_batches: int,
) -> dict:
    sys.path.insert(0, str(REPO_ROOT / lang / "train"))
    sys.path.insert(0, str(REPO_ROOT / lang / "eval"))
    from data import build_dataloader  # noqa: E402
    from lm_metrics import evaluate_lm  # noqa: E402

    model, cfg, step = load_model(lang, checkpoint_path, device)
    tokenizer = spm.SentencePieceProcessor(model_file=str(tokenizer_path))

    metrics_by_split = {}
    for split in ("val", "test"):
        loader = build_dataloader(splits_root / split, tokenizer_path, cfg["max_seq_len"], batch_size=8)
        metrics = evaluate_lm(model, loader, device, tokenizer, split=split, max_batches=max_batches)
        metrics_by_split[split] = metrics.as_dict()
        print(
            f"  [{split}] PPL={metrics.perplexity:.2f} BPB={metrics.bits_per_byte:.4f} "
            f"CE={metrics.cross_entropy_nats:.4f}",
            flush=True,
        )
    return {"step": step, "n_params": model.num_parameters(), "lm_metrics": metrics_by_split}


def run_language(
    lang: str, pretrained_checkpoint: Path, finetuned_checkpoint: Path,
    splits_root: Path, tokenizer_path: Path, out_dir: Path, max_batches: int,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=== {lang} === device={device}", flush=True)

    print(f"[{lang}] pretrained checkpoint: {pretrained_checkpoint}", flush=True)
    pretrained = evaluate_checkpoint(lang, pretrained_checkpoint, splits_root, tokenizer_path, device, max_batches)

    print(f"[{lang}] finetuned checkpoint: {finetuned_checkpoint}", flush=True)
    finetuned = evaluate_checkpoint(lang, finetuned_checkpoint, splits_root, tokenizer_path, device, max_batches)

    result = {"language": lang, "pretrained": pretrained, "finetuned": finetuned}
    out_path = out_dir / f"finetuned_lm_metrics_{lang}.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{lang}] wrote {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--langs", nargs="+", default=["hindi", "nepali"])
    parser.add_argument("--pretrained-checkpoint-root", type=Path, default=REPO_ROOT / "checkpoints")
    parser.add_argument("--finetuned-checkpoint-root", type=Path, default=REPO_ROOT / "checkpoints_finetuned")
    parser.add_argument("--pretrained-step", type=int, default=7629)
    parser.add_argument("--finetuned-step", type=int, default=940)
    parser.add_argument("--data-root", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "report" / "phase3")
    parser.add_argument(
        "--eval-max-batches", type=int, default=200,
        help="Cap batches per split, matching report/phase2/run_eval.py's default so "
        "the pretrained-checkpoint number reproduced here matches the Phase 2 report.",
    )
    args = parser.parse_args()

    for lang in args.langs:
        pretrained_checkpoint = args.pretrained_checkpoint_root / lang / f"step_{args.pretrained_step}.pt"
        finetuned_dir = args.finetuned_checkpoint_root / lang
        finetuned_checkpoint = finetuned_dir / f"step_{args.finetuned_step}.pt"
        if not finetuned_checkpoint.exists():
            candidates = sorted(finetuned_dir.glob("step_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
            if not candidates:
                raise FileNotFoundError(f"no finetuned checkpoints found in {finetuned_dir}")
            finetuned_checkpoint = candidates[-1]
            print(f"[{lang}] step_{args.finetuned_step}.pt not found, using {finetuned_checkpoint}", flush=True)

        splits_root = args.data_root / lang / "splits"
        tokenizer_path = REPO_ROOT / lang / "tokenizer" / f"{lang}_tokenizer.model"

        run_language(
            lang, pretrained_checkpoint, finetuned_checkpoint, splits_root, tokenizer_path,
            args.out_dir, args.eval_max_batches,
        )


if __name__ == "__main__":
    main()
