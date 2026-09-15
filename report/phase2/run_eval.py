"""Phase 2 evaluation driver: loads each language's final pretrained
checkpoint and produces every table/sample the assignment asks for --
PPL/BPB, generation quality (BLEU/chrF/ROUGE-L, diversity, repetition)
under greedy + temperature 0.5/1.0/1.5, and worked generated samples.

Writes one JSON per language to report/phase2/eval_results_<lang>.json so
the report-writing step (and the grader) can read numbers directly rather
than re-running inference. Also prints a human-readable summary to stdout.

This does not touch attention analysis (separate script/toolkit) or
training itself -- it only evaluates an already-finished checkpoint.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import sentencepiece as spm
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))


def load_model(lang: str, checkpoint_path: Path, device: torch.device):
    """Load a language's pretrained model from its final checkpoint."""
    sys.path.insert(0, str(REPO_ROOT / lang / "model"))
    from transformer import TransformerLM  # noqa: E402

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = checkpoint["config"]["model"]
    model = TransformerLM(
        vocab_size=cfg["vocab_size"],
        d_model=cfg["d_model"],
        n_layers=cfg["n_layers"],
        n_heads=cfg["n_heads"],
        d_ff=cfg["d_ff"],
        max_seq_len=cfg["max_seq_len"],
        dropout=cfg["dropout"],
        attn_dropout=cfg["attn_dropout"],
        # Rebuilds the ablated architecture when loading a
        # no-positional-embedding checkpoint; absent from standard
        # configs, so it defaults to True.
        use_pos_emb=cfg.get("use_pos_emb", True),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, cfg, checkpoint["step"]


def evaluate_language(
    lang: str,
    checkpoint_path: Path,
    splits_root: Path,
    device: torch.device,
    eval_max_batches: int,
    n_generation_samples: int,
) -> dict:
    """Run the full Phase 2 eval suite for one language's checkpoint."""
    sys.path.insert(0, str(REPO_ROOT / lang / "train"))
    sys.path.insert(0, str(REPO_ROOT / lang / "eval"))
    from data import build_dataloader  # noqa: E402
    from generate import DECODING_SETTINGS, build_prompt_pairs, generate_continuations  # noqa: E402
    from gen_metrics import compute_generation_metrics  # noqa: E402
    from lm_metrics import evaluate_lm  # noqa: E402

    print(f"\n=== {lang} ===", flush=True)
    model, cfg, step = load_model(lang, checkpoint_path, device)
    print(f"loaded checkpoint at step {step}, {model.num_parameters():,} params", flush=True)

    tokenizer_path = REPO_ROOT / cfg["tokenizer_path"]
    tokenizer = spm.SentencePieceProcessor(model_file=str(tokenizer_path))

    results: dict = {"language": lang, "step": step, "n_params": model.num_parameters()}

    # --- Intrinsic LM metrics on val and test ---
    results["lm_metrics"] = {}
    for split in ("val", "test"):
        shard_dir = splits_root / split
        loader = build_dataloader(shard_dir, tokenizer_path, cfg["max_seq_len"], batch_size=8)
        t0 = time.time()
        metrics = evaluate_lm(
            model, loader, device, tokenizer, split=split, max_batches=eval_max_batches
        )
        print(
            f"  [{split}] PPL={metrics.perplexity:.2f} BPB={metrics.bits_per_byte:.4f} "
            f"CE={metrics.cross_entropy_nats:.4f} tokens={metrics.n_tokens_scored:,} "
            f"({time.time() - t0:.1f}s)",
            flush=True,
        )
        results["lm_metrics"][split] = metrics.as_dict()

    # --- Generation quality under all four decoding settings, on test prefixes ---
    prompt_pairs = build_prompt_pairs(
        splits_root / "test", tokenizer, n_samples=n_generation_samples,
        prefix_tokens=48, continuation_tokens=48,
    )
    print(f"  built {len(prompt_pairs)} held-out prompt pairs from test split", flush=True)
    references = [p.reference_text for p in prompt_pairs]

    results["generation_metrics"] = {}
    results["samples"] = {}
    for label, kwargs in DECODING_SETTINGS:
        t0 = time.time()
        hypotheses = generate_continuations(
            model, prompt_pairs, tokenizer, device, max_new_tokens=48, batch_size=8, **kwargs
        )
        metrics = compute_generation_metrics(hypotheses, references, setting=label)
        print(
            f"  [{label:16s}] BLEU={metrics.bleu:6.2f} chrF={metrics.chrf:6.2f} "
            f"chrF++={metrics.chrf_pp:6.2f} ROUGE-L={metrics.rouge_l:6.2f} "
            f"d1={metrics.distinct_1:.3f} d2={metrics.distinct_2:.3f} "
            f"rep4={metrics.repetition_rate_4gram:.3f} ({time.time() - t0:.1f}s)",
            flush=True,
        )
        results["generation_metrics"][label] = metrics.as_dict()
        # Keep a handful of worked examples per setting for the report.
        results["samples"][label] = [
            {"prefix": p.prefix_text, "reference": p.reference_text, "generated": h}
            for p, h in list(zip(prompt_pairs, hypotheses))[:5]
        ]

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--langs", nargs="+", default=["hindi", "nepali"])
    parser.add_argument("--checkpoint-root", type=Path, default=REPO_ROOT / "checkpoints")
    parser.add_argument("--data-root", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "report" / "phase2")
    parser.add_argument(
        "--eval-max-batches", type=int, default=200,
        help="Cap on val/test batches scored per split, to bound CPU eval time.",
    )
    parser.add_argument("--n-generation-samples", type=int, default=100)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for lang in args.langs:
        checkpoint_path = args.checkpoint_root / lang / "step_7629.pt"
        splits_root = args.data_root / lang / "splits"
        results = evaluate_language(
            lang, checkpoint_path, splits_root, device,
            args.eval_max_batches, args.n_generation_samples,
        )
        out_path = args.out_dir / f"eval_results_{lang}.json"
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
