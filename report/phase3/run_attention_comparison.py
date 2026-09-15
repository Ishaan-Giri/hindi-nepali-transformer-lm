"""Phase 3 post-finetune attention analysis: reuses Phase 2's attention
toolkit (`hindi/eval/attention.py`, `nepali/eval/attention.py` -- completely
unchanged) on BOTH the pretrained and finetuned checkpoint for each
language, on a comparative-reasoning prompt, per spec section 3.2:

  "Reuse the Phase 2 attention toolkit on the finetuned checkpoints. Compare
  pretrained vs. finetuned heatmaps for at least one early and one late
  layer per model. Comment on whether finetuning changed local vs.
  long-range attention or head specialization, especially on
  comparative-reasoning prompts."

Writes plots to report/phase3/plots/attention_<lang>_<pretrained|finetuned>_
layer<N>_<early|late>.png and a JSON summary (entropy/distance for both
checkpoints, so the report can quote a before/after delta directly) to
report/phase3/attention_comparison_<lang>.json.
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

#: A genuine comparative-reasoning sentence per language (not the Phase 2
#: attention toolkit's plain descriptive sentence) -- per the spec's
#: explicit ask to look at attention "especially on comparative-reasoning
#: prompts" for this post-finetune comparison.
COMPARATIVE_PROMPTS = {
    "hindi": "राम श्याम से बड़ा है। श्याम हरि से बड़ा है। सबसे बड़ा कौन है?",
    "nepali": "राम श्याम भन्दा जेठो छ। श्याम हरि भन्दा जेठो छ। सबैभन्दा जेठो को हो?",
}


def load_model(lang: str, checkpoint_path: Path):
    sys.path.insert(0, str(REPO_ROOT / lang / "model"))
    from transformer import TransformerLM  # noqa: E402

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = checkpoint["config"]["model"]
    model = TransformerLM(
        vocab_size=cfg["vocab_size"], d_model=cfg["d_model"], n_layers=cfg["n_layers"],
        n_heads=cfg["n_heads"], d_ff=cfg["d_ff"], max_seq_len=cfg["max_seq_len"],
        dropout=cfg["dropout"], attn_dropout=cfg["attn_dropout"],
        # Rebuilds the ablated architecture when loading a
        # no-positional-embedding checkpoint; absent from standard
        # configs, so it defaults to True.
        use_pos_emb=cfg.get("use_pos_emb", True),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, cfg


def analyze_checkpoint(
    lang: str, checkpoint_path: Path, tag: str, sentence: str, out_dir: Path, n_heads_to_plot: int,
) -> dict:
    """Run the (unchanged) Phase 2 attention toolkit against one checkpoint.

    `tag` is "pretrained" or "finetuned", used only to namespace output
    filenames so both checkpoints' plots for the same language coexist.
    """
    sys.path.insert(0, str(REPO_ROOT / lang / "eval"))
    from attention import (  # noqa: E402
        attention_entropy,
        mean_attention_distance,
        plot_attention_heatmap,
        plot_entropy_distance_summary,
    )

    print(f"\n=== {lang} ({tag}) ===", flush=True)
    model, cfg = load_model(lang, checkpoint_path)
    tokenizer = spm.SentencePieceProcessor(model_file=str(REPO_ROOT / cfg["tokenizer_path"]))

    ids = tokenizer.encode(sentence)
    pieces = tokenizer.encode(sentence, out_type=str)
    print(f"sentence: {sentence}")
    print(f"tokens ({len(pieces)}): {pieces}")

    with torch.no_grad():
        _, attn_weights = model.forward_with_attention(torch.tensor([ids]))

    n_layers = len(attn_weights)
    early_layer, late_layer = 0, n_layers - 1
    heads_to_plot = list(range(min(n_heads_to_plot, cfg["n_heads"])))

    language_label = "Hindi (Model H)" if lang == "hindi" else "Nepali (Model L)"
    tag_label = "Pretrained" if tag == "pretrained" else "Finetuned"
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    early_path = plots_dir / f"attention_{lang}_{tag}_layer{early_layer}_early.png"
    plot_attention_heatmap(
        attn_weights[early_layer][0], early_layer, heads_to_plot, pieces, early_path,
        f"{language_label} ({tag_label})",
    )
    print(f"wrote {early_path}")

    late_path = plots_dir / f"attention_{lang}_{tag}_layer{late_layer}_late.png"
    plot_attention_heatmap(
        attn_weights[late_layer][0], late_layer, heads_to_plot, pieces, late_path,
        f"{language_label} ({tag_label})",
    )
    print(f"wrote {late_path}")

    entropy_by_layer = {}
    distance_by_layer = {}
    for layer_idx, weights in enumerate(attn_weights):
        entropy_by_layer[layer_idx] = attention_entropy(weights).numpy()
        distance_by_layer[layer_idx] = mean_attention_distance(weights).numpy()

    summary_path = plots_dir / f"attention_{lang}_{tag}_entropy_distance_summary.png"
    plot_entropy_distance_summary(
        entropy_by_layer, distance_by_layer, summary_path, f"{language_label} ({tag_label})"
    )
    print(f"wrote {summary_path}")

    return {
        "tag": tag,
        "sentence": sentence,
        "tokens": pieces,
        "n_layers": n_layers,
        "n_heads": cfg["n_heads"],
        "early_layer_plotted": early_layer,
        "late_layer_plotted": late_layer,
        "entropy_by_layer": {str(l): v.tolist() for l, v in entropy_by_layer.items()},
        "distance_by_layer": {str(l): v.tolist() for l, v in distance_by_layer.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--langs", nargs="+", default=["hindi", "nepali"])
    parser.add_argument("--pretrained-checkpoint-root", type=Path, default=REPO_ROOT / "checkpoints")
    parser.add_argument("--finetuned-checkpoint-root", type=Path, default=REPO_ROOT / "checkpoints_finetuned")
    parser.add_argument("--pretrained-step", type=int, default=7629)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "report" / "phase3")
    parser.add_argument("--n-heads-to-plot", type=int, default=4)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for lang in args.langs:
        pretrained_path = args.pretrained_checkpoint_root / lang / f"step_{args.pretrained_step}.pt"
        finetuned_dir = args.finetuned_checkpoint_root / lang
        finetuned_checkpoints = sorted(
            finetuned_dir.glob("step_*.pt"), key=lambda p: int(p.stem.split("_")[1])
        )
        if not finetuned_checkpoints:
            raise FileNotFoundError(f"no finetuned checkpoints found in {finetuned_dir}")
        finetuned_path = finetuned_checkpoints[-1]

        sentence = COMPARATIVE_PROMPTS[lang]
        pretrained_summary = analyze_checkpoint(
            lang, pretrained_path, "pretrained", sentence, args.out_dir, args.n_heads_to_plot
        )
        finetuned_summary = analyze_checkpoint(
            lang, finetuned_path, "finetuned", sentence, args.out_dir, args.n_heads_to_plot
        )

        out_path = args.out_dir / f"attention_comparison_{lang}.json"
        out_path.write_text(
            json.dumps(
                {"language": lang, "pretrained": pretrained_summary, "finetuned": finetuned_summary},
                indent=2, ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
