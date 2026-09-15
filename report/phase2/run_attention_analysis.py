"""Phase 2 attention-analysis driver: loads each language's final pretrained
checkpoint, runs a handful of real held-out sentences through it, and
produces the assignment's required deliverables:

  - Attention heatmaps for at least one early and one late layer, multiple
    heads, with example sentences in the model's own language.
  - Attention entropy per head/layer.
  - Mean attention distance per head/layer.

Writes plots to report/phase2/plots/attention_<lang>_*.png and a JSON
summary (entropy/distance tables) to
report/phase2/attention_summary_<lang>.json for the report-writing step.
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

#: One real, natural sentence per language, used for every heatmap so the
#: two languages' plots are visually comparable. Not from the held-out set
#: specifically -- these are just well-formed sentences in each script,
#: since the point of a heatmap is to show attention on interpretable
#: text, not to double as a held-out-generalization check (that's what the
#: PPL/BPB and generation metrics in run_eval.py are for).
EXAMPLE_SENTENCES = {
    "hindi": "भारत एक विशाल देश है जहाँ अनेक भाषाएँ बोली जाती हैं",
    "nepali": "नेपाल एउटा सुन्दर देश हो जहाँ धेरै भाषाहरू बोलिन्छन्",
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


def analyze_language(lang: str, checkpoint_path: Path, out_dir: Path, n_heads_to_plot: int) -> dict:
    """Run the attention toolkit for one language and write its plots."""
    sys.path.insert(0, str(REPO_ROOT / lang / "eval"))
    from attention import (  # noqa: E402
        attention_entropy,
        mean_attention_distance,
        plot_attention_heatmap,
        plot_entropy_distance_summary,
    )

    print(f"\n=== {lang} ===", flush=True)
    model, cfg = load_model(lang, checkpoint_path)
    tokenizer = spm.SentencePieceProcessor(model_file=str(REPO_ROOT / cfg["tokenizer_path"]))

    sentence = EXAMPLE_SENTENCES[lang]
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
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    early_path = plots_dir / f"attention_{lang}_layer{early_layer}_early.png"
    plot_attention_heatmap(
        attn_weights[early_layer][0], early_layer, heads_to_plot, pieces, early_path, language_label
    )
    print(f"wrote {early_path}")

    late_path = plots_dir / f"attention_{lang}_layer{late_layer}_late.png"
    plot_attention_heatmap(
        attn_weights[late_layer][0], late_layer, heads_to_plot, pieces, late_path, language_label
    )
    print(f"wrote {late_path}")

    # Entropy / mean distance for every layer and head, not just the two
    # plotted layers -- the summary plot and table cover the whole model.
    entropy_by_layer = {}
    distance_by_layer = {}
    for layer_idx, weights in enumerate(attn_weights):
        entropy_by_layer[layer_idx] = attention_entropy(weights).numpy()
        distance_by_layer[layer_idx] = mean_attention_distance(weights).numpy()

    summary_path = plots_dir / f"attention_{lang}_entropy_distance_summary.png"
    plot_entropy_distance_summary(entropy_by_layer, distance_by_layer, summary_path, language_label)
    print(f"wrote {summary_path}")

    return {
        "language": lang,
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
    parser.add_argument("--checkpoint-root", type=Path, default=REPO_ROOT / "checkpoints")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "report" / "phase2")
    parser.add_argument("--n-heads-to-plot", type=int, default=4)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for lang in args.langs:
        checkpoint_path = args.checkpoint_root / lang / "step_7629.pt"
        summary = analyze_language(lang, checkpoint_path, args.out_dir, args.n_heads_to_plot)
        out_path = args.out_dir / f"attention_summary_{lang}.json"
        out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
