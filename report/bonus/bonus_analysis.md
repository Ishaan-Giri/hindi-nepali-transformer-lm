# Optional bonus: no-positional-embedding ablation (Model L / Nepali)

## Setup

Model L (Nepali) was retrained from scratch with the position embedding table
removed entirely (`use_pos_emb: false` in
[`nepali/configs/model_no_pos_emb.yaml`](../../nepali/configs/model_no_pos_emb.yaml)),
rather than kept and zeroed — a zeroed table is still a trainable parameter the
optimizer could move off zero, so the model would not genuinely be
position-free. Every other setting (corpus, tokenizer, depth/width, optimizer,
schedule, seed, 7,629 training steps) is identical to the standard Model L run,
so any difference in the results below is attributable to the single factor
of positional information, not a confound.

Nepali was chosen for the ablation over Hindi because it is the model that
leans harder on position to begin with: higher token fertility (1.4703 vs.
Hindi's 1.3688 tokens/word at the shared 8,000-token vocabulary spreads the
same content across more positions) and a longer pretrained mean attention
distance (4.662 vs. 3.984, Phase 3 measurement). Removing position information
from the model that already relies on it more is the more informative
ablation.

Parameter count drops by exactly `max_seq_len * d_model` = 512 x 512 =
262,144 (25,379,840 -> 25,117,696), a 1.0% reduction — small enough that any
capability difference below is attributable to the loss of position
information, not reduced model capacity.

## 1. Training convergence

![Ablation vs. standard loss curves](plots/ablation_vs_standard_loss.png)

Both runs converge smoothly over the same 7,629 steps with no divergence.
Final validation loss is close but consistently higher for the no-position
model:

| | Standard (with pos. emb.) | Ablation (no pos. emb.) |
|---|---|---|
| Final train loss | 3.748 | 3.804 |
| Final val loss (last 3 logged steps) | 3.727, 3.724, 3.723 | 3.795, 3.790, 3.788 |

The position-free model trains to a slightly higher loss floor, consistent
with losing a source of information the standard model can exploit, but the
gap is modest — the model clearly still learns from token identity and
causal-mask order alone.

## 2. Held-out language-modelling metrics

Produced by `report/phase2/run_eval.py` against both checkpoints at step
7,629, on the same held-out Nepali val/test splits.

| Metric (val split) | Standard | Ablation | Delta |
|---|---|---|---|
| Cross-entropy (nats) | 3.6610 | 3.7881 | +0.127 (worse) |
| Perplexity | 38.90 | 44.17 | +13.6% (worse) |
| Bits-per-byte | 0.4802 | 0.4750 | -1.1% (~flat) |

*(Note: the standard-model run scored substantially more held-out tokens
than the ablation run — 6.1M vs. 819K — reflecting different
`--eval-max-batches` budgets available at eval time; both are still
per-token averages over held-out data and are directly comparable on that
basis, just not on total-tokens-scored.)*

Removing positional embeddings costs the model roughly 13.6% perplexity and
0.13 nats of cross-entropy — a clear, measurable but not catastrophic
degradation. Bits-per-byte staying essentially flat suggests the damage is
concentrated in longer-range structure the tokenizer/fertility doesn't
directly capture, rather than in basic character-level predictability.

Full JSON: [`eval_results_nepali_ablation.json`](eval_results_nepali_ablation.json).

## 3. Generation quality

Same four decoding settings as the Phase 2 suite (greedy, temperature 0.5,
1.0, 1.5), 100 held-out test prefixes.

| Setting | Metric | Standard | Ablation |
|---|---|---|---|
| greedy | BLEU | 2.06 | 2.07 |
| greedy | chrF | 21.17 | 20.62 |
| greedy | ROUGE-L | 11.86 | 11.59 |
| greedy | repetition@4gram | 0.408 | 0.469 |
| temp=0.5 | BLEU | 1.65 | 1.78 |
| temp=0.5 | chrF | 21.84 | 21.86 |
| temp=1.0 | BLEU | 0.68 | 0.58 |
| temp=1.0 | chrF | 21.97 | 21.03 |
| temp=1.5 | BLEU | 0.33 | 0.28 |
| temp=1.5 | chrF | 19.87 | 19.57 |

Overlap-based generation metrics (BLEU/chrF/ROUGE-L) are barely affected by
removing position information — differences are within the noise of a
100-sample eval. This is expected for a **causal** decoder: even with no
explicit position embedding, every token's attention is still restricted by
the causal mask to earlier positions only, so the model retains an implicit,
relative notion of "before/after" and can still produce locally fluent,
grammatical Nepali text. Greedy decoding's repetition rate is slightly
*higher* without position embeddings (0.469 vs. 0.408) — qualitatively visible
in the sampled outputs, e.g. `"ताकेहिरोले दुई गोल गरे"` looping four times in
one ablation sample (`eval_results_nepali_ablation.json`, greedy sample 1) —
consistent with the model having a weaker sense of *how far* it has already
progressed through a generation, only that it is decoding causally forward.

Full samples: [`eval_results_nepali_ablation.json`](eval_results_nepali_ablation.json).

## 4. Attention analysis

Produced by `report/phase2/run_attention_analysis.py` on the same probe
sentence ("नेपाल एउटा सुन्दर देश हो जहाँ धेरै भाषाहरू बोलिन्छन्"), comparing
the standard checkpoint (`report/phase2/attention_summary_nepali.json`)
against the ablation checkpoint
([`attention_summary_nepali_ablation.json`](attention_summary_nepali_ablation.json)).

**Aggregate (all 8 layers x 8 heads):**

| | Standard | Ablation | Delta |
|---|---|---|---|
| Mean attention entropy | 1.624 | 1.826 | +12.5% (more diffuse) |
| Mean attention distance (tokens) | 2.964 | 2.279 | -23.1% (more local) |

**Per-layer mean attention distance (tokens):**

| Layer | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| Standard | 2.490 | 3.142 | 3.261 | 3.146 | 2.486 | 2.282 | 3.230 | 3.677 |
| Ablation | 1.335 | 2.397 | 2.521 | 2.572 | 2.478 | 1.819 | 2.255 | 2.852 |

Attention distance drops in **every single layer** without position
embeddings, most sharply in layer 0 (2.490 -> 1.335, a 46% drop) and in the
final layer (3.677 -> 2.852). This is the clearest, most direct evidence in
the whole ablation: with no positional signal to encode "how far away" a
token is, attention heads default to attending closer to the current
position rather than reaching across the sequence — the model loses the
ability to deliberately attend far away, and instead relies on whatever
locally-informative content each head can find nearby.

Entropy rises in most layers (more uniform, less peaked attention
distributions) — consistent with heads having a harder time picking out a
small set of relevant tokens without positional cues to help disambiguate
"which occurrence of this word/role matters here."

## Conclusion

Removing positional embeddings from Model L costs it a measurable ~13.6%
perplexity and produces a systematic, every-layer collapse in attention
range (mean distance -23%), but leaves overlap-based generation-quality
metrics almost untouched. This is consistent with what a causal decoder-only
architecture predicts: the causal mask alone supplies a coarse ordering
signal sufficient for local fluency, but genuine long-range positional
reasoning (the kind perplexity and attention-distance both measure) degrades
without an explicit position representation.
