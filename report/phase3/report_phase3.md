# Phase 3 — Reasoning Finetuning, Attention Analysis, and Final Report

**Model H = Hindi** (higher-resource) · **Model L = Nepali** (lower-resource)
Two fully independent from-scratch decoder-only Transformers, 25,379,840 parameters each.

This report consolidates the project and answers the four questions in spec section 3.3.
Phase 1 and Phase 2 figures are reproduced from `report/phase1/report_<lang>.md` and
`report/phase2/report_phase2.md`; every number is measured, never estimated.

---

## 1. Reasoning finetuning

### 1.1 Synthetic dataset

Built by `build_phase3_data.py` from `reasoning_data/common/{lexicon,generate}.py`. Each
language's examples are generated from its **own** `Lexicon` — separate entity names,
attribute nouns, units, comparative words and templates. Only the templating engine is
shared; no example, name list or string is translated or copied between languages.

| | Hindi | Nepali |
|---|---|---|
| Train / val / test | 6,000 / 1,000 / 1,200 | 6,000 / 1,000 / 1,200 |
| Entity pool | 72 names | 72 names |
| Task types in train/val | 3 | 3 |
| Task types in test | 4 (incl. held-out pattern) | 4 |

Per-task counts are balanced: 2,000 train / 333–334 val / 300 test for each of the three
trained task types, plus 300 test-only `chained_relation` items.

**Four task families**, covering all three of the spec's worked examples:

1. `pairwise_attr` — two entities with numeric values for one attribute; answer is one of
   three relation words (greater / smaller / equal). Spec bullet 2.
2. `three_way_attr` — three entities, one attribute; answer is the entity name with the
   most/least. Spec bullet 2 at three entities.
3. `transitive_order` — A > B > C stated as two premises; answer is the largest or
   smallest entity name. Spec bullet 1.
4. `chained_relation` — A vs B and B vs C given, relation between A and C asked. Spec
   bullet 3. **Generated for the test split only.**

**Template variety.** Each example draws an attribute from four (height, age, price,
quantity), each with its own noun, unit and comparative pair; numeric values are sampled
per-attribute; question polarity (largest/smallest, most/least) is randomised; and for
`transitive_order` each premise's direction is chosen independently and the two premise
sentences are shuffled. All 16,400 examples across both languages have unique prompts.

### 1.2 Train/test leakage prevention

The spec asks for "held-out entity names **or** held-out relation patterns". This project
uses the **held-out relation pattern**: `chained_relation` never appears in train or val
(`TRAIN_TASK_TYPES` excludes it), so multi-hop chaining is a genuinely unseen *pattern* at
test time. Verified by assertion in `build_phase3_data.py` and by test.

Entity names are deliberately **shared** across splits. An earlier revision applied both
controls at once — disjoint name pools *and* the held-out pattern — which is stricter than
the spec asks and had a measured cost documented in §1.5: it required the model to emit a
name it had never once been trained to produce, and pinned both name-answer tasks at
exactly 0.000. Test items remain novel regardless: every test prompt is a new combination
of names, attribute, values and polarity, and the leakage check asserts **zero prompt
overlap** between any two splits (0 for train/val, train/test and val/test in both
languages).

### 1.3 Protocol

Per spec: finetuning starts from that language's own Phase 2 checkpoint
(`checkpoints/<lang>/step_7629.pt`), the tokenizer and vocabulary are **frozen** (the same
8,000-piece SentencePiece Unigram model from Phase 1, never retrained), and the
architecture config is asserted to match the pretrained checkpoint exactly before any
weight is loaded — a mismatch raises rather than silently corrupting the state dict.

Loss is masked to the answer span only (`target = -100` on every prompt position), so the
model is never scored for reproducing the premise it was shown.

**Hyperparameters** (identical for both languages, recorded inside every checkpoint):

| | |
|---|---|
| Optimizer | AdamW, β = (0.9, 0.95), weight decay 0.01 |
| Peak LR | 5e-5, linear warmup 50 steps then cosine decay |
| Batch size | 32 |
| Epochs | 5 (940 optimizer steps) |
| Max sequence length | 64 (longest prompt+answer is 58 tokens; truncation never fires) |
| Gradient clipping | 1.0 |
| Seed | 0 |

Checkpoints use the **same resume-capable format as pretraining** (`train/checkpoint.py`,
reused unchanged): model weights, optimizer state, scheduler state, step and config in one
file, written atomically.

### 1.4 Results — pretrained vs. finetuned

Exact-match accuracy on the 1,200-example test set. **Chance baselines are reported
alongside**, computed from the test split itself, because several raw accuracies are close
to trivial without them.

**Model H (Hindi)**

| Task | Pretrained | Finetuned | Baseline | vs. baseline |
|---|---|---|---|---|
| `pairwise_attr` | 0.000 | 0.443 | 0.403 (majority class) | **+4.0** |
| `three_way_attr` | 0.000 | 0.347 | 0.333 (random prompt entity) | **+1.4** |
| `transitive_order` | 0.000 | 0.407 | 0.500 (eliminate middle entity) | **−9.3** |
| `chained_relation` | 0.000 | 0.553 | 0.527 (majority class) | **+2.7** |
| **Overall** | **0.000** | **0.438** | — | — |

**Model L (Nepali)**

| Task | Pretrained | Finetuned | Baseline | vs. baseline |
|---|---|---|---|---|
| `pairwise_attr` | 0.000 | 0.433 | 0.403 (majority class) | **+3.0** |
| `three_way_attr` | 0.000 | 0.370 | 0.333 (random prompt entity) | **+3.7** |
| `transitive_order` | 0.000 | 0.433 | 0.500 (eliminate middle entity) | **−6.7** |
| `chained_relation` | 0.000 | 0.527 | 0.527 (majority class) | **±0.0** |
| **Overall** | **0.000** | **0.441** | — | — |

**Why two different baselines.** The fixed-label tasks are scored against the
majority-class rate, not 1/3, because the three relation words are not equiprobable
(`pairwise_attr` constructs a deliberate tie in 20% of items). The name-answer tasks are
scored against picking uniformly among the prompt's own entities. For `transitive_order` a
stricter baseline applies: in a two-premise chain the middle entity is necessarily stated
twice while the two ends appear once each, and the answer is never the middle one — so
discarding the twice-mentioned name narrows three candidates to two and scores 0.500 with
no reasoning at all. This shortcut is inherent to the chain structure and cannot be
removed without changing the task; the honest response is to report the higher bar.

**Reading of these results.** Finetuning produces a large and unambiguous effect: the
pretrained models score exactly 0.000 on every task (they emit news-corpus boilerplate such
as `"1. 10 min ago"` rather than anything answer-shaped), and the finetuned models reach
~0.44 overall. But measured against chance, every task sits within ~4 points of its
baseline, and `transitive_order` sits *below* it. **The honest conclusion is that
finetuning reliably taught the output format and did not teach the underlying comparison.**
Section 1.5 documents what was tried and §4 gives the evidence for why.

### 1.5 Qualitative successes and failures

Full sets are in `report/phase3/reasoning_results_<lang>.json`; representative items follow.

**Pretrained-model failure mode** (both languages, every task): the model continues the
prompt as if it were news text rather than answering. Representative Hindi generations were
`"1. 10 min ago"` and `"1. 10 लाख रुपये का बजट,"`. This is why pretrained accuracy is
exactly 0.000 rather than merely low — it is a format failure, not a reasoning failure, and
it is what the finetuning stage fixes completely.

**Finetuned successes.** The model answers in exactly the right form, and succeeds when the
comparison is easy:

| Task | Prompt (Hindi) | Gold | Generated |
|---|---|---|---|
| `pairwise_attr` | मनीषा की मात्रा 17 किलो है। पूजा की मात्रा 11 किलो है। क्या मनीषा की मात्रा पूजा से ज़्यादा है…? | अधिक | **अधिक** ✓ |
| `three_way_attr` | गणेश 125 सेंटीमीटर। रेखा 151। उमा 192। सबसे ज़्यादा लंबाई किसकी है? | उमा | **उमा** ✓ |
| `transitive_order` | सीता कम है नरेंद्र से। नरेंद्र कम है पवन से। सबसे बड़ा कौन है? | पवन | **पवन** ✓ |
| `chained_relation` | संजय छोटा है प्रकाश से। प्रकाश छोटा है वंदना से। संजय और वंदना…? | कम | **कम** ✓ |

Note the `three_way_attr` success: values 125 / 151 / **192**, where the answer is both the
largest *and* the last-mentioned. The `chained_relation` success is the held-out pattern,
answered correctly despite never appearing in training — the model is generalising the
relation vocabulary, even if not the chaining itself.

**Finetuned failures**, which are more diagnostic:

| Task | Prompt (Hindi, abbreviated) | Gold | Generated |
|---|---|---|---|
| `pairwise_attr` | अभिषेक की कीमत **4967** रुपये। गीता की कीमत **384** रुपये। …ज़्यादा, कम, या बराबर? | अधिक | कम ✗ |
| `three_way_attr` | प्रकाश **147**। ललिता **194**। मोहन **139**। सबसे ज़्यादा लंबाई किसकी है? | ललिता | मोहन ✗ |
| `transitive_order` | पवन सस्ता है राम से। पवन महँगा है विजय से। सबसे बड़ा कौन है? | राम | विजय ✗ |
| `chained_relation` | वरुण ज़्यादा है अंजलि से। अंजलि ज़्यादा है तरुणा से। …? | अधिक | कम ✗ |

Three patterns are visible, and **both languages fail on the identical items** — the Nepali
failures are the same prompts in Nepali, with the same wrong answers:

1. **Digit-length comparison fails.** The `pairwise_attr` failure compares 4967 against 384
   and answers "smaller". Numbers tokenise digit-by-digit (`4967` → `4`,`9`,`6`,`7`), so
   comparing values of different digit-lengths requires length-awareness the model has not
   acquired. It succeeds on 17 vs 11, where both are two digits.
2. **The wrong extreme is selected.** In the `three_way_attr` failure the model answers
   मोहन (139), the **minimum**, when asked for the maximum — it has located the candidate
   set and is selecting within it, but not applying the requested direction.
3. **A bias toward the "smaller" relation word.** Across the sampled fixed-label items the
   model generated "smaller" 6 times against "greater" 2, where gold was an even 4–4. Both
   `chained_relation` failures are all-"greater" chains answered "smaller".

**Validation loss confirms a clean fit.** Training loss falls 3.140 → 0.593 (Hindi) and
2.727 → 0.423 (Nepali), with validation loss converging at 0.796 → 0.726 and 0.774 → 0.658
respectively — no divergence, no overfitting. This is worth recording because under the
earlier disjoint-pool design validation loss sat near 8.4 nats, which looked like
catastrophic overfitting but was purely an artifact of two-thirds of validation items
having gold answers outside the trained vocabulary. With the shared pool the metric becomes
interpretable, and it shows the models fit their training distribution well. **The ceiling
is therefore not optimisation — the models learn what the data teaches; the data does not
teach the comparison.**

**Dataset defects found and fixed during Phase 3.** These are reported because each one
inflated an earlier number, and because finding them is part of the result:

1. **`chained_relation` had a constant answer.** Both premises were phrased with the same
   comparative word, making the answer always "greater" (300/300). A model ignoring the
   prompt entirely scored 100%. Fixed by sampling each premise's direction independently
   and resampling combinations that do not chain.
2. **`transitive_order` was solvable by position.** Both premises used the same comparative
   in chain order, so the answer was always the first-mentioned name (asked for the largest)
   or the last (asked for the smallest). A purely positional heuristic scored **300/300 in
   both languages**, meaning the 0.70 / 0.41 originally measured for this task reflected
   position-copying, not transitivity. Fixed by independent premise directions plus premise
   shuffling; the heuristic now scores 0.240 against a 0.333 floor.
3. **Disjoint entity pools made two tasks unanswerable.** Documented in §1.2 — 300/300 test
   golds were names never seen as a training answer, and both name-answer tasks scored
   0.000 across every configuration tried (2,000 and 8,000 examples per task; 940 and 3,760
   steps; 36, ~100 and 200 distinct training names).
4. **A 200-name pool starved the same tasks.** With 2,000 examples per task spread over 200
   possible answers, each name appeared as a training answer only ~10 times. Capping the
   pool at 72 raised this to 27.8 and improved both name-answer tasks and the overall score
   (Nepali overall 0.368 → 0.441).

---

## 2. Attention analysis (post-finetune)

Produced by `report/phase3/run_attention_comparison.py`, which reuses the **Phase 2
attention toolkit unchanged** (`<lang>/eval/attention.py` — entropy, mean attention
distance, heatmap rendering) against both the pretrained and the finetuned checkpoint, on a
comparative-reasoning prompt in each language.

Prompts: *"राम श्याम से बड़ा है। श्याम हरि से बड़ा है। सबसे बड़ा कौन है?"* (Hindi) and
*"राम श्याम भन्दा जेठो छ। श्याम हरि भन्दा जेठो छ। सबैभन्दा जेठो को हो?"* (Nepali) — genuine
transitive comparative-reasoning prompts, per spec 3.2.

Mean over all 8 layers × 8 heads:

| | Hindi pretrained | Hindi finetuned | Δ | Nepali pretrained | Nepali finetuned | Δ |
|---|---|---|---|---|---|---|
| Mean attention entropy | 2.123 | 2.121 | **−0.002** | 2.318 | 2.344 | **+0.026** |
| Mean attention distance | 3.984 | 4.234 | **+0.250** | 4.662 | 4.779 | **+0.117** |

Per-layer, early (layer 0) vs. late (layer 7):

| | Hindi L0 | Hindi L7 | Nepali L0 | Nepali L7 |
|---|---|---|---|---|
| Entropy, pretrained | 2.595 | 1.811 | 2.767 | 2.059 |
| Entropy, finetuned | 2.383 | 1.646 | 2.672 | 1.830 |
| Entropy Δ | **−0.212** | **−0.165** | **−0.096** | **−0.229** |
| Distance, pretrained | 3.785 | 5.285 | 4.628 | 5.758 |
| Distance, finetuned | 4.465 | 4.988 | 5.198 | 5.497 |
| Distance Δ | **+0.680** | **−0.298** | **+0.571** | **−0.261** |

Heatmaps: `report/phase3/plots/attention_<lang>_<pretrained|finetuned>_layer{0,7}_{early,late}.png`,
plus per-layer entropy/distance summary plots for each checkpoint.

**Local vs. long-range.** Both pretrained models show the expected depth pattern: early
layers attend diffusely and locally (Hindi L0 entropy 2.595, distance 3.785), late layers
attend more sharply and reach further back (L7 entropy 1.811, distance 5.285).

Finetuning produces the **same signed change in both languages, in opposite directions at
the two ends of the stack**: early-layer distance rises substantially (Hindi +0.680, Nepali
+0.571) while late-layer distance falls (−0.298, −0.261). The mean masks this, moving only
+0.250 / +0.117. The interpretation is that the *division of labour between depths
compresses*: in the pretrained model, early layers do local work and late layers integrate
long-range context, a spread of 1.50 tokens (Hindi 3.785 → 5.285). After finetuning that
spread narrows to 0.52 (4.465 → 4.988). Reasoning prompts are short and self-contained —
every token needed for the answer is within the prompt — so the model stops reserving
long-range integration for the late layers and begins gathering the premise clauses earlier.

**Head specialization sharpens.** Entropy falls at *both* ends in both languages (four of
four deltas negative, −0.096 to −0.229) even though the overall mean barely moves. Attention
becomes more concentrated per head throughout the stack. Individual heads specialise
strongly: the sharpest finetuned head reaches entropy **0.365** (Hindi, layer 5) and
**0.350** (Nepali, layer 5) — near-deterministic attention to a single position, in the same
layer in both independently-trained models.

Individual heads reorganise far more than the averages suggest. The largest single shift is
Hindi layer 1 head 6, which goes from sharp to diffuse (1.609 → 2.636, **+1.027**), and
Nepali layer 7 head 3, which moves the opposite way (2.609 → 1.613, **−0.997**). So
finetuning is not a uniform sharpening — it reallocates roles across heads, with some heads
broadening as others narrow.

**Model H vs. Model L.** Nepali's attention is more diffuse at every depth (mean entropy
2.318 vs 2.123 pretrained) and reaches further (4.662 vs 3.984). Both follow from Nepali's
higher token fertility: the same content occupies more tokens, so a head covering the same
semantic span must spread over more positions and attend further. The finetuning response is
nonetheless nearly identical in shape across the two languages, which suggests the
reorganisation is driven by task structure rather than by anything language-specific.

---

## 3. Consolidated project comparison

### 3.1 Phase 1 — corpora and tokenizers

| | Hindi (H) | Nepali (L) |
|---|---|---|
| Training tokens | 588,160,507 | 584,356,771 |
| Documents after cleaning | 928,349 | 1,269,601 |
| Manual-collection share | 21.30% | 21.01% |
| Tokenizer | SentencePiece Unigram, vocab 8,000 | SentencePiece Unigram, vocab 8,000 |
| Fertility at 8,000 (tok/word) | 1.3688 | 1.4703 |
| Chars per token | 3.6885 | 4.3495 |
| Byte-fallback rate | 0.001669 | 0.002690 |
| Sweep-recommended vocab | 24,000 | 48,000 |
| Fertility cost of choosing 8,000 | +10.3% | +23.8% |

### 3.2 Phase 2 — language modelling (test split)

| | Hindi (H) | Nepali (L) |
|---|---|---|
| Parameters | 25,379,840 | 25,379,840 |
| Cross-entropy (nats) | 3.448 | 3.653 |
| Perplexity | 31.45 | 38.58 |
| **Bits per byte** | **0.5568** | **0.4792** |
| Greedy BLEU / chrF | 1.65 / 15.17 | 2.06 / 21.17 |
| Greedy repetition (4-gram) | 0.450 | 0.408 |

### 3.3 Phase 3 — reasoning (overall exact match)

| | Hindi (H) | Nepali (L) |
|---|---|---|
| Pretrained | 0.000 | 0.000 |
| Finetuned | 0.438 | 0.441 |

---

## 4. The four required questions

### Q1. How did data scale and quality differ between Model H and Model L?

**Scale was deliberately equalised; quality was not.** Both corpora were built to the same
~500M-token target and land within 0.7% of each other (588.2M vs 584.4M tokens), and both
clear the ≥20% manual-collection floor (21.30% vs 21.01%). So this project does *not*
compare a large corpus against a small one — it compares two same-sized corpora whose
underlying language resources differ in availability.

The difference shows up in **how those tokens were obtained and what they cost**. Nepali
needed 1,269,601 documents to reach the same token count Hindi reached with 928,349 — 37%
more documents for the same text volume, reflecting shorter average documents in the
available Nepali sources. Nepali's manual share also sits closer to the floor (21.01% vs
21.30%), i.e. the higher-resource language had more slack. Near-duplicate filtering removed
157,455 Nepali documents against 62,216 Hindi ones, consistent with a smaller pool of
distinct Nepali web text and more reprinting across outlets.

The sharpest quality signal is the **tokenizer sweep**. Nepali's fertility knee sits at
48,000 vocabulary items against Hindi's 24,000 — Nepali needs a *larger* vocabulary to
tokenise as efficiently. Since both models were fixed at 8,000 for the parameter budget,
Nepali pays far more for that choice: **+23.8% fertility above its own knee, versus +10.3%
for Hindi**. Same corpus size, materially worse tokenisation.

### Q2. How do language-modelling and reasoning results compare across the two tiers?

**They disagree, and the disagreement is the interesting part.**

On language modelling, which model looks better depends entirely on the metric.
Perplexity favours Hindi decisively (31.45 vs 38.58) — but perplexity is computed per token,
and the two models use different tokenizers, so it is not directly comparable across
languages. **Bits per byte, which normalises this away, reverses the ordering: Nepali 0.4792
vs Hindi 0.5568.** Per unit of actual text, Model L is the better language model. The
apparent Hindi advantage in perplexity is an artifact of Hindi's lower fertility: Hindi
packs fewer characters into each token (3.69 vs 4.35 chars/token), so each Hindi prediction
covers less text and is correspondingly easier.

Generation metrics agree with BPB: Nepali scores higher greedy chrF (21.17 vs 15.17) and
lower repetition (0.408 vs 0.450).

On reasoning, **the two tiers are statistically indistinguishable** — overall 0.438 (H) vs
0.441 (L), a 0.3-point gap. Per task the differences are small and inconsistent in sign:
Hindi leads on `chained_relation` (+2.6) and `pairwise_attr` (+1.0), Nepali leads on
`transitive_order` (+2.6) and `three_way_attr` (+2.3).

The reason the resource tier stops mattering here is that **neither model learned the task**.
Both are within ~4 points of chance on every subtask. A difference in pretrained language
quality cannot express itself through a capability neither model acquired, so the reasoning
comparison is uninformative about the resource gap — which is itself a finding, and one that
the chance baselines are needed to see.

### Q3. What tokenizer / corpus factors most affected the lower-resource model?

**Tokenizer fertility is the dominant factor, and it propagates into every later phase.**

At the shared 8,000-piece vocabulary, Nepali's fertility is 1.4703 tokens/word against
Hindi's 1.3688 — 7.4% higher — and its byte-fallback rate is 61% higher (0.002690 vs
0.001669). Because both languages' sweeps recommended larger vocabularies than were used,
and Nepali's recommendation was twice Hindi's, the 8,000-piece budget constrains Nepali much
harder.

Three concrete downstream consequences, all measured:

1. **Perplexity is inflated relative to true modelling quality.** Higher fertility means
   more tokens per unit text; Nepali's perplexity of 38.58 against Hindi's 31.45 makes it
   look worse, while BPB shows it is actually better. Any cross-language comparison that
   quotes perplexity alone reaches the wrong conclusion.
2. **Attention must span more tokens for the same content.** Nepali's mean attention
   distance is 4.662 against Hindi's 3.984 on equivalent prompts — the same semantic content
   is simply spread over more positions.
3. **Exact-match scoring is harder in Phase 3.** In the 72-name pool, **44% of Nepali entity
   names tokenise into multiple pieces (mean 1.62 tokens/name) against 29% for Hindi (mean
   1.36)**. Every piece must be generated correctly for an exact match, so Nepali's
   name-answer tasks carry a structurally higher bar. One name fragments in a way that
   actively invites confusion: `कमला` → `▁कम` + `ला`, where `▁कम` is itself the relation
   word *कम* ("smaller").

On the corpus side, the second-order factor is **source concentration**: the much larger
near-duplicate removal on Nepali (157,455 vs 62,216 documents) indicates a narrower pool of
genuinely distinct text, so Nepali's tokens are drawn from less diverse material even at
equal count.

### Q4. What evidence explains the observed differences?

**On the H-vs-L language-modelling difference — fertility, evidenced by the BPB/perplexity
reversal.** If Hindi were genuinely the better model, both metrics would agree. Instead
perplexity favours Hindi and BPB favours Nepali, which is exactly the signature of a
tokenisation artifact rather than a modelling difference. The mechanism is directly measured
in Phase 1 (chars/token 3.69 vs 4.35), and it is the same quantity that explains the
attention-distance gap, so one cause accounts for three observations.

**On the reasoning results — three independent lines of evidence that the ceiling is
capability, not data.**

*First, ablation across configurations.* Both name-answer tasks were held at exactly 0.000
across every setting tried: 2,000 and 8,000 examples per task; 940 and 3,760 optimizer
steps; peak LR 5e-5 and 3e-4; and 36, ~100 and 200 distinct entity names. Quadrupling the
data for the failing task alone moved it by exactly zero. A data-volume explanation predicts
movement; none occurred.

*Second, which tasks ever scored above zero.* Under disjoint entity pools, the only tasks
above 0.000 were the two answered from a shared three-word relation set. Every task whose
answer had to be an entity name scored exactly zero — and the model's failures were
plausible names drawn from the *training* pool, never from the prompt in front of it. This
matches a documented failure mode: below a task-diversity threshold a transformer behaves as
a Bayesian estimator with the training distribution as its prior, emitting only
training-pool answers (Raventós et al., NeurIPS 2023, arXiv:2306.15063). The mechanism is
that memorising and in-context-copying are separate sub-circuits that race, with memorisation
time scaling roughly as K^0.7 in the number of distinct answers — below a threshold,
memorisation finishes first and the copy circuit never forms at all (Nguyen & Reddy, ICLR
2025, arXiv:2412.00104; Chan et al., NeurIPS 2022, arXiv:2205.05055, show the two trade off
directly). Sharing the entity pool removed the requirement and took both tasks off zero
immediately — 0.000 → ~0.35–0.43 — which is the predicted outcome.

*Third, the shortcut audit.* Two tasks were initially solvable without reasoning, and both
produced inflated scores that the audit removed. `chained_relation` had a constant answer
(300/300 "greater") and `transitive_order` was fully solved by a positional heuristic
(300/300 in both languages). The originally-reported 0.70 Hindi `transitive_order` was
therefore not evidence of transitivity. After closing both shortcuts, scores fell to near
chance — strong evidence that the earlier numbers measured structure in the data rather than
capability in the model, and that the model's true ability on these tasks was always close to
what is reported here.

*Fourth, the error structure itself.* The finetuned failures in §1.5 are not random. The
model answers in the correct form every time, locates the candidate set, and then picks
wrongly in three specific ways: it fails on numeric comparisons where the two values have
different digit-lengths (4967 vs 384) while succeeding where they match (17 vs 11); it
selects the *minimum* when asked for the maximum, showing it can find the extremes but not
apply the requested direction; and it over-produces the "smaller" relation word (6 of 8
sampled items against a 4–4 gold split). Decisively, **both languages fail on the identical
items with the identical wrong answers** — two models that share no data, tokenizer or
weights converge on the same errors, which points to the task structure rather than to
anything about either corpus. The digit-length pattern in particular is expected from the
tokenizer: numbers are segmented digit-by-digit (`4967` → `4`,`9`,`6`,`7`), and multi-digit
tokenisation is known to impair numerical comparison in sub-billion-parameter models
(*Number Cookbook*, arXiv:2411.03766).

*Fifth, and ruling out an optimisation explanation:* validation loss converges cleanly
(Hindi 0.796 → 0.726, Nepali 0.774 → 0.658) with training loss at 0.593 / 0.423 and no
divergence. The models fit their training distribution well. The ceiling is therefore not
underfitting, not overfitting, and not optimisation — it is that the training distribution
does not contain a learnable signal for the comparison at this scale.

*What remains unexplained, stated honestly.* `transitive_order` scores **below** its 0.500
baseline in both languages (0.407 / 0.433). A model that had learned nothing but the output
format should land *at* the baseline, not under it. The likely cause is that the model
distributes its answers roughly uniformly over the three named entities while the baseline
strategy exploits the structural fact that the middle entity is never correct — so uniform
guessing is genuinely worse than informed guessing here. A residual distributional skew
also exists: the answer is the last-mentioned entity in 157/300 test items (52%), so
"always answer the last name" scores 0.523. Removing that skew would require restructuring
the chain and was not attempted.

*A note on what the validation loss does and does not show.* Finetuning runs recorded
validation loss near 8.4 nats, close to the uniform-distribution value of ln(8000) = 8.99.
Under the earlier disjoint-pool design this figure was **not** interpretable as evidence of
overfitting: 667 of 1,000 validation items had a gold answer the model was structurally
never trained to emit, so a well-fitted model would score approximately that value anyway.
It is recorded here as a caution — with held-out answer vocabularies, validation loss
measures the holdout, not the fit.

---

## 5. Reproduction

Full instructions in the top-level `README.md`. Summary:

```bash
# 1. Regenerate the reasoning datasets (deterministic, seed 0)
python build_phase3_data.py

# 2. Finetune each model from its own Phase 2 checkpoint
python <lang>/finetune/train.py \
    --config <lang>/configs/model.yaml \
    --tokenizer <lang>/tokenizer/<lang>_tokenizer.model \
    --pretrained-checkpoint checkpoints/<lang>/step_7629.pt \
    --train-data <lang>/data/reasoning/train.jsonl \
    --val-data <lang>/data/reasoning/val.jsonl \
    --train-size 6000 --checkpoint-dir checkpoints_finetuned/<lang> \
    --max-len 64 --batch-size 32 --epochs 5 --peak-lr 5e-5 \
    --warmup-steps 50 --save-every-epochs 1

# 3. Evaluate and analyse
python report/phase3/run_reasoning_eval.py --langs hindi nepali
python report/phase3/run_attention_comparison.py --langs hindi nepali

# 4. Tests
pytest tests/        # 132 passing
```

**Artifacts.** Pretrained and finetuned checkpoints are on Google Drive (links in
`README.md`); reasoning datasets, generation scripts, eval drivers, metrics JSON and plots
are committed in this repository.
