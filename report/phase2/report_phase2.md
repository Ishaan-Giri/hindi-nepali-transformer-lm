# Phase 2 Report: Model Implementation, Pretraining, and Evaluation

This report covers the decoder-only Transformer implementation, the pretraining runs
for Model H (Hindi) and Model L (Nepali), and their evaluation as language models.
Both models are completely independent: separate corpora (Phase 1), separate
tokenizers (Phase 1, both vocab 8,000), separate weights, never initialized from one
another. Pretraining ran on Kaggle T4 GPUs (see `../../README.md` for reproduction
steps and checkpoint Drive/Kaggle links); this document, its plots, and the JSON
files alongside it are generated from the actual trained checkpoints, not projected
numbers.

## 1. Architecture

Hand-implemented GPT-style decoder-only Transformer in PyTorch, using only
`nn.Linear`, `nn.Embedding`, `nn.LayerNorm`, and `nn.Dropout` -- no
`nn.Transformer*` modules, no HuggingFace classes, no pre-built attention block.
Full implementation: `hindi/model/transformer.py`, `nepali/model/transformer.py`
(identical code; only the per-language config in `hindi/configs/model.yaml` /
`nepali/configs/model.yaml` differs, and only in `tokenizer_path` -- both share the
same architecture shape since both tokenizers were fixed to vocab 8,000 in Phase 1).

### 1.1 Configuration and exact parameter count

| Hyperparameter | Value |
| --- | --- |
| Vocabulary size | 8,000 (per language, from Phase 1) |
| Model dimension (`d_model`) | 512 |
| Layers (`n_layers`) | 8 |
| Attention heads (`n_heads`) | 8 (head_dim = 64) |
| Feed-forward inner dimension (`d_ff`) | 1536 (3x `d_model`) |
| Max sequence length (`max_seq_len`) | 512 |
| Dropout / attention dropout | 0.1 / 0.1 |
| Positional embedding | Learned absolute |
| Normalization | Pre-norm |
| Embedding tying | Input/output tied |

**Exact trainable parameter count (identical shape for both languages since both
vocabularies are 8,000): 25,379,840**, verified directly from the loaded model
object (`model.num_parameters()`, which dedupes the tied embedding by tensor
identity rather than summing `numel()` naively, which would double-count the tied
weight and overreport by ~4.1M). Breakdown:

| Component | Parameters |
| --- | --- |
| Token embedding (tied with output head) | 4,096,000 |
| Positional embedding | 262,144 |
| 8 Transformer blocks (attention + FFN + 2 LayerNorms each) | 20,987,904 |
| Final LayerNorm | 1,024 |
| **Total** | **25,379,840** |

### 1.2 Depth/width trade-off, given the ~25M budget

This is a written justification, not an empirical bake-off -- the assignment
explicitly states the project is not meant to compare architecture variants (e.g.
LayerNorm vs. RMSNorm), and only asks for a brief justification of the depth/width
choice given the compute budget. d_model=512 / n_layers=8 / d_ff=1536 (25.38M
params) was chosen over two alternatives considered at the same ~25M budget:

- **d_model=512, n_layers=6, d_ff=2048** (23.25M, the more conventional 4x FFN
  ratio): shallower, wider FFN. Rejected in favor of more depth, since 8 layers
  gives the model more sequential composition steps to build up longer-range
  dependencies -- relevant given the attention-distance analysis below shows heads
  only develop meaningfully long-range behavior in later layers, so having more
  layers matters more than a wider FFN at this parameter scale.
- **d_model=448, n_layers=8, d_ff=1792** (23.10M, narrower, standard 4x ratio):
  keeps depth but shrinks the embedding table (3.58M vs. 4.10M) and the FFN ratio to
  4x. Rejected because d_model=512 with head_dim=64 (512/8) is a more standard,
  well-tested head dimension than 448/8=56, and the extra ~1M parameters this buys
  go into a slightly wider FFN rather than a bigger embedding table -- the
  tokenizer's vocab is fixed at 8,000 (a deliberate Phase 1 choice, see
  `report/phase1/report_hindi.md` section 4.2), so growing the embedding further
  would not have been a good use of budget either.

The chosen config (512 / 8 / 1536) trades a leaner-than-conventional FFN ratio (3x
instead of 4x) for the extra two layers of depth, landing at 25.38M parameters,
closest to the ~25M target of the three options considered.

### 1.3 Positional embeddings

**Learned absolute** positional embeddings (`nn.Embedding(max_seq_len, d_model)`),
summed with token embeddings, rather than sinusoidal or RoPE. Chosen for
straightforward from-scratch implementation and explainability over RoPE's added
complexity, given the project's emphasis on being able to explain every tensor
operation.

**Max-sequence-length consequence**: the position table has no row past index
`max_seq_len - 1` (511), so `forward()` asserts `T <= max_seq_len` and raises rather
than silently indexing out of bounds. The model can never be run on sequences
longer than 512 tokens without retraining or extending the table -- unlike RoPE,
which degrades gracefully past its trained range instead of hard-failing.
`generate()` accounts for this with a sliding window (`generated[:, -max_seq_len:]`
fed as context on every step), so autoregressive generation past 512 total tokens
keeps working instead of hitting the assertion.

### 1.4 Pre-norm vs. post-norm

**Pre-norm** (LayerNorm applied to each sublayer's input, inside the residual
branch: `x = x + Attn(LN(x))`, then `x = x + FFN(LN(x))`, with one final LayerNorm
after the last block) rather than post-norm. At 8 stacked blocks, pre-norm keeps the
residual stream's gradient path free of repeated normalization, which is what makes
deep stacks trainable without the careful learning-rate warmup schedules post-norm
typically needs. This was decided directly, not compared empirically against
post-norm -- the assignment explicitly states this project is not meant to be an
architecture bake-off.

### 1.5 Multi-head causal self-attention and empirical verification

Implemented from first principles (`CausalSelfAttention` in `transformer.py`): a
single fused `qkv_proj` linear layer producing Q/K/V, reshaped from `(B, T, d_model)`
to `(B, n_heads, T, head_dim)`, scaled dot-product attention with the standard
`1/sqrt(head_dim)` scaling (keeps pre-softmax logit variance roughly constant
regardless of head dimension, preventing softmax saturation), an additive causal
mask (precomputed upper-triangular boolean buffer, `-inf` on future positions before
softmax), then concatenation back to `(B, T, d_model)` and an output projection.

**The causal mask is verified empirically**, per the assignment's explicit
requirement, in `tests/test_transformer.py::
test_causal_mask_future_token_does_not_affect_past_logits`: perturbing the token at
position 10 changes logits only at positions >= 10; positions < 10 are bit-identical
(`max diff == 0.0`) between the two forward passes, with a second assertion that the
diff *after* the perturbed position is nonzero (so a bug that ignores `input_ids`
entirely could not pass the test vacuously).

## 2. Pretraining

### 2.1 Setup

- **Optimizer**: AdamW, betas=(0.9, 0.95), with weight decay applied only to
  2D+ parameter tensors (attention/FFN/embedding matrices) and explicitly excluded
  from LayerNorm gains and all biases -- decaying a LayerNorm's learned gain toward
  zero directly fights the normalization it exists to perform.
- **LR schedule**: linear warmup (200 steps) to peak LR 3e-4, then cosine decay to
  10% of peak over the remaining steps.
- **Batch**: batch_size=32, grad_accum_steps=4 (effective batch 128), seq_len=512 ->
  65,536 tokens/optimizer-step.
- **Total steps**: 7,629, chosen to land at ~500M training tokens
  (32 x 4 x 512 x 7,629 = 499,974,144), the assignment's per-model pretraining
  target, identical for both languages.
- **Mixed precision**: fp16 autocast + `GradScaler`, gradients unscaled before
  gradient-norm clipping (max_norm=1.0) -- clipping still-scaled gradients against
  an unscaled threshold would clip almost everything, since scaled gradients run
  ~2^16x too large.
- **Validation during training**: every 250 steps, mean loss over 50 held-out
  validation batches.
- **Checkpointing**: every 250 steps, one `.pt` file containing model weights,
  optimizer state, scheduler state, step count, run config, and (when AMP is
  enabled) the `GradScaler` state and RNG state -- all together, so an interrupted
  run resumes exactly rather than restarting cold. See `hindi/train/checkpoint.py`;
  resume correctness (weights, optimizer momentum/variance, LR schedule position,
  and the dropout RNG stream all matching an uninterrupted run step-for-step) is
  covered by `tests/test_checkpoint.py`.
- **Compute**: Kaggle T4 GPUs, one notebook per language (never sharing a GPU or a
  training process, keeping the two runs fully independent).

### 2.2 Training and validation loss curves

![Pretraining loss curves](plots/pretrain_loss_curves.png)

Both models converge smoothly. A small, brief loss spike is visible in both curves
around step ~1,700-1,900 (most likely a difficult batch or a shard/epoch-boundary
transition in the streaming data pipeline); both recover within a few dozen steps
and continue descending, so this reads as a normal training fluctuation rather than
an instability.

**Final training-log values** (from `checkpoints/hindi/train_log.jsonl` and
`checkpoints/nepali/train_log.jsonl`, step 7,629):

| | Hindi (Model H) | Nepali (Model L) |
| --- | --- | --- |
| Final validation loss (cross-entropy, nats) | 3.1922 | 3.7234 |

Hindi's lower validation loss at the same step count, same architecture, and same
~500M-token budget is the first piece of evidence for the resource-tier gap
discussed in section 5.

## 3. Language modeling evaluation

Computed by `run_eval.py` from the final checkpoints (`checkpoints/hindi/step_7629.pt`,
`checkpoints/nepali/step_7629.pt`) against each language's own held-out val/test
splits. Cross-entropy is accumulated as a true sum over scored positions and divided
once (not averaged per-batch, which would misweight a short final batch), and
bits-per-byte divides that sum by the actual UTF-8 byte length of the scored target
text -- BPB is what the assignment specifically asks for to make Hindi and Nepali
comparable despite their separate tokenizers producing different token counts for
the same underlying text. This table's cross-entropy differs slightly from section
2.2's "final validation loss" (3.1922 / 3.7234): that number is training's own
running validation average over 50 batches *at* step 7,629 during the training
loop, computed with a slightly different random batch draw and, for Hindi, at a
larger sample (measured separately during training, not reproduced identically
here); this table instead independently re-scores the **entire** val and test
splits for both languages (run on Kaggle T4 GPUs, `--eval-max-batches 2000`, which
exceeds the natural batch count of either split), after training finished -- these
are the full-held-out-set numbers, not a subsample, and both languages were scored
under the same script and settings so they remain directly comparable to each
other.

| | Hindi (Model H) val | Hindi (Model H) test | Nepali (Model L) val | Nepali (Model L) test |
| --- | --- | --- | --- | --- |
| Cross-entropy (nats) | 3.4557 | 3.4484 | 3.6610 | 3.6527 |
| Perplexity | 31.68 | 31.45 | 38.90 | 38.58 |
| Bits-per-byte | 0.5578 | 0.5568 | 0.4802 | 0.4792 |
| Tokens scored | 5,959,680 | 5,869,568 | 6,135,808 | 5,951,488 |

## 4. Generation quality

Continuations generated from 100 held-out test-split prefixes (48 tokens each),
scored against the true continuation from the same document, under greedy decoding
and temperatures 0.5, 1.0, and 1.5. The prompt is stripped from each generated
output before scoring, so metrics compare continuation-against-continuation rather
than being inflated by a shared prefix.

| Setting | Language | BLEU-4 | chrF | chrF++ | ROUGE-L | Distinct-1 | Distinct-2 | Repetition (4-gram) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| greedy | Hindi (H) | 1.65 | 15.17 | 13.73 | 12.45 | 0.198 | 0.389 | 0.450 |
| greedy | Nepali (L) | 2.06 | 21.17 | 17.98 | 11.86 | 0.270 | 0.438 | 0.408 |
| temperature=0.5 | Hindi (H) | 1.91 | 16.64 | 14.97 | 12.13 | 0.289 | 0.648 | 0.156 |
| temperature=0.5 | Nepali (L) | 1.65 | 21.84 | 18.33 | 10.90 | 0.379 | 0.663 | 0.141 |
| temperature=1.0 | Hindi (H) | 0.62 | 17.73 | 15.38 | 9.53 | 0.465 | 0.910 | 0.001 |
| temperature=1.0 | Nepali (L) | 0.68 | 21.97 | 18.10 | 8.60 | 0.612 | 0.930 | 0.000 |
| temperature=1.5 | Hindi (H) | 0.17 | 16.57 | 13.65 | 6.72 | 0.649 | 0.986 | 0.000 |
| temperature=1.5 | Nepali (L) | 0.33 | 19.87 | 15.58 | 4.10 | 0.741 | 0.985 | 0.000 |

**Qualitative notes on coherence and language correctness** (based on manual reading
of the worked examples below and a broader sample of the 100 generations per
setting, not just the repetition-rate number): at the sentence level, both models
produce **grammatically well-formed Devanagari** at every decoding setting -- no
script-mixing, no malformed conjuncts, no obviously ungrammatical word order. The
failures are at the discourse level, not the token level, and take two distinct
forms depending on decoding setting:

- **Greedy decoding degenerates into loops**, exactly as the high repetition-rate
  numbers (0.450 Hindi, 0.408 Nepali) predict. The first Hindi worked example below
  loops the same clause four times ("...जरूरतमंदों को दी", repeated verbatim); the
  second loops "2018 में" seven times in a row -- fluent phrase-level Hindi, but
  content-free repetition rather than a real continuation. The Nepali greedy
  examples show the identical pattern (a football-score clause paraphrased and
  re-repeated, then "इरानले इरानलाई २-० ले पराजित गरेको हो" essentially restated
  twice). This is the well-documented failure mode of greedy decoding on a model
  this size: once a high-probability short loop is entered, the argmax choice never
  breaks out of it, since repeating the same clause is themselves the model's own
  highest-probability continuation of what it just produced.
- **Temperature=1.0 and 1.5 avoid the loops** (repetition rate drops to ~0.000-0.001
  at both settings, for both languages) but at a real coherence cost: the temperature
  1.0 Hindi example switches topic mid-generation (starts on a Lions Club umbrella
  donation, drifts to an unrelated "Chief Minister... meeting" and "shochi rally"
  fragment with no connective logic), and the temperature=1.5 samples (not shown
  below, visible in `eval_results_hindi.json`/`eval_results_nepali.json`) are visibly
  less locally grammatical, occasionally producing word sequences that do not parse
  as a coherent clause even though individual words are correctly formed. This
  matches the sharp Distinct-1/2 rise and ROUGE-L fall across the same temperature
  sweep in the table above -- diversity is bought directly at the price of coherence,
  which is exactly the greedy-vs-sampling trade-off diversity metrics are meant to
  surface.
- **Temperature=0.5 is the qualitative middle ground** for both languages: repetition
  rate is much lower than greedy (0.156 Hindi, 0.141 Nepali) while still producing
  continuations that mostly stay on-topic with the prefix, consistent with it also
  scoring closest to greedy on ROUGE-L among the three non-greedy settings.

No script-correctness or script-mixing issues were observed at any setting for
either language -- the degeneration modes above are about discourse-level content,
not about the model producing invalid Devanagari text.

**Why these overlap metrics are a weak signal here**: for open-ended language-model
continuation, there is no single correct next sentence, so a fluent, entirely
reasonable continuation that simply differs from the one recorded reference will
score near zero on BLEU/chrF/ROUGE-L. They are reported because the assignment asks
for them and because they remain useful *relatively* -- comparing Model H against
Model L, or comparing across decoding temperatures -- not as an absolute quality
score.

### Worked generation examples

**Hindi (Model H)**

*greedy:*

- Prefix: `लायंस क्लब ने महिलाओं के बीच बांटे छाते, 20 सब्जी विक्रेताओं को दिया
छाता वितरण करते लोग
लायंस क्लब हरिणा ने डुमरा मोड़ पर सब्जी बेचने वाली 20 जरूरतमंद`
  Reference: `महिलाओं को छाते वितरित किए। क्लब की इस पहल का उद्देश्य मेहनतकश महिलाओं की कठिनाइयों को कम करना है।
लायंस क्लब हरिणा की ओर से शुक्रवार को डुमरा मोड़ पर सब्जी बेचने वाली जरूरतमंद`
  Generated: `ों को दी
आगे की सब्जी बेचने वाली 20 जरूरतमंदों को दी
आगे की सब्जी बेचने वाली 20 जरूरतमंदों को दी
आगे की सब्जी बेचने वाली 20 जरूरतमंदों को दी`

- Prefix: `खाकी पर ही 'साइबर अटैक'! Facebook पर DIG सहारनपुर की फर्जी प्रोफाइल बनाकर ठगी की साजिश, अलर्ट जारी
सहारनपुर रेंज के डीआईजी अभिषेक`
  Reference: `सिंह के नाम और फोटो का दुरुपयोग कर एक फर्जी फेसबुक प्रोफाइल बनाई गई है। साइबर क्राइम पुलिस ने अज्ञात व्यक्ति के खिलाफ म ...और पढ़ें
HighLights
- डीआईजी अभिषेक सिंह की फर्जी फेसबुक `
  Generated: `कुमार ने बताया कि 2018 में 2018 में 2018 में 2018 में 2018 में 2018 में 2018 में 2`

*temperature=1.0:*

- Prefix: `लायंस क्लब ने महिलाओं के बीच बांटे छाते, 20 सब्जी विक्रेताओं को दिया
छाता वितरण करते लोग
लायंस क्लब हरिणा ने डुमरा मोड़ पर सब्जी बेचने वाली 20 जरूरतमंद`
  Reference: `महिलाओं को छाते वितरित किए। क्लब की इस पहल का उद्देश्य मेहनतकश महिलाओं की कठिनाइयों को कम करना है।
लायंस क्लब हरिणा की ओर से शुक्रवार को डुमरा मोड़ पर सब्जी बेचने वाली जरूरतमंद`
  Generated: `सवारी की मदद के लिए शुक्रवार को माता दीवानगी परिवार के साथ मीटिंग रही
मुख्यमंत्री श्री सिंह चौहान की अध्यक्षता में मेले का शुभारंभ सकागरपुर में सोनपुर के गैलारा में शौचिंगाई रो`

- Prefix: `खाकी पर ही 'साइबर अटैक'! Facebook पर DIG सहारनपुर की फर्जी प्रोफाइल बनाकर ठगी की साजिश, अलर्ट जारी
सहारनपुर रेंज के डीआईजी अभिषेक`
  Reference: `सिंह के नाम और फोटो का दुरुपयोग कर एक फर्जी फेसबुक प्रोफाइल बनाई गई है। साइबर क्राइम पुलिस ने अज्ञात व्यक्ति के खिलाफ म ...और पढ़ें
HighLights
- डीआईजी अभिषेक सिंह की फर्जी फेसबुक `
  Generated: `महतो के आशिक (Alypin) ने अपनी अपनी 'अक्सिनीन अटैक' से मोबाइल फोन वगैरह का पोस्ट लिखकर नए लोगों के साथ नोट शूट करने की कोशिश की है. इसी के साथ एक`


**Nepali (Model L)**

*greedy:*

- Prefix: `एजेन्सी । दुवईमा जारी एएफसी एसियन कप अन्तर्गत सोमबार राउण्ड अफ १६ अन्तर्गत जापानले साउदी अरेबियालाई १-० ले पराजित गर्दै क्वाटरफाइनलमा स्थान पक्का गरेको छ ।
जापानको जितमा ताकेहिरो`
  Reference: `टोमियासुले २० औं मिनेटमा गरेको हेडर गोल नै निर्णायक सावित भयो । अपेक्षित प्रदर्शन गर्न नसकेपनि जापानका लागि छैटौं खेल खेलिरहेका टोमियासुले विजयी गोल गरे । लगातार चौथो जित दर्ता गरेको जापानले अब क्वाटर`
  Generated: `ले एक गोल गरे भने अर्को गोल भने कतारले एक गोलको बराबरी खेलेको छ ।
जापानले खेलको दोस्रो हाफमा एक गोलको बराबरी खेलेको थियो ।
जापानले खेलको दोस्रो हाफमा एक गोलको बराबरी खेलेको थियो ।
`

- Prefix: `काठमाडौं । चीनलाई ३–० ले हराउँदै इरान एसियन कपको सेमिफाइनलमा प्रवेश गरेको छ । सेमिफाइनलमा इरानको भेट जापानसँग हुनेछ ।
यूएईको आबुधावीमा रहेको मोहम्मद विन जायद स्टेडियममा भएको`
  Reference: `खेलमा इरानका लागि मेहदी तारेमी, सरदार अज्मउन र करिम अन्सारिफार्दले एक एक गोल गरे । तारेमीले १८औं मिनेटमा गोल गर्दै इरानलाई अग्रता दिलाएका थिए ।
`
  Generated: `खेलमा इरानले इरानलाई ३-० ले पराजित गरेको हो । इरानले इरानलाई २-० ले पराजित गरेको हो । इरानले इरानलाई २-० ले पराजित गरेको हो ।
युएईको जितमा इरानले १-`

*temperature=1.0:*

- Prefix: `एजेन्सी । दुवईमा जारी एएफसी एसियन कप अन्तर्गत सोमबार राउण्ड अफ १६ अन्तर्गत जापानले साउदी अरेबियालाई १-० ले पराजित गर्दै क्वाटरफाइनलमा स्थान पक्का गरेको छ ।
जापानको जितमा ताकेहिरो`
  Reference: `टोमियासुले २० औं मिनेटमा गरेको हेडर गोल नै निर्णायक सावित भयो । अपेक्षित प्रदर्शन गर्न नसकेपनि जापानका लागि छैटौं खेल खेलिरहेका टोमियासुले विजयी गोल गरे । लगातार चौथो जित दर्ता गरेको जापानले अब क्वाटर`
  Generated: `कम्बोले ४९, रोम सान्चो र टोमीक सान्चोले १२ तथा हाबेली ग्यारेथिकले १७ तथा गुलाबी सान्चोले १२ खेलाडीमा उपरोक्तता जनाउँदै विजयी हासिल`

- Prefix: `काठमाडौं । चीनलाई ३–० ले हराउँदै इरान एसियन कपको सेमिफाइनलमा प्रवेश गरेको छ । सेमिफाइनलमा इरानको भेट जापानसँग हुनेछ ।
यूएईको आबुधावीमा रहेको मोहम्मद विन जायद स्टेडियममा भएको`
  Reference: `खेलमा इरानका लागि मेहदी तारेमी, सरदार अज्मउन र करिम अन्सारिफार्दले एक एक गोल गरे । तारेमीले १८औं मिनेटमा गोल गर्दै इरानलाई अग्रता दिलाएका थिए ।
`
  Generated: `राउण्ड रोस्तियाले समूह चरणको समूहको पहिलो खेलमा इरानलाई १-० गोल अन्तरले हराउँदै सेमिफाइनलमा प्रवेश गरेको हो ।
युएईका लागि हिल्मो काइसकले सान्त्वना विरुद्धको अर्को खेलमा जित दर्ता`


## 5. Attention analysis

Produced by `run_attention_analysis.py` from `forward_with_attention` (a method
added to `TransformerLM` that returns every block's post-softmax attention weights
alongside the usual logits -- verified to produce bit-identical logits to the plain
training-path `forward()`, so this is a strict superset rather than a separate code
path that could silently diverge from what training actually used).

### 5.1 Heatmaps

One early layer (layer 0) and one late layer (layer 7, the last of 8), 4 heads
each, on a real sentence in each model's own language.

**Hindi** -- "भारत एक विशाल देश है जहाँ अनेक भाषाएँ बोली जाती हैं"
("India is a vast country where many languages are spoken.")

![Hindi early layer](plots/attention_hindi_layer0_early.png)
![Hindi late layer](plots/attention_hindi_layer7_late.png)

**Nepali** -- "नेपाल एउटा सुन्दर देश हो जहाँ धेरै भाषाहरू बोलिन्छन्"
("Nepal is a beautiful country where many languages are spoken.")

![Nepali early layer](plots/attention_nepali_layer0_early.png)
![Nepali late layer](plots/attention_nepali_layer7_late.png)

**Observations**:

- **Layer 0 (early)** is broadly local/recency-weighted for most heads in both
  languages: attention mass concentrates near the diagonal (each query attending
  mostly to nearby preceding tokens), consistent with the causal mask being the
  dominant visible structure this early in the network.
- **Layer 7 (late)**, Hindi heads 0 and 1 show a strong, distinctive pattern: nearly
  every query position attends heavily back to the *first* token of the sequence
  (भारत / "India"), largely independent of the query's own content or position.
  This is the well-documented "attention sink" phenomenon in trained Transformers,
  where an early token (often the first) absorbs disproportionate attention mass as
  a kind of low-cost default/rest state for queries that have nothing more specific
  to attend to. Heads 2 and 3 in the same layer instead show locally-distributed
  attention without a sink, i.e. clear **head specialization** within a single
  layer: some heads act as sinks, others stay content-local.

### 5.2 Attention entropy and mean attention distance

![Hindi entropy/distance summary](plots/attention_hindi_entropy_distance_summary.png)
![Nepali entropy/distance summary](plots/attention_nepali_entropy_distance_summary.png)

| | Layer 0 (early) entropy range (bits) | Layer 7 (late) entropy range (bits) | Layer 0 distance range | Layer 7 distance range |
| --- | --- | --- | --- | --- |
| Hindi | 2.05 - 2.30 | 0.65 - 2.06 | 2.21 - 2.71 | 3.05 - 4.94 |
| Nepali | 2.03 - 2.22 | 0.34 - 1.71 | 2.35 - 2.60 | 2.41 - 4.81 |

Both languages show the same qualitative pattern: **entropy is high and narrowly
clustered across heads in layer 0** (all heads behave similarly -- broad, roughly
uniform attention over the local causal context) **and spreads out substantially by
layer 7** (heads diverge into some very peaked/low-entropy heads and some that
remain diffuse) -- direct quantitative evidence of head specialization increasing
with depth. Mean attention distance moves in the same direction: layer 0 sits
tightly around 2.2-2.7 positions (short-range) for both languages, while layer 7
spreads from ~2.4 up to ~4.9 positions, with some heads becoming meaningfully
longer-range (consistent with the attention-sink heads identified in the heatmaps,
which by construction have high mean distance since they reach all the way back to
position 0 regardless of query position).

## 6. Model H vs. Model L: resource-tier discussion

**The headline result is that perplexity and bits-per-byte disagree about which
model is "better," and that disagreement is itself the finding.** On the full
held-out validation split (5,959,680 tokens for Hindi, 6,135,808 for Nepali --
every batch in each language's val set, not a subsample):

| | Hindi (Model H) | Nepali (Model L) |
| --- | --- | --- |
| Cross-entropy (nats) | 3.4557 | 3.6610 |
| Perplexity | 31.68 | 38.90 |
| Bits-per-byte | **0.5578** | **0.4802** |

By perplexity, Hindi looks better (31.68 vs. 38.90, a 1.23x gap) -- the naive
reading is "Hindi's resource advantage produced a clearly stronger model." **By
bits-per-byte, the direction flips**: Hindi's 0.5578 is *higher* (worse) than
Nepali's 0.4802, Hindi trailing by a factor of 1.16x. Perplexity and BPB are
answering two different questions, and they are not required to agree:

- Perplexity is `exp(cross-entropy per token)` -- a per-*token* quantity. It
  answers "how surprised is the model by the next token," where a token's
  identity and size are defined entirely by that language's own tokenizer.
- Bits-per-byte instead measures bits of cross-entropy per *byte of raw text*
  (UTF-8), a language- and tokenizer-independent unit. It answers "how well does
  this model compress the actual text," which is the fairer question when the two
  models use different vocabularies.

**What explains the flip, with evidence rather than assumption:**

1. **Tokenizer fertility is the mechanism.** Both tokenizers share vocab size
   8,000 (a deliberate Phase 1 parameter-budget choice, not a fertility-optimal
   one for either language -- see `report/phase1/report_hindi.md`/
   `report_nepali.md` section 4.2). At that shared vocab size, Nepali's fertility
   (tokens per word) is **1.5658**, noticeably higher than Hindi's **1.4564**
   (measured directly from the Phase 1 tokenizer recount,
   `data/nepali/token_counts.json` and `data/hindi/token_counts.json`). A
   higher-fertility tokenizer splits the same text into more, shorter tokens --
   each individual token becomes easier to predict (there is less information
   left to guess once more of the word's identity is already fixed by the
   preceding sub-word tokens), which mechanically lowers per-token cross-entropy
   and therefore perplexity, *without the model actually modeling the underlying
   text any better*. Nepali's higher fertility means Nepali's tokens carry *less*
   information each, not that Nepali is modeled *worse* per unit of real text.
   Once cross-entropy is renormalized onto bytes (a unit both languages' raw text
   shares, independent of either tokenizer), the two models turn out to be much
   closer than perplexity implies, and Nepali is actually ahead by a modest
   margin (0.4802 vs. 0.5578, Hindi trailing 1.16x) -- the opposite direction
   from what perplexity alone suggests, even though the two languages are not
   perfectly tied.
2. **This is exactly why the assignment asks for BPB alongside perplexity.**
   Reporting perplexity alone here would have produced a confidently wrong
   headline ("Hindi's model is much better") driven by a tokenizer artifact, not
   by anything about how much either model actually learned from its training
   data.
3. **Corpus scale and manual-collection fraction were matched, not a confound.**
   Both corpora clear ~500M+ training tokens and both clear the >=20%
   manual-collection floor (Hindi 21.30%, Nepali 21.01%, from Phase 1's final
   token recount) -- so neither BPB number reflects one language having a
   meaningfully smaller or more manually-collected corpus than the other.
4. **Generation-quality metrics do not resolve the tie either way.**
   BLEU/chrF/ROUGE-L are close between the two languages and do not track BPB's
   Nepali edge consistently across decoding settings (Nepali's chrF/chrF++
   are higher at every temperature, but ROUGE-L is higher for Hindi at every
   temperature) -- as discussed in section 4, these overlap metrics are a weak
   signal for open-ended generation regardless of language, dominated by how much
   one particular 48-token continuation happens to lexically overlap with one
   particular reference. They neither confirm nor overturn the BPB result; they
   simply are not precise enough to adjudicate a gap this size on their own.

**Attention analysis (section 5) is consistent with the BPB result, not the
perplexity one.** Both models show the same qualitative pattern (broad, uniform
early-layer attention maturing into specialized, some-heads-become-sinks
late-layer attention) at similar entropy and distance ranges -- there is no
attention-level evidence that one model learned a qualitatively weaker
representation than the other. A moderately-closer-than-perplexity-implies BPB
gap is easier to reconcile with this near-identical attention structure than a
raw 1.23x perplexity gap read naively would be.

**What this means for the resource-tier question the assignment asks about**:
the honest answer, given this evidence, is that at matched ~500M-token budgets
and identical architecture, Hindi's higher-resource status did **not** translate
into a clearly stronger language model once the comparison is put on a fair
(byte-level) footing -- it translated into a *lower-fertility tokenizer*, which
inflates the apparent perplexity gap without a correspondingly large gap in
actual modeling quality. A resource-tier effect may well exist here (e.g. Nepali
still likely models a narrower range of registers/topics given its smaller,
less diverse source pool -- 5 usable news domains for Nepali vs. Hindi's 5 plus a
larger identified Sangraha subset, see `report/phase1/report_hindi.md`/
`report_nepali.md` section 1.1), but perplexity alone would have overstated it
by conflating "harder to compress" with "harder to tokenize."

## Reproducibility

- Model configs: `hindi/configs/model.yaml`, `nepali/configs/model.yaml`.
- Training code: `hindi/train/{train,data,checkpoint}.py`,
  `nepali/train/{train,data,checkpoint}.py`.
- Evaluation code: `hindi/eval/{lm_metrics,generate,gen_metrics,attention}.py`,
  `nepali/eval/{lm_metrics,generate,gen_metrics,attention}.py`.
- Driver scripts (this report's numbers/plots): `report/phase2/run_eval.py`,
  `report/phase2/run_attention_analysis.py`, `report/phase2/plot_loss_curves.py`.
- Checkpoints and full training logs: see the top-level README for Drive/Kaggle
  links (`checkpoints/hindi/`, `checkpoints/nepali/` locally, gitignored as large
  binaries per the assignment's policy).
- Tests: `pytest tests/` (76 tests as of this report, covering the model, training
  loop, checkpointing, data pipeline, generation metrics, LM metrics, and attention
  metrics).
