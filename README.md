[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/Q6gOCxoh)

# Monolingual Transformer LMs: Hindi + Nepali

**Final consolidated report (all three phases + bonus, <=10 pages, required by the
instructor in addition to the per-phase reports below):**
[`report/final/main.pdf`](report/final/main.pdf).

Two independent decoder-only Transformer LMs built from scratch, per the LMA
Individual Project spec:

| | Language | Tier | Training tokens (exact) | Total tokens (train+val+test) | Manual |
| --- | --- | --- | --- | --- | --- |
| **Model H** | Hindi | Higher-resource | 588,160,507 | 599,995,906 | 21.30% |
| **Model L** | Nepali | Lower-resource (allowed list) | 584,356,771 | 596,443,979 | 21.01% |

Both corpora exceed the assignment's ~500M training-token target and clear the
>=20% manual-collection floor (measured on training tokens, per the assignment's own
definition). No data, tokenizer, vocabulary, or weights are shared between the two
models. Each language's pipeline lives in its own top-level directory (`hindi/`,
`nepali/`) plus the shared collection code in `data_collection/`.

Full per-language statistics, cleaning funnel, tokenizer justification, and figures
are in [`report/phase1/report_hindi.md`](report/phase1/report_hindi.md) and
[`report/phase1/report_nepali.md`](report/phase1/report_nepali.md).

## Repository layout

```
README.md                     # this file
data_collection/               # shared data collection pipeline (both languages)
  collect.py                   #   CLI: scrape / public / clean / split / stats stages
  sources_hindi.yaml           #   Hindi manual-crawl domain config + target tokens
  sources_nepali.yaml          #   Nepali manual-crawl domain config + target tokens
  common/                      #   scrape, clean, split, stats, plots, report, sources
build_phase1.py                # end-to-end Phase 1 build: clean -> split -> tokenizer
                                #   sweep -> recount -> figures -> report
tokenizer/                     # SentencePiece training, vocab sweep, token recount
tests/                         # unit tests (Unicode normalization, filters)
hindi/                         # Hindi-specific artifacts
  tokenizer/                   #   hindi_tokenizer.model / .vocab (committed)
  data/splits.json             #   split manifest (committed; shards are not)
  model/ train/ eval/ configs/ #   Phase 2/3 scaffolding
nepali/                        # mirror of hindi/, for Nepali
report/phase1/                 # report_hindi.md, report_nepali.md, plots/*.png
data/                          # NOT committed (.gitignore) -- raw/clean/split shards,
                                #   HF streaming cache. See Drive links below.
logs/                          # NOT committed -- crawl and ingest logs
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

All commands below are run from this directory (the repository root) so that the
default `data/` and `report/` paths resolve correctly.

## Language selection

- **Model H (Hindi):** chosen as the higher-resource language for its abundance of
  public web text (large Sangraha subset, five crawlable news outlets, a fully
  enumerable Hindi Wikipedia) and Devanagari script, which lets both models share
  cleaning/script-filter logic while remaining fully independent corpora.
- **Model L (Nepali):** chosen from the assignment's allowed lower-resource list.
  Also Devanagari, with fewer usable public sources -- several major Nepali outlets
  (Onlinekhabar, Ekantipur, Ratopati, Setopati, Baahrakhari, Saptahik) expose no
  usable XML article sitemap and were excluded rather than crawled blindly (see
  `data_collection/sources_nepali.yaml` for the per-domain probing notes).

## Phase 1 reproduction steps

Each language has its own manual (scraped) and downloaded (public) corpus, combined
and cleaned into one pipeline.

**1. Collect the manual portion** (sitemap-driven news crawl + Wikipedia,
>=20% of final tokens). Resumable: safe to interrupt (`Ctrl-C`) and re-run.

```bash
python -m data_collection.collect --lang hindi  --stage scrape
python -m data_collection.collect --lang nepali --stage scrape
python -m data_collection.collect --lang hindi  --stage wikipedia
python -m data_collection.collect --lang nepali --stage wikipedia
```

**2. Collect the downloaded portion** (AI4Bharat Sangraha, streamed, never fully
materialized to disk):

```bash
python -m data_collection.collect --lang hindi  --stage public
python -m data_collection.collect --lang nepali --stage public
```

**3. Run the full build** -- cleans all raw sources, deduplicates, splits
train/val/test, sweeps tokenizer vocabulary sizes, trains the final tokenizer, recounts
real token totals, renders figures, and writes the per-language Markdown report:

```bash
python build_phase1.py --langs hindi nepali
```

Individual stages can be skipped to avoid repeating expensive steps (e.g. the
tokenizer sweep) after a small downstream change:

```bash
python build_phase1.py --langs hindi nepali --skip clean tokenizer
```

The same stages are also runnable independently via `data_collection/collect.py
--stage clean|split|stats`, `tokenizer/sweep.py`, `tokenizer/train_tokenizer.py`, and
`tokenizer/count_tokens.py`, for finer-grained control.

**A note on machine sizing:** SentencePiece's Unigram trainer preprocesses its entire
input file before any `input_sentence_size` subsampling takes effect, so on a
memory-constrained machine (this project was built on a 13GB laptop) training directly
against the full ~10M-sentence export can be killed by the OOM killer regardless of
thread count. If that happens, pre-truncate the plain-text export to a shuffled
~3M-line sample before training (`shuf -n 3000000 data/<lang>/text/train.txt`) and
point `train_tokenizer.py` at that file instead -- this is what both final tokenizers
in this repo were actually trained on, and it reproduces materially the same
vocabulary quality as a larger sample at a fraction of the memory.

**Outputs:**

| Path | Contents |
| --- | --- |
| `<lang>/tokenizer/<lang>_tokenizer.{model,vocab}` | Final SentencePiece tokenizer (committed) |
| `<lang>/data/splits.json` | Train/val/test split manifest (committed) |
| `report/phase1/report_<lang>.md` | Corpus stats, cleaning funnel, splits, tokenizer report |
| `report/phase1/plots/*.png` | Filter funnel, fertility sweep, Zipf plot, source/method breakdown, etc. |
| `data/<lang>/` | Raw, cleaned and split corpus shards -- **not committed**, see Drive links below |

## Data sources

- **Manual (own collection, >=20% of training tokens):** a sitemap-driven async
  crawler (`data_collection/common/scrape.py`) that discovers article URLs from each
  outlet's XML sitemap or date-partitioned archive and extracts article bodies with
  `trafilatura`, plus a dedicated Wikipedia ingest (`data_collection/common/wikipedia.py`)
  that walks each language's full `allpages` list. Domains and per-domain settings are
  in `sources_hindi.yaml` / `sources_nepali.yaml`, including notes on domains that were
  probed and excluded (no usable sitemap, or a template-level extraction failure).
  - Hindi: jansatta.com, jagran.com, prabhatkhabar.com, patrika.com,
    asianetnews.com, hi.wikipedia.org
  - Nepali: khabarhub.com, nepalpress.com, dcnepal.com, karobardaily.com,
    annapurnapost.com, ne.wikipedia.org
  - Crawls honour `robots.txt` and `Crawl-delay`, identify themselves with a contact
    User-Agent, and are resumable via per-stage progress checkpoints under `data/<lang>/`.
- **Downloaded:** [AI4Bharat Sangraha](https://huggingface.co/datasets/ai4bharat/sangraha),
  `verified/hin` and `verified/nep` subsets only (never the `synthetic` subset, which
  is machine-translated/romanised text unsuitable for a monolingual Devanagari model),
  streamed rather than downloaded in full so disk use is bounded by what is kept.

Every document (manual or downloaded) is stored with its collection method, so the
required manual-vs-downloaded token table is reproducible directly from the corpus
(`report/phase1/report_<lang>.md`, section 2).

## Cleaning and corpus independence

Both corpora go through the same eight-stage pipeline (`data_collection/common/clean.py`):
NFC normalization, control-character/zero-width cleanup, a 200-character minimum length
filter, a script filter (>=70% Devanagari letters, <=15% Latin letters), a repetition
filter (drops templated boilerplate the script filter can't see), exact SHA-256
deduplication on the cleaned text, and finally MinHash/LSH near-duplicate deduplication
(catches wire-service reprints and near-identical entries that exact hashing misses).
See `report/phase1/report_<lang>.md` section 1.2 for the full per-stage funnel and the
reasoning behind each stage.

Corpus independence is not assumed from the sources differing -- it is measured. Every
cleaned document's hash is collected per language and the two sets are intersected;
`report/phase1/corpus_independence.json` and section 5 of each report confirm **0
documents shared** between Hindi and Nepali.

## Tokenizer

Both languages use an independently trained SentencePiece Unigram tokenizer (not BPE
-- see `report/phase1/report_<lang>.md` section 4.1 for the morphology-driven
rationale), with vocabulary size chosen from a fertility/UNK-rate sweep over held-out
validation text (`tokenizer/sweep.py`; results land in `data/<lang>/tokenizer_sweep/
sweep_results.json` when the sweep is (re-)run -- that directory is disposable scratch
like the rest of `data/`, not committed, so the sweep numbers that matter are the ones
already recorded in `report/phase1/report_<lang>.md` section 4.2):

| | Hindi | Nepali |
| --- | --- | --- |
| Chosen vocabulary size | 8,000 | 8,000 |
| Fertility (val) | 1.453 | 1.564 |
| Vocabulary coverage (50k-doc sample) | 97.86% | 98.53% |
| UNK rate (no-byte-fallback diagnostic, vocab 32,000 control) | 0.08% | 0.17% |

No tokenizer, vocabulary, or weights are shared between the two models -- the matching
vocabulary size is a deliberate choice (8,000 for both languages), not shared training.
Neither language's sweep-knee rule would pick 8,000 on fertility grounds alone: Hindi's
knee sits at 24,000 and Nepali's at 48,000 (see `report/phase1/report_<lang>.md`
section 4.2 for both curves). 8,000 is a hard override applied on top of that evidence,
trading a real fertility cost (Hindi +10.3%, Nepali +23.8% vs. each language's own
knee) for a much smaller embedding matrix (4.10M parameters at d_model 512, vs.
12.29M-24.58M at the sweep-recommended sizes) within the ~25M-parameter Phase 2 budget
-- the smaller matrix leaves substantially more of that budget for the transformer body
itself. This override is not a manual, undocumented deviation from the pipeline: it is
encoded in `build_phase1.py`'s `VOCAB_OVERRIDE` mapping, so re-running
`python build_phase1.py --langs hindi nepali` reproduces the committed 8k tokenizers
for both languages rather than either sweep's unmodified recommendation.

## Google Drive links

Raw and cleaned corpus shards are excluded from git (`/data/` in `.gitignore`) per the
assignment's large-artifact policy.
**Drive folder (contains both languages' data):**
https://drive.google.com/drive/u/0/folders/1cjUKE9tFkX_eVUtjJ51smA7TV9zq6yul

Approximate sizes, for reference, to sanity-check the upload is complete:

| Language | Raw manual (news + Wikipedia) | Raw public (Sangraha) | Cleaned | Split (train/val/test) |
| --- | --- | --- | --- | --- |
| Hindi | ~386 MB | ~1.3 GB | ~1.2 GB | ~1.2 GB |
| Nepali | ~323 MB | ~1.3 GB | ~1.4 GB | ~1.4 GB |

The folder contains, per language: `raw_manual_news/`, `raw_manual_wikipedia/`,
`raw_public/`, `clean/`, and `splits/` (the `train/`, `val/`, `test/` shard
subdirectories). Link-sharing is set to "anyone with the link can view" so TAs do
not need to request access.

## Phase 2: pretrained checkpoints

Both models' final pretrained checkpoints (`checkpoints/hindi/`, `checkpoints/nepali/`
-- gitignored, per the assignment's large-artifact policy) are on Google Drive:

**Drive folder (contains both languages' pretrained AND finetuned checkpoints,
under `<lang>/pretrained/` and `<lang>/finetuned/`):**
https://drive.google.com/drive/u/0/folders/1kfyvyEYMEHNsSmdPqN4XQWDzZ9FkpHM8

| Language | Checkpoint | Step | Params | Contents |
| --- | --- | --- | --- | --- |
| Hindi (Model H) | `hindi/pretrained/step_7629.pt` | 7,629 | 25,379,840 | model weights, optimizer state, scheduler state, step, config, RNG state |
| Nepali (Model L) | `nepali/pretrained/step_7629.pt` | 7,629 | 25,379,840 | model weights, optimizer state, scheduler state, step, config, RNG state |

Each language's `train_log.jsonl` (full per-step training/validation
loss history) is included alongside its checkpoint in the same Drive folder. Both
checkpoints were trained independently on Kaggle T4 GPUs (one notebook per language,
never sharing a GPU or training process) and are resumable via
`hindi/train/checkpoint.py` / `nepali/train/checkpoint.py` -- see
`report/phase2/report_phase2.md` section 2 for the full pretraining setup and loss
curves.

## Phase 3: reasoning finetuning

Full write-up with results, attention analysis and the four required questions:
`report/phase3/report_phase3.md`. The consolidated final report covering all three
phases plus the bonus ablation is `report/final/main.pdf` (linked at the top of this
README).

### Finetuned checkpoints

Both models' finetuned checkpoints (`checkpoints_finetuned/hindi/`,
`checkpoints_finetuned/nepali/` -- gitignored, per the assignment's large-artifact
policy) are on Google Drive, in the same folder as the Phase 2 pretrained checkpoints
above, under `<lang>/finetuned/`:

**Drive folder (contains both languages' pretrained AND finetuned checkpoints,
under `<lang>/pretrained/` and `<lang>/finetuned/`):**
https://drive.google.com/drive/u/0/folders/1kfyvyEYMEHNsSmdPqN4XQWDzZ9FkpHM8

| Language | Checkpoint | Step | Params | Contents |
| --- | --- | --- | --- | --- |
| Hindi (Model H) | `hindi/finetuned/step_940.pt` | 940 | 25,379,840 | model weights, optimizer state, scheduler state, step, config |
| Nepali (Model L) | `nepali/finetuned/step_940.pt` | 940 | 25,379,840 | model weights, optimizer state, scheduler state, step, config |

Each language's `finetune_log.jsonl` (per-step training loss
and per-epoch validation loss) is included alongside its checkpoint in the same folder.
The format is identical to pretraining's and is resumable via the same
`<lang>/train/checkpoint.py` -- finetuning reuses that module unchanged rather than
introducing a second checkpoint mechanism.

### Reproduction steps

Deterministic given the same seed; no step requires re-running Phase 1 or Phase 2.

**1. Regenerate the synthetic reasoning datasets** (seed 0, ~10 seconds, CPU):

```bash
python build_phase3_data.py
```

Writes `<lang>/data/reasoning/{train,val,test}.jsonl` (6,000 / 1,000 / 1,200 examples per
language) and `report/phase3/dataset_stats_<lang>.json`. The datasets are also committed,
so this step only needs running to verify reproducibility -- it regenerates them
byte-identically. Leakage assertions (zero prompt overlap between splits; the
`chained_relation` pattern absent from train and val) run automatically and fail the build
if violated.

**2. Finetune each model from its own Phase 2 checkpoint** (GPU; ~5 min/language on a
Kaggle T4). Requires `checkpoints/<lang>/step_7629.pt` from Phase 2 -- download from the
Drive folder above if not present locally, since checkpoints are gitignored:

```bash
python hindi/finetune/train.py \
    --config hindi/configs/model.yaml \
    --tokenizer hindi/tokenizer/hindi_tokenizer.model \
    --pretrained-checkpoint checkpoints/hindi/step_7629.pt \
    --train-data hindi/data/reasoning/train.jsonl \
    --val-data hindi/data/reasoning/val.jsonl \
    --train-size 6000 \
    --checkpoint-dir checkpoints_finetuned/hindi \
    --max-len 64 --batch-size 32 \
    --epochs 5 --peak-lr 5e-5 --warmup-steps 50 --save-every-epochs 1
```

Same command for Nepali with `nepali` substituted throughout. The tokenizer and vocabulary
stay frozen (the Phase 1 8,000-piece model, never retrained), and the run aborts if
`--config` does not match the pretrained checkpoint's architecture exactly.

**3. Evaluate** (GPU recommended; CPU works):

```bash
python report/phase3/run_reasoning_eval.py --langs hindi nepali \
    --pretrained-checkpoint-root checkpoints \
    --finetuned-checkpoint-root checkpoints_finetuned \
    --out-dir report/phase3

python report/phase3/run_attention_comparison.py --langs hindi nepali \
    --pretrained-checkpoint-root checkpoints \
    --finetuned-checkpoint-root checkpoints_finetuned \
    --out-dir report/phase3
```

The first writes `report/phase3/reasoning_results_<lang>.json` (per-task pretrained and
finetuned exact-match accuracy, per-task chance baselines, and qualitative
success/failure examples). The second reuses the Phase 2 attention toolkit unchanged and
writes `report/phase3/attention_comparison_<lang>.json` plus pretrained-vs-finetuned
heatmaps for an early and a late layer into `report/phase3/plots/`.

## Tests

```bash
pytest tests/
```

Covers Unicode normalization edge cases specific to Devanagari (nukta composition,
meaningful vs. stray zero-width joiners) and the document quality filters.

