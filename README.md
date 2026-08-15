[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/Q6gOCxoh)

# Monolingual Transformer LMs: Hindi + Nepali

Two independent decoder-only Transformer LMs built from scratch, per the LMA
Individual Project spec:

| | Language | Tier | Corpus |
| --- | --- | --- | --- |
| **Model H** | Hindi | Higher-resource | Own dataset, target ~500M tokens, >=20% manual |
| **Model L** | Nepali | Lower-resource (allowed list) | Own dataset, target ~500M tokens, >=20% manual |

No data, tokenizer, vocabulary, or weights are shared between the two models. Each
language's pipeline lives in its own top-level directory (`hindi/`, `nepali/`) plus the
shared collection code in `data_collection/`.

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
report/phase1/                 # stats_hindi.md, stats_nepali.md, plots/*.png
data/                          # NOT committed (.gitignore) -- raw/clean/split shards,
                                #   crawl state (done.txt, urls/), HF streaming cache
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
  public web text (large Sangraha subset, many news outlets with crawlable sitemaps)
  and Devanagari script, which lets both models share cleaning/script-filter logic
  while remaining fully independent corpora.
- **Model L (Nepali):** chosen from the assignment's allowed lower-resource list.
  Also Devanagari, with fewer usable public sources -- most major Nepali outlets
  (Onlinekhabar, Ekantipur, Ratopati, Setopati) expose no usable XML sitemap and were
  excluded rather than crawled blindly (see `data_collection/sources_nepali.yaml`).

## Phase 1 reproduction steps

Each language has its own manual (scraped) and downloaded (public) corpus, combined
and cleaned into one pipeline.

**1. Collect the manual portion** (sitemap-driven news crawl, >=20% of final tokens).
Resumable: safe to interrupt (`Ctrl-C`) and re-run; it picks up from `data/<lang>/done.txt`.

```bash
python -m data_collection.collect --lang hindi  --stage scrape
python -m data_collection.collect --lang nepali --stage scrape
```

**2. Collect the downloaded portion** (AI4Bharat Sangraha, streamed, never fully
materialized to disk):

```bash
python -m data_collection.collect --lang hindi  --stage public
python -m data_collection.collect --lang nepali --stage public
```

**3. Run the full build** -- cleans both raw sources, deduplicates, splits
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

**Outputs:**

| Path | Contents |
| --- | --- |
| `<lang>/tokenizer/<lang>_tokenizer.{model,vocab}` | Final SentencePiece tokenizer (committed) |
| `<lang>/data/splits.json` | Train/val/test split manifest (committed) |
| `report/phase1/stats_<lang>.md` | Corpus stats, cleaning funnel, splits, tokenizer report |
| `report/phase1/plots/*.png` | Filter funnel, fertility sweep, Zipf plot, source/method breakdown, etc. |
| `data/<lang>/` | Raw, cleaned and split corpus shards -- **not committed**, see Drive links below |

## Data sources

- **Manual (own collection, >=20% of training tokens):** a sitemap-driven async
  crawler (`data_collection/common/scrape.py`) that discovers article URLs from each
  outlet's XML sitemap or date-partitioned archive and extracts article bodies with
  `trafilatura`. Domains and per-domain settings are in `sources_hindi.yaml` /
  `sources_nepali.yaml`, including notes on domains that were probed and excluded
  (no usable sitemap, or a template-level extraction failure).
  - Hindi: jansatta.com, jagran.com, prabhatkhabar.com
  - Nepali: annapurnapost.com, khabarhub.com
  - Crawls honour `robots.txt` and `Crawl-delay`, identify themselves with a contact
    User-Agent, and resume from `data/<lang>/done.txt` after any interruption.
- **Downloaded:** [AI4Bharat Sangraha](https://huggingface.co/datasets/ai4bharat/sangraha),
  `verified/hin` and `verified/nep` subsets only (never the `synthetic` subset, which
  is machine-translated/romanised text unsuitable for a monolingual Devanagari model),
  streamed rather than downloaded in full so disk use is bounded by what is kept.

Every document (manual or downloaded) is stored with its collection method, so the
required manual-vs-downloaded token table is reproducible directly from the corpus
(`report/phase1/stats_<lang>.md`, section 2).

## Status

Corpus collection is **in progress** as of 14 Aug 2026. The manual crawl and public
ingest run independently per language and can be monitored live:

```bash
tail -f logs/crawl_hindi.log logs/crawl_nepali.log
```

`build_phase1.py` has not yet been run to completion for either language, so
`report/phase1/` is not yet populated. Final corpus statistics, tokenizer choice, and
all figures will be committed once collection finishes and the build is run for both
languages, ahead of the Phase 1 deadline (19 Aug 2026).

## Google Drive links

Raw and cleaned corpus shards are excluded from git (`/data/` in `.gitignore`) per the
assignment's large-artifact policy. Tokenizer `.model`/`.vocab` files are small enough
to commit directly and are checked in under `<lang>/tokenizer/`.

- Hindi corpus (manual + downloaded, cleaned, split): _TODO -- add Drive link_
- Nepali corpus (manual + downloaded, cleaned, split): _TODO -- add Drive link_

(Permissions: set to "anyone with the link can view" so TAs do not need to request
access.)

## Tests

```bash
pytest tests/
```

Covers Unicode normalization edge cases specific to Devanagari (nukta composition,
meaningful vs. stray zero-width joiners) and the document quality filters.

## Assignment reference

- Course: Language Models and Agents, Monsoon 2026
- GitHub Classroom: https://classroom.github.com/a/Q6gOCxoh
- Doubts: https://hackmd.io/@CL3410/ryyiOBUIGe
