"""Streamed ingest of the downloaded corpus portion from AI4Bharat Sangraha.

Two properties of this stage matter more than anything else in it.

**One language per corpus.** Sangraha is laid out as ``<subset>/<lang_code>``. Loading
it with ``data_dir="verified"`` -- omitting the language code -- streams all 22
languages interleaved, which would build one mixed multilingual corpus for both models
and violate the assignment's rule against concatenating languages. Callers must pass a
fully qualified directory such as ``verified/hin`` or ``verified/nep``.

**Streaming, never downloading.** ``verified/hin`` alone is roughly 12.6B tokens. A
non-streaming ``load_dataset`` would materialise the whole subset into the Hugging Face
cache and exhaust the disk long before the target is reached. With
``streaming=True`` documents arrive lazily and are written straight to shards, so peak
disk is the size of what we actually keep.

The ``synthetic`` subset is deliberately not used: Sangraha describes it as WikiMedia
English machine-translated into Indic languages and further romanised, which is
translationese and partly Latin-script -- unsuitable for a monolingual Devanagari model
and damaging to the tokenizer's vocabulary.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from datasets import load_dataset

from .sources import DOWNLOADED, Document, ShardWriter

#: Progress is checkpointed this often so an interrupted ingest can resume.
CHECKPOINT_EVERY = 20_000

#: Stop cleanly once free disk drops below this, rather than letting a shard write
#: fail mid-write with ENOSPC and risk a truncated/corrupted shard (as happened to an
#: unrelated split run on this same machine). Mirrors scrape.py's CrawlState.check_disk.
MIN_FREE_BYTES = 800 * 1024 * 1024


def _progress_path(out_dir: Path) -> Path:
    """Return the path of the resume checkpoint for an ingest directory."""
    return Path(out_dir).parent / "public_progress.json"


def _load_progress(out_dir: Path) -> tuple[int, int]:
    """Read ``(documents_consumed, bytes_written)`` from the checkpoint, or zeros."""
    path = _progress_path(out_dir)
    if not path.exists():
        return 0, 0
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
        return int(state["consumed"]), int(state["bytes"])
    except (json.JSONDecodeError, KeyError, ValueError):
        return 0, 0


def _save_progress(out_dir: Path, consumed: int, written: int) -> None:
    """Atomically checkpoint ingest progress so a crash cannot corrupt it."""
    path = _progress_path(out_dir)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps({"consumed": consumed, "bytes": written}), encoding="utf-8"
    )
    tmp.replace(path)


def ingest_sangraha(
    lang: str,
    data_dir: str,
    out_dir: Path,
    target_bytes: int,
    dataset_name: str = "ai4bharat/sangraha",
) -> int:
    """Stream one Sangraha language subset into JSONL shards.

    Resumable: the number of source documents already consumed is checkpointed, and a
    restart skips that many before writing again, so shards are never duplicated.

    Args:
        lang: Project language name, used only for log output.
        data_dir: Fully qualified Sangraha directory, e.g. ``verified/hin``. Must
            include the language code -- see the module docstring.
        out_dir: Destination shard directory.
        target_bytes: Stop once this many UTF-8 bytes of text have been written.
        dataset_name: Hugging Face dataset id.

    Returns:
        Total bytes written across this and any previous runs.

    Raises:
        ValueError: If ``data_dir`` names a subset without a language code, which
            would silently mix all languages together.
    """
    if "/" not in data_dir.strip("/"):
        raise ValueError(
            f"data_dir={data_dir!r} has no language code. Streaming a bare subset "
            "mixes all 22 Sangraha languages into one corpus. Use e.g. 'verified/hin'."
        )

    out_dir = Path(out_dir)
    consumed, written = _load_progress(out_dir)
    if written >= target_bytes:
        print(f"[{lang}] public ingest already complete ({written / 1e6:.0f} MB)")
        return written

    print(
        f"[{lang}] streaming {dataset_name}:{data_dir} "
        f"(target {target_bytes / 1e6:.0f} MB, resuming from doc {consumed:,})",
        flush=True,
    )
    dataset = load_dataset(
        dataset_name, data_dir=data_dir, split="train", streaming=True
    )
    if consumed:
        dataset = dataset.skip(consumed)

    with ShardWriter(out_dir) as writer:
        for row in dataset:
            text = row.get("text") or ""
            consumed += 1
            if isinstance(text, str) and text.strip():
                doc = Document.create(
                    text=text, source=dataset_name, collection_method=DOWNLOADED
                )
                writer.write(doc)
                written += doc.n_bytes

            if consumed % CHECKPOINT_EVERY == 0:
                writer.flush()
                _save_progress(out_dir, consumed, written)
                print(
                    f"[{lang}] {consumed:,} docs read, {written / 1e6:.0f} MB written "
                    f"({100 * written / target_bytes:.1f}% of target)",
                    flush=True,
                )
            if written >= target_bytes:
                break

            if consumed % CHECKPOINT_EVERY == 0:
                free = shutil.disk_usage(out_dir).free
                if free < MIN_FREE_BYTES:
                    writer.flush()
                    _save_progress(out_dir, consumed, written)
                    print(
                        f"[{lang}] free disk {free / 1e6:.0f} MB below "
                        f"{MIN_FREE_BYTES / 1e6:.0f} MB threshold; pausing. "
                        "Free space and re-run to resume from this checkpoint.",
                        flush=True,
                    )
                    return written

        writer.flush()
        _save_progress(out_dir, consumed, written)

    print(f"[{lang}] public ingest wrote {written / 1e6:.0f} MB", flush=True)
    return written
