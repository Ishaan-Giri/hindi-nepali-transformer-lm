"""Wikipedia ingest for the manually-collected portion of each corpus.

The news crawl in :mod:`.scrape` fetches raw HTML and strips boilerplate itself with
trafilatura. Wikipedia's MediaWiki API exposes ``prop=extracts``, which returns an
article's body already reduced to plain text server-side (no infoboxes, tables,
references, or markup) -- no HTML parsing needed on our end, and no per-site politeness
negotiation (one API, one documented rate policy). Verified empirically against the
live API: batching multiple titles into one ``prop=extracts`` request does *not* return
them all at once -- it extracts one article per request regardless of how many titles
are passed, needing an ``excontinue`` loop for the rest. So the actual speedup here
comes from concurrency (several single-article requests in flight at once, each
independently paced) rather than from batching, together with skipping HTML rendering.

This still counts toward the assignment's manual-collection bucket rather than the
downloaded one: we write our own pagination, filtering, and cleaning against the raw
API, the same way :mod:`.scrape` does against raw HTML -- unlike :mod:`.public`, which
streams an already-packaged, pre-cleaned Hugging Face dataset (Sangraha) verbatim.

Only the native-language Wikipedia is used (``hi.wikipedia.org`` / ``ne.wikipedia.org``
via each site's own ``allpages`` index), never a cross-lingual or machine-translated
dump, so every article here was authored or edited directly in that language's
Wikipedia.

Resume works the same as :mod:`.scrape`: :class:`~.scrape.CrawlState` tracks the byte
budget against both manual collectors' directories together (so it stops at the same
combined target the news crawl is filling toward) and each title's fetch is recorded
in the same ``done.txt`` used there, so a restart skips titles already fetched
regardless of which ``allpages`` batch produced them. The ``allpages`` pagination
cursor itself is checkpointed separately, since it is a single sequential stream
rather than a set of independently resumable URLs.

This writes to its own ``raw_manual_wikipedia`` directory, never the news crawl's
``raw_manual_news`` -- the two must not share a directory. Both collectors' own
:class:`~.sources.ShardWriter` picks its starting shard index once, from whatever is
on disk at that moment; if they wrote into the same directory while running
concurrently, one process sealing (gzip + delete) a shard the other still has an open
handle to would silently destroy whatever the other had written. This is not
theoretical: an earlier version of this pipeline did share a single ``raw_manual/``,
and every document this module collected for both languages was lost that way before
being caught, with each run's own progress counter still (wrongly) reporting success.
"""

from __future__ import annotations

import asyncio
import json
import re
import signal
from pathlib import Path

import httpx

from .scrape import DEFAULT_USER_AGENT, MIN_ARTICLE_CHARS, CrawlState
from .sources import MANUAL, Document, ShardWriter

#: Titles requested per allpages enumeration call. Enumeration alone is cheap (no
#: extraction cost), so this can be much larger than the extraction concurrency below.
ENUMERATE_BATCH = 500

#: Extraction requests in flight at once. Each fetches exactly one article (see module
#: docstring), so total throughput is roughly CONCURRENCY / (latency + REQUEST_DELAY).
#: Lowered from 5 to 2 after hitting a real HTTP 429 from Wikimedia while both Hindi
#: and Nepali ran simultaneously (combined ~40 req/s aggregate at the old delay).
#: Raised to 3 on 15 Aug once Nepali wikipedia finished (exhausted its entire
#: allpages list -- ne.wikipedia.org is small enough to fully enumerate), leaving only
#: one process hitting Wikimedia. Raised to 5 later the same day after 3 ran cleanly
#: for an extended stretch with no 429s -- back at the original pre-429 value, but now
#: with only one language process running instead of two, so aggregate load is still
#: below what triggered the original rate-limit. Re-lower if a 429 shows up again.
CONCURRENCY = 5

#: Seconds each worker sleeps between its own requests. Combined with CONCURRENCY and
#: running as two simultaneous per-language processes, keeps aggregate load
#: comfortably inside Wikimedia's API etiquette while still running well above the
#: news crawl's ~1 doc/s.
REQUEST_DELAY = 0.5

#: Failed requests are retried this many times (network errors, 429, 5xx) before that
#: request is abandoned -- the run continues past a single unlucky title.
MAX_RETRIES = 3

#: Collapse runs of blank lines the extracts API leaves around empty trailing
#: sections (e.g. a "See also" heading with nothing under it after filtering).
_BLANK_RUN = re.compile(r"\n{3,}")


def _progress_path(lang_dir: Path, api_lang_code: str) -> Path:
    """Return the checkpoint path for one language's allpages pagination cursor."""
    return lang_dir / f"wikipedia_progress_{api_lang_code}.json"


def _load_cursor(path: Path) -> str | None:
    """Read a saved ``apcontinue`` cursor, or None to start from the beginning."""
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("apcontinue")
    except (json.JSONDecodeError, KeyError):
        return None


def _save_cursor(path: Path, apcontinue: str) -> None:
    """Atomically checkpoint the pagination cursor so a restart resumes mid-stream."""
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"apcontinue": apcontinue}), encoding="utf-8")
    tmp.replace(path)


def _clean_extract(text: str) -> str:
    """Normalize whitespace left behind once reference/table markup is stripped."""
    return _BLANK_RUN.sub("\n\n", text).strip()


def _page_to_document(page: dict, source: str) -> Document | None:
    """Convert one API page object into a Document, or None if it should be dropped.

    Drops disambiguation pages (via the ``disambiguation`` pageprop) and anything
    left too short to be a real article after cleaning -- the same
    :data:`~.scrape.MIN_ARTICLE_CHARS` floor the news crawl uses.
    """
    if "disambiguation" in (page.get("pageprops") or {}):
        return None
    text = _clean_extract(page.get("extract") or "")
    if len(text) < MIN_ARTICLE_CHARS:
        return None
    title = page.get("title", "")
    url = f"https://{source}/wiki/{title.replace(' ', '_')}"
    return Document.create(text=text, source=source, collection_method=MANUAL, url=url)


async def _query_with_retries(
    client: httpx.AsyncClient, api_url: str, params: dict
) -> dict | None:
    """GET the MediaWiki API with retries, returning the parsed payload or None."""
    for attempt in range(MAX_RETRIES):
        try:
            response = await client.get(api_url, params=params)
        except httpx.HTTPError:
            await asyncio.sleep(2**attempt)
            continue
        if response.status_code == 200:
            try:
                return response.json()
            except json.JSONDecodeError:
                return None
        if response.status_code in (429, 503):
            await asyncio.sleep(2**attempt + 1)
            continue
        return None
    return None


def _allpages_params(apcontinue: str | None) -> dict:
    """Build one ``list=allpages`` title-enumeration request's query params."""
    params = {
        "action": "query",
        "format": "json",
        "formatversion": "2",
        "list": "allpages",
        "apnamespace": "0",
        "apfilterredir": "nonredirects",
        "aplimit": str(ENUMERATE_BATCH),
    }
    if apcontinue:
        params["apcontinue"] = apcontinue
    return params


def _extract_params(title: str) -> dict:
    """Build one single-article ``prop=extracts`` request's query params.

    One title per request: batching several titles into this call was tested against
    the live API and found to extract only one of them per response anyway (see module
    docstring), so requesting one directly is no less efficient and far simpler.
    """
    return {
        "action": "query",
        "format": "json",
        "formatversion": "2",
        "prop": "extracts|pageprops",
        "explaintext": "1",
        "exsectionformat": "plain",
        "ppprop": "disambiguation",
        "titles": title,
    }


async def run_wikipedia_ingest(
    lang: str, api_lang_code: str, data_root: Path, target_bytes: int
) -> CrawlState:
    """Ingest articles from one language's Wikipedia into ``raw_manual_wikipedia``.

    Runs one enumeration coroutine (walking ``list=allpages``) feeding a queue of
    titles, and :data:`CONCURRENCY` extraction workers draining it, so title discovery
    never blocks on extraction latency.

    Args:
        lang: Language directory name, ``hindi`` or ``nepali``.
        api_lang_code: Wikipedia subdomain code, e.g. ``hi`` or ``ne``.
        data_root: Root data directory; shards land in
            ``<data_root>/<lang>/raw_manual_wikipedia`` -- its own directory, never
            the news crawl's ``raw_manual_news`` (see module docstring for why).
        target_bytes: Stop once ``raw_manual_news`` + ``raw_manual_wikipedia``
            together hold this many UTF-8 bytes, counting every manual source, not
            just this one.

    Returns:
        The final :class:`~.scrape.CrawlState`, carrying document and byte counts.
    """
    lang_dir = Path(data_root) / lang
    count_dirs = [lang_dir / "raw_manual_news", lang_dir / "raw_manual_wikipedia"]
    state = CrawlState(lang_dir, target_bytes, count_dirs=count_dirs)
    source = f"{api_lang_code}.wikipedia.org"
    api_url = f"https://{source}/w/api.php"
    progress_path = _progress_path(lang_dir, api_lang_code)
    apcontinue = _load_cursor(progress_path)

    loop = asyncio.get_running_loop()

    def request_stop() -> None:
        """Ask the ingest loop to finish in-flight requests and exit cleanly."""
        print("\n[wikipedia] stop requested; finishing in-flight requests...", flush=True)
        state.stop = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, request_stop)

    writer = ShardWriter(lang_dir / "raw_manual_wikipedia")
    headers = {"User-Agent": DEFAULT_USER_AGENT}
    queue: asyncio.Queue[str | None] = asyncio.Queue()

    async def enumerate_titles(client: httpx.AsyncClient) -> None:
        """Walk ``list=allpages``, queuing not-yet-fetched titles for extraction."""
        nonlocal apcontinue
        try:
            while not state.budget_exhausted():
                payload = await _query_with_retries(
                    client, api_url, _allpages_params(apcontinue)
                )
                if payload is None:
                    print(
                        "[wikipedia] enumeration failed repeatedly; stopping",
                        flush=True,
                    )
                    return
                for page in payload.get("query", {}).get("allpages", []):
                    title = page.get("title", "")
                    if f"wikipedia:{source}:{title}" not in state.done:
                        await queue.put(title)
                cont = payload.get("continue")
                if not cont or "apcontinue" not in cont:
                    print(f"[{lang}] wikipedia: allpages exhausted", flush=True)
                    return
                apcontinue = cont["apcontinue"]
                _save_cursor(progress_path, apcontinue)
        finally:
            for _ in range(CONCURRENCY):
                await queue.put(None)

    async def worker(client: httpx.AsyncClient) -> None:
        """Pull titles off the queue and extract+record each one."""
        while True:
            title = await queue.get()
            if title is None or state.budget_exhausted():
                queue.task_done()
                return
            payload = await _query_with_retries(client, api_url, _extract_params(title))
            doc = None
            if payload is not None:
                pages = payload.get("query", {}).get("pages", [])
                if pages:
                    doc = _page_to_document(pages[0], source)
            await state.record(writer, f"wikipedia:{source}:{title}", doc)
            queue.task_done()
            await asyncio.sleep(REQUEST_DELAY)

    print(
        f"[{lang}] wikipedia ({source}) resuming from cursor {apcontinue!r}",
        flush=True,
    )
    try:
        async with httpx.AsyncClient(headers=headers, timeout=30.0) as client:
            await asyncio.gather(
                enumerate_titles(client),
                *(worker(client) for _ in range(CONCURRENCY)),
            )
    finally:
        writer.seal()
        state.close()
    return state
