"""Sitemap-driven news crawler for the manually-collected portion of each corpus.

The assignment requires at least 20% of final training tokens to come from manual
collection. Reaching ~100M tokens per language means fetching on the order of 10^5
article pages, which only works if we enumerate *article* URLs rather than paging
through category listings -- listing pages serve short teasers that repeat heavily
across pages, so they yield a small fraction of their apparent volume.

Each domain runs one task that *interleaves* discovery and fetching:

1. robots.txt -> declared sitemaps (or ``/sitemap.xml``, or a date-partitioned
   archive) -> recursively expand sitemap indexes.
2. As each sitemap is read, its article URLs are appended to the domain's
   ``urls/<domain>.txt`` and immediately fetched, extracted with trafilatura, and
   written as :class:`~.sources.Document` records.

Interleaving matters for wall-clock. Enumerating a domain first and fetching second
means nothing is collected until discovery finishes, and sitemap responses are slow
enough (0.3-5.6s each, measured) that a domain with a thousand nested sitemaps stalls
for the better part of an hour. Running one task per domain also stops a slow site
from blocking the others.

Politeness: one request per second per domain by default, covering sitemap and article
requests alike, with ``robots.txt`` honoured including any longer declared
``Crawl-delay``, and a User-Agent carrying a contact address. The interval is measured
between request *starts* (see :class:`Pacer`), so slow sites are polled at the intended
rate rather than being penalised twice for their latency.

Resume: ``done.txt`` holds one fetched URL per line and is appended to only *after*
the document has been flushed to disk. A crash can therefore cause a refetch, never a
silently dropped document. A ``urls/<domain>.complete`` marker records that a domain
was fully enumerated, so later runs skip straight to fetching.
"""

from __future__ import annotations

import asyncio
import gzip
import re
import shutil
import signal
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import AsyncIterator
from urllib.parse import urljoin
from urllib.robotparser import RobotFileParser

import httpx
import trafilatura
from lxml import etree

from .sources import MANUAL, Document, ShardWriter, read_documents

#: Identifies the crawler and gives site owners a way to reach us.
DEFAULT_USER_AGENT = (
    "LMA-Course-Crawler/1.0 (academic monolingual corpus collection; "
    "contact: ishaangiri9786@gmail.com)"
)

#: Minimum seconds between requests to the same domain.
DEFAULT_CRAWL_DELAY = 1.0

#: Discard extracted bodies shorter than this; they are navigation chrome, not articles.
MIN_ARTICLE_CHARS = 200



@dataclass
class DomainSpec:
    """Crawl configuration for one news domain, loaded from ``sources_<lang>.yaml``.

    Attributes:
        name: Domain host, e.g. ``onlinekhabar.com``. Also the ``source`` recorded
            on every Document from this site.
        base_url: Site root used to resolve robots.txt and relative sitemap links.
        sitemaps: Explicit sitemap URLs. When empty, robots.txt and then
            ``/sitemap.xml`` are consulted.
        date_sitemap: Optional ``str.format`` template with ``{yyyy}``, ``{mm}`` and
            ``{dd}`` placeholders, expanded over ``[date_start, date_end]`` into one
            sitemap URL per day. Most news sites publish only a rolling 48-hour
            "news sitemap"; a date-partitioned archive is what gives access to years
            of back-content, and is the difference between a few thousand reachable
            articles and a few hundred thousand.
        date_start: Inclusive ``YYYY-MM-DD`` start of the date-archive range.
        date_end: Inclusive ``YYYY-MM-DD`` end of the date-archive range.
        url_pattern: Optional regex an article URL must match. Filters out tag and
            category pages that many news sitemaps include alongside articles.
        exclude_pattern: Optional regex that disqualifies an article URL if it
            matches. Unlike ``url_pattern`` (an allow-list), this is a bandwidth
            optimization for a known content genre that the clean-stage script-ratio
            filter would drop anyway (e.g. bilingual auto-generated widget pages) --
            skipping it here saves fetching pages that are discarded downstream
            regardless. The script-ratio filter in ``clean.py`` remains the
            authoritative correctness check; this only avoids wasted requests.
        sitemap_pattern: Optional regex a *nested* sitemap URL must match before we
            spend a request on it. Sites that publish separate post, tag, and author
            sitemaps can be narrowed to the post ones here.
        crawl_delay: Seconds between requests; raised to match robots.txt if that
            declares a longer delay.
        max_urls: Cap on URLs discovered from this domain, to keep any single
            outlet from dominating the corpus.
    """

    name: str
    base_url: str
    sitemaps: list[str] = field(default_factory=list)
    date_sitemap: str | None = None
    date_start: str | None = None
    date_end: str | None = None
    url_pattern: str | None = None
    exclude_pattern: str | None = None
    sitemap_pattern: str | None = None
    crawl_delay: float = DEFAULT_CRAWL_DELAY
    max_urls: int = 200_000

    def date_sitemap_urls(self) -> list[str]:
        """Expand ``date_sitemap`` into one sitemap URL per day, newest first.

        Newest-first ordering means an interrupted discovery pass still yields recent
        articles rather than only the oldest archive.

        Returns:
            One URL per day in the configured range, or an empty list if this domain
            has no date archive configured.
        """
        if not (self.date_sitemap and self.date_start and self.date_end):
            return []
        start = date.fromisoformat(self.date_start)
        end = date.fromisoformat(self.date_end)
        urls = []
        current = end
        while current >= start:
            urls.append(
                self.date_sitemap.format(
                    yyyy=f"{current.year:04d}",
                    mm=f"{current.month:02d}",
                    dd=f"{current.day:02d}",
                )
            )
            current -= timedelta(days=1)
        return urls


class CrawlState:
    """Tracks fetched URLs and the shared byte budget across concurrent domains.

    The byte budget is shared *across manual collectors*, not just within one: the
    news crawl (this module) and the Wikipedia ingest (:mod:`.wikipedia`) both fill
    the same manual-collection target and are meant to be run concurrently. Each
    collector must still write its shards to its own dedicated directory, though --
    see :data:`count_dirs` below -- two :class:`~.sources.ShardWriter` instances
    pointed at the same directory concurrently will race on shard-index allocation
    and silently destroy each other's data when one seals (gzips + deletes) a shard
    the other still has open. This was found the hard way: an earlier version had
    both collectors writing into a single shared ``raw_manual/``, and every document
    the Wikipedia ingest collected for both languages was silently lost this way.
    """

    def __init__(
        self,
        lang_dir: Path,
        target_bytes: int,
        count_dirs: list[Path] | None = None,
    ) -> None:
        """Load prior progress from ``done.txt`` so a restart resumes where it stopped.

        Args:
            lang_dir: Per-language data directory, e.g. ``data/nepali``. ``done.txt``
                lives here directly and is safely shared across collectors (it is
                append-only line-oriented text, not subject to the shard-index race).
            target_bytes: Stop crawling once this many UTF-8 bytes of article text
                have been collected, summed across every directory in ``count_dirs``.
            count_dirs: Directories to sum for seeding/tracking the byte budget --
                pass every manual collector's own shard directory (e.g. both
                ``raw_manual_news`` and ``raw_manual_wikipedia``) so the shared target
                is checked against the true combined total, not just this collector's
                own output. Defaults to ``[lang_dir / "raw_manual_news"]``.
        """
        self.lang_dir = Path(lang_dir)
        self.lang_dir.mkdir(parents=True, exist_ok=True)
        self.done_path = self.lang_dir / "done.txt"
        self.done: set[str] = set()
        if self.done_path.exists():
            self.done = {
                line.strip()
                for line in self.done_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            }
        self._done_handle = self.done_path.open("a", encoding="utf-8")
        self.target_bytes = target_bytes
        self.count_dirs = count_dirs or [self.lang_dir / "raw_manual_news"]
        # Seed from whatever this language has already collected across every manual
        # collector's directory, not just from done.txt: done.txt also contains URLs
        # whose documents were later purged (e.g. a dropped domain -- see
        # sources_*.yaml), so it overcounts. Without this, every restart forgets prior
        # sessions' bytes and re-crawls a fresh target_bytes on top of what exists.
        self.bytes_collected = sum(
            doc.n_bytes
            for count_dir in self.count_dirs
            for doc in read_documents(count_dir)
        )
        self.docs = 0
        self.stop = False
        self.disk_paused = False
        self.lock = asyncio.Lock()
        self._loop = asyncio.get_running_loop()
        self._last_report_time = self._loop.time()
        self._last_report_docs = 0
        self._last_report_bytes = 0

    def budget_exhausted(self) -> bool:
        """True once the byte target is met, a stop signal fires, or disk is low."""
        return self.stop or self.disk_paused or self.bytes_collected >= self.target_bytes

    def check_disk(self, min_free_bytes: int = 500 * 1024 * 1024) -> None:
        """Pause the crawl if free disk drops below ``min_free_bytes``.

        Checked from :meth:`record`, which already runs once per completed fetch, so
        this adds no extra polling loop or latency to the request path. A shard write
        that overruns free space raises ``OSError`` mid-write and can corrupt the
        shard; pausing here -- gracefully, via the same stop mechanism as SIGTERM --
        means the crawl exits cleanly, and re-running the same command picks up
        exactly where it left off, with no partial shard.
        """
        usage = shutil.disk_usage(self.lang_dir)
        if usage.free < min_free_bytes and not self.disk_paused:
            self.disk_paused = True
            print(
                f"\n[crawl] free disk {usage.free / 1e6:.0f} MB below "
                f"{min_free_bytes / 1e6:.0f} MB threshold; pausing. "
                "Free space and re-run to resume from done.txt.",
                flush=True,
            )

    def report_progress(self, min_interval: float = 30.0) -> None:
        """Print a rate-and-ETA heartbeat, throttled to at most once per interval.

        Fetching can run silent for hours otherwise: sitemap-walk progress only
        prints every 50 sitemaps, and a domain served entirely from the URL cache
        never walks a sitemap at all. This is what makes ``tail -f`` on a crawl log
        actually show something is happening.
        """
        now = self._loop.time()
        elapsed = now - self._last_report_time
        if elapsed < min_interval:
            return

        docs_delta = self.docs - self._last_report_docs
        bytes_delta = self.bytes_collected - self._last_report_bytes
        rate = docs_delta / elapsed if elapsed else 0.0
        remaining_bytes = max(0, self.target_bytes - self.bytes_collected)
        bytes_rate = bytes_delta / elapsed if elapsed else 0.0
        eta = f"{remaining_bytes / bytes_rate / 60:.0f} min" if bytes_rate > 0 else "unknown"

        print(
            f"[progress] {self.docs:,} docs, {self.bytes_collected / 1e6:.1f} MB "
            f"({100 * self.bytes_collected / self.target_bytes:.1f}% of target) -- "
            f"{rate:.1f} docs/s, ETA {eta}",
            flush=True,
        )
        self._last_report_time = now
        self._last_report_docs = self.docs
        self._last_report_bytes = self.bytes_collected

    async def record(self, writer: ShardWriter, url: str, doc: Document | None) -> None:
        """Persist a fetch result, writing the document before marking the URL done.

        The ordering matters: the document is flushed and fsynced first, and only then
        is the URL appended to ``done.txt``. Reversing this would let a crash between
        the two steps drop a document permanently while marking its URL complete.
        """
        async with self.lock:
            if doc is not None:
                writer.write(doc)
                writer.flush()
                self.bytes_collected += doc.n_bytes
                self.docs += 1
            self._done_handle.write(url + "\n")
            self._done_handle.flush()
            self.done.add(url)
            if self.docs % 200 == 0:  # shutil.disk_usage is cheap but not free
                self.check_disk()
            self.report_progress()

    def close(self) -> None:
        """Close the done-log handle."""
        self._done_handle.close()


async def _get(client: httpx.AsyncClient, url: str) -> httpx.Response | None:
    """GET a URL, returning None on any transport error or non-200 status."""
    try:
        response = await client.get(url, follow_redirects=True)
    except (httpx.HTTPError, UnicodeDecodeError):
        return None
    return response if response.status_code == 200 else None


class Pacer:
    """Enforces a minimum interval between the *starts* of successive requests.

    Sleeping for the full crawl delay after each response makes the true period
    ``latency + delay``, so a site answering in three seconds gets polled every four
    -- a quarter of the intended rate, with the slowest sites penalised hardest.
    Measuring from the previous request's start keeps the rate at exactly one request
    per ``delay`` regardless of latency, which is what ``Crawl-delay`` actually means.
    """

    def __init__(self, delay: float) -> None:
        """Create a pacer enforcing ``delay`` seconds between request starts."""
        self.delay = delay
        self._next_allowed = 0.0

    async def wait(self) -> None:
        """Sleep until the next request is allowed to start."""
        loop = asyncio.get_running_loop()
        now = loop.time()
        if now < self._next_allowed:
            await asyncio.sleep(self._next_allowed - now)
            now = loop.time()
        self._next_allowed = now + self.delay


def _local_name(tag: object) -> str:
    """Strip any XML namespace from a tag, e.g. ``{ns}loc`` -> ``loc``."""
    if not isinstance(tag, str):
        return ""  # comments and processing instructions carry non-str tags
    return tag.rsplit("}", 1)[-1]


def _parse_sitemap(content: bytes) -> tuple[list[str], list[str]]:
    """Split one sitemap document into nested sitemap URLs and page URLs.

    Handles both ``<sitemapindex>`` (which points at further sitemaps) and
    ``<urlset>`` (which lists pages), and transparently decompresses ``.xml.gz``.

    Matching is deliberately namespace-agnostic: real sitemaps in the wild declare
    the sitemap namespace inconsistently -- jagran.com, for instance, serves
    ``xmlns="https://www.sitemaps.org/schemas/sitemap/0.9"`` over HTTPS rather than
    the canonical HTTP form. Binding to one namespace URI silently parses such a
    document to zero URLs, so we classify each ``<loc>`` by its parent's local name
    instead.

    Returns:
        ``(sitemap_urls, page_urls)``; both are empty if the document does not parse.
    """
    if content[:2] == b"\x1f\x8b":
        try:
            content = gzip.decompress(content)
        except OSError:
            return [], []
    try:
        root = etree.fromstring(
            content, parser=etree.XMLParser(recover=True, huge_tree=True)
        )
    except etree.XMLSyntaxError:
        return [], []
    if root is None:
        return [], []

    sitemaps: list[str] = []
    pages: list[str] = []
    for element in root.iter():
        if _local_name(element.tag) != "loc" or not element.text:
            continue
        parent = element.getparent()
        bucket = sitemaps if _local_name(parent.tag) == "sitemap" else pages
        bucket.append(element.text.strip())

    return sitemaps, pages


async def discover_domain(
    client: httpx.AsyncClient,
    spec: DomainSpec,
    robots: RobotFileParser | None,
    cache_path: Path | None = None,
    stop: "CrawlState | None" = None,
    pacer: "Pacer | None" = None,
) -> AsyncIterator[list[str]]:
    """Yield batches of article URLs as each sitemap is walked.

    Yielding incrementally rather than returning one list at the end matters for
    wall-clock: sitemap responses can take several seconds each, so a domain with a
    thousand nested sitemaps takes the better part of an hour to enumerate fully. The
    caller can start fetching articles from the first batch instead of waiting.

    Expands nested sitemap indexes breadth-first, applying ``spec.url_pattern``,
    ``spec.sitemap_pattern`` and ``robots.txt`` rules, until ``spec.max_urls`` URLs
    have been produced.

    Args:
        client: Shared HTTP client.
        spec: Domain configuration.
        robots: Parsed robots.txt, or None if unavailable.
        cache_path: If given, every discovered URL is appended here as it is found, so
            an interrupted discovery is not repeated from scratch.
        stop: Optional crawl state consulted so discovery halts on shutdown.
        pacer: Shared rate limiter, so sitemap requests draw from the same
            one-request-per-crawl-delay budget as article fetches.

    Yields:
        Lists of newly discovered article URLs, in discovery order.
    """
    queue = list(spec.sitemaps) + spec.date_sitemap_urls()
    if not queue and robots is not None:
        queue = list(robots.site_maps() or [])
    if not queue:
        queue = [urljoin(spec.base_url, "/sitemap.xml")]

    pattern = re.compile(spec.url_pattern) if spec.url_pattern else None
    exclude = re.compile(spec.exclude_pattern) if spec.exclude_pattern else None
    sm_pattern = re.compile(spec.sitemap_pattern) if spec.sitemap_pattern else None
    seen_sitemaps: set[str] = set()
    seen_urls: set[str] = set()
    roots = set(queue)
    cache = cache_path.open("a", encoding="utf-8") if cache_path else None
    walked = 0

    try:
        while queue and len(seen_urls) < spec.max_urls:
            if stop is not None and stop.budget_exhausted():
                return
            sitemap_url = queue.pop(0)
            if sitemap_url in seen_sitemaps:
                continue
            seen_sitemaps.add(sitemap_url)
            # Root sitemaps are always followed; nested ones may be narrowed so we do
            # not spend requests on tag/author/category sitemaps with no article text.
            if sm_pattern is not None and sitemap_url not in roots:
                if not sm_pattern.search(sitemap_url):
                    continue

            if pacer is not None:
                await pacer.wait()
            response = await _get(client, sitemap_url)
            walked += 1
            if response is None:
                continue

            nested, pages = _parse_sitemap(response.content)
            queue.extend(nested)

            batch = []
            for url in pages:
                if len(seen_urls) >= spec.max_urls:
                    break
                if url in seen_urls:
                    continue
                if pattern is not None and not pattern.search(url):
                    continue
                if exclude is not None and exclude.search(url):
                    continue
                if robots is not None and not robots.can_fetch(DEFAULT_USER_AGENT, url):
                    continue
                seen_urls.add(url)
                batch.append(url)

            if batch:
                if cache is not None:
                    cache.write("".join(u + "\n" for u in batch))
                    cache.flush()
                yield batch
            if walked % 50 == 0:
                print(
                    f"[{spec.name}] walked {walked} sitemaps, "
                    f"{len(seen_urls):,} URLs, {len(queue):,} queued",
                    flush=True,
                )
    finally:
        if cache is not None:
            cache.close()


async def load_robots(
    client: httpx.AsyncClient, spec: DomainSpec
) -> RobotFileParser | None:
    """Fetch and parse robots.txt, raising ``spec.crawl_delay`` if the site asks.

    Returns None when robots.txt is missing or unreadable, in which case the caller
    proceeds with the configured delay and no path restrictions.
    """
    response = await _get(client, urljoin(spec.base_url, "/robots.txt"))
    if response is None:
        return None
    parser = RobotFileParser()
    parser.parse(response.text.splitlines())
    declared = parser.crawl_delay(DEFAULT_USER_AGENT)
    if declared is not None:
        spec.crawl_delay = max(spec.crawl_delay, float(declared))
    return parser


async def fetch_article(
    client: httpx.AsyncClient,
    spec: DomainSpec,
    url: str,
    state: CrawlState,
    writer: ShardWriter,
) -> None:
    """Fetch one article, extract its body, and record the outcome.

    Records the URL as done even when extraction yields nothing, so a page that is not
    an article is not retried on the next run.
    """
    response = await _get(client, url)
    if response is None:
        await state.record(writer, url, None)
        return

    text = trafilatura.extract(
        response.text,
        include_comments=False,
        include_tables=False,
        no_fallback=False,
    )
    doc = None
    if text and len(text) >= MIN_ARTICLE_CHARS:
        doc = Document.create(
            text=text, source=spec.name, collection_method=MANUAL, url=url
        )
    await state.record(writer, url, doc)


async def crawl_domain(
    client: httpx.AsyncClient,
    spec: DomainSpec,
    state: CrawlState,
    writer: ShardWriter,
    lang_dir: Path,
) -> None:
    """Discover and fetch one domain as a single pipeline, at its crawl delay.

    Discovery and fetching are interleaved: URLs are fetched as soon as the sitemap
    that contains them has been read, rather than after the domain is fully
    enumerated. Both share the same one-request-per-``crawl_delay`` budget, so the
    politeness guarantee is unchanged.

    Domains already fully enumerated on a previous run reuse the cached URL list and
    skip discovery entirely.
    """
    urls_dir = lang_dir / "urls"
    urls_dir.mkdir(parents=True, exist_ok=True)
    cache_path = urls_dir / f"{spec.name}.txt"
    complete_marker = urls_dir / f"{spec.name}.complete"

    pacer = Pacer(spec.crawl_delay)
    # Caps concurrent in-flight requests to this domain. Without this, a domain that
    # is merely slow (not hung) would still have its throughput capped at
    # 1/response_latency instead of 1/crawl_delay, because awaiting each fetch to
    # completion before starting the next serializes on response time rather than on
    # request-start time -- exactly the bug Pacer exists to avoid, reintroduced by a
    # sequential await loop. Measured live: annapurnapost.com answers in 1.5-6s, so a
    # sequential loop fetched at ~0.3/s against an intended 1/s. A small semaphore
    # lets several slow responses overlap while still starting only one request/s.
    in_flight = asyncio.Semaphore(4)

    async def fetch_one(url: str) -> None:
        """Fetch a single URL, releasing its concurrency slot when done."""
        try:
            await fetch_article(client, spec, url, state, writer)
        finally:
            in_flight.release()

    async def fetch_batch(urls: list[str]) -> None:
        """Launch fetches for each not-yet-done URL, paced at request-start time."""
        tasks: list[asyncio.Task] = []
        for url in urls:
            if state.budget_exhausted():
                break
            if url in state.done:
                continue
            await pacer.wait()
            await in_flight.acquire()
            tasks.append(asyncio.create_task(fetch_one(url)))
        if tasks:
            await asyncio.gather(*tasks)

    if complete_marker.exists() and cache_path.exists():
        cached = [
            line.strip()
            for line in cache_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        print(f"[{spec.name}] {len(cached):,} URLs from cache", flush=True)
        await fetch_batch(cached)
        return

    robots = await load_robots(client, spec)
    print(
        f"[{spec.name}] crawl_delay={spec.crawl_delay}s; discovering and fetching",
        flush=True,
    )
    async for batch in discover_domain(client, spec, robots, cache_path, state, pacer):
        await fetch_batch(batch)
        if state.budget_exhausted():
            return
    complete_marker.write_text("discovery complete\n", encoding="utf-8")


async def run_crawl(
    lang: str, specs: list[DomainSpec], data_root: Path, target_bytes: int
) -> CrawlState:
    """Discover and crawl every configured domain for one language.

    Args:
        lang: Language directory name, ``hindi`` or ``nepali``.
        specs: Domain configurations for this language.
        data_root: Root data directory; shards land in
            ``<data_root>/<lang>/raw_manual_news`` -- its own directory, separate
            from the Wikipedia ingest's ``raw_manual_wikipedia``, so the two
            collectors' :class:`~.sources.ShardWriter` instances never race on the
            same shard-index namespace when run concurrently (see :class:`CrawlState`).
        target_bytes: Stop once this many UTF-8 bytes of article text are collected,
            summed across this collector's output *and* the Wikipedia ingest's.

    Returns:
        The final :class:`CrawlState`, carrying document and byte counts.
    """
    lang_dir = Path(data_root) / lang
    count_dirs = [lang_dir / "raw_manual_news", lang_dir / "raw_manual_wikipedia"]
    state = CrawlState(lang_dir, target_bytes, count_dirs=count_dirs)

    loop = asyncio.get_running_loop()

    def request_stop() -> None:
        """Ask all domain tasks to finish the current request and exit cleanly."""
        print("\n[crawl] stop requested; finishing in-flight requests...", flush=True)
        state.stop = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, request_stop)

    limits = httpx.Limits(max_connections=32, max_keepalive_connections=16)
    headers = {"User-Agent": DEFAULT_USER_AGENT}
    writer = ShardWriter(lang_dir / "raw_manual_news")

    print(f"[{lang}] resuming with {len(state.done):,} URLs already done", flush=True)
    try:
        async with httpx.AsyncClient(
            headers=headers, timeout=30.0, limits=limits
        ) as client:
            # One task per domain, each discovering and fetching independently, so a
            # domain with slow sitemaps cannot stall the others.
            await asyncio.gather(
                *(
                    crawl_domain(client, spec, state, writer, lang_dir)
                    for spec in specs
                )
            )
    finally:
        writer.seal()
        state.close()
    return state
