"""Sitemap-driven news crawler for the manually-collected portion of each corpus.

The assignment requires at least 20% of final training tokens to come from manual
collection. Reaching ~100M tokens per language means fetching on the order of 10^5
article pages, which only works if we enumerate *article* URLs rather than paging
through category listings -- listing pages serve short teasers that repeat heavily
across pages, so they yield a small fraction of their apparent volume.

The crawler therefore runs in two stages:

``discover``
    robots.txt -> declared sitemaps (or ``/sitemap.xml``) -> recursively expand
    sitemap indexes -> write article URLs to ``urls.txt``.

``fetch``
    Read ``urls.txt``, skip anything already in ``done.txt``, fetch the page, extract
    the article body with trafilatura, append a :class:`~.sources.Document`.

Politeness: one request per second per domain by default, ``robots.txt`` is honoured
including any longer declared ``Crawl-delay``, and the User-Agent carries a contact
address. Domains are crawled concurrently, each sequentially, so the aggregate rate
scales with the number of domains rather than hammering any single site.

Resume: ``done.txt`` holds one fetched URL per line and is appended to only *after*
the document has been flushed to disk. A crash can therefore cause a refetch, never a
silently dropped document.
"""

from __future__ import annotations

import asyncio
import gzip
import re
import signal
import sys
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import httpx
import trafilatura
from lxml import etree

from .sources import MANUAL, Document, ShardWriter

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
    """Tracks fetched URLs and the shared byte budget across concurrent domains."""

    def __init__(self, lang_dir: Path, target_bytes: int) -> None:
        """Load prior progress from ``done.txt`` so a restart resumes where it stopped.

        Args:
            lang_dir: Per-language data directory, e.g. ``data/nepali``.
            target_bytes: Stop crawling once this many UTF-8 bytes of article text
                have been collected.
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
        self.bytes_collected = 0
        self.docs = 0
        self.stop = False
        self.lock = asyncio.Lock()

    def budget_exhausted(self) -> bool:
        """True once the byte target is met or a stop signal has been received."""
        return self.stop or self.bytes_collected >= self.target_bytes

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
    client: httpx.AsyncClient, spec: DomainSpec, robots: RobotFileParser | None
) -> list[str]:
    """Enumerate article URLs for one domain by walking its sitemaps.

    Expands nested sitemap indexes breadth-first, applying ``spec.url_pattern`` and
    ``robots.txt`` rules, until ``spec.max_urls`` article URLs are collected.

    Args:
        client: Shared HTTP client.
        spec: Domain configuration.
        robots: Parsed robots.txt, or None if unavailable.

    Returns:
        Deduplicated article URLs, capped at ``spec.max_urls``.
    """
    queue = list(spec.sitemaps) + spec.date_sitemap_urls()
    if not queue and robots is not None:
        queue = list(robots.site_maps() or [])
    if not queue:
        queue = [urljoin(spec.base_url, "/sitemap.xml")]

    pattern = re.compile(spec.url_pattern) if spec.url_pattern else None
    sm_pattern = re.compile(spec.sitemap_pattern) if spec.sitemap_pattern else None
    seen_sitemaps: set[str] = set()
    urls: dict[str, None] = {}  # dict preserves discovery order while deduping
    roots = set(queue)

    while queue and len(urls) < spec.max_urls:
        sitemap_url = queue.pop(0)
        if sitemap_url in seen_sitemaps:
            continue
        seen_sitemaps.add(sitemap_url)
        # Root sitemaps are always followed; nested ones may be narrowed so we do not
        # spend requests on tag/author/category sitemaps that yield no article text.
        if sm_pattern is not None and sitemap_url not in roots:
            if not sm_pattern.search(sitemap_url):
                continue

        response = await _get(client, sitemap_url)
        await asyncio.sleep(spec.crawl_delay)
        if response is None:
            continue

        nested, pages = _parse_sitemap(response.content)
        queue.extend(nested)
        for url in pages:
            if len(urls) >= spec.max_urls:
                break
            if pattern is not None and not pattern.search(url):
                continue
            if robots is not None and not robots.can_fetch(DEFAULT_USER_AGENT, url):
                continue
            urls[url] = None

    return list(urls)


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


async def crawl_domain(
    client: httpx.AsyncClient,
    spec: DomainSpec,
    urls: list[str],
    state: CrawlState,
    writer: ShardWriter,
) -> None:
    """Fetch and extract every not-yet-done URL for one domain, at its crawl delay.

    Runs sequentially within the domain; concurrency across domains comes from
    running one of these per domain. Stops early once the language byte budget is met
    or a shutdown signal arrives.
    """
    for url in urls:
        if state.budget_exhausted():
            return
        if url in state.done:
            continue

        response = await _get(client, url)
        if response is None:
            await state.record(writer, url, None)
            await asyncio.sleep(spec.crawl_delay)
            continue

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
        await asyncio.sleep(spec.crawl_delay)


async def run_crawl(
    lang: str, specs: list[DomainSpec], data_root: Path, target_bytes: int
) -> CrawlState:
    """Discover and crawl every configured domain for one language.

    Args:
        lang: Language directory name, ``hindi`` or ``nepali``.
        specs: Domain configurations for this language.
        data_root: Root data directory; shards land in
            ``<data_root>/<lang>/raw_manual``.
        target_bytes: Stop once this many UTF-8 bytes of article text are collected.

    Returns:
        The final :class:`CrawlState`, carrying document and byte counts.
    """
    lang_dir = Path(data_root) / lang
    state = CrawlState(lang_dir, target_bytes)

    loop = asyncio.get_running_loop()

    def request_stop() -> None:
        """Ask all domain tasks to finish the current request and exit cleanly."""
        print("\n[crawl] stop requested; finishing in-flight requests...", flush=True)
        state.stop = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, request_stop)

    limits = httpx.Limits(max_connections=32, max_keepalive_connections=16)
    headers = {"User-Agent": DEFAULT_USER_AGENT}
    writer = ShardWriter(lang_dir / "raw_manual")

    try:
        async with httpx.AsyncClient(
            headers=headers, timeout=30.0, limits=limits
        ) as client:
            url_lists = await _discover_all(client, specs, lang_dir)
            total = sum(len(u) for u in url_lists)
            print(
                f"[{lang}] {total:,} URLs known; {len(state.done):,} already done",
                flush=True,
            )
            await asyncio.gather(
                *(
                    crawl_domain(client, spec, urls, state, writer)
                    for spec, urls in zip(specs, url_lists)
                )
            )
    finally:
        writer.seal()
        state.close()
    return state


async def _discover_all(
    client: httpx.AsyncClient, specs: list[DomainSpec], lang_dir: Path
) -> list[list[str]]:
    """Return article URLs per domain, caching each domain's list under ``urls/``.

    Discovery costs one request per sitemap and can take many minutes, so a domain
    whose URL list already exists on disk is not re-walked. Delete
    ``<lang_dir>/urls/<domain>.txt`` to force rediscovery -- worth doing periodically
    for news sites, which publish new articles continuously.
    """
    urls_dir = lang_dir / "urls"
    urls_dir.mkdir(parents=True, exist_ok=True)
    results: list[list[str]] = []

    for spec in specs:
        cache = urls_dir / f"{spec.name}.txt"
        if cache.exists() and cache.stat().st_size > 0:
            urls = [
                line.strip()
                for line in cache.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            print(f"[{spec.name}] {len(urls):,} URLs from cache", flush=True)
        else:
            robots = await load_robots(client, spec)
            print(f"[{spec.name}] crawl_delay={spec.crawl_delay}s, discovering...", flush=True)
            urls = await discover_domain(client, spec, robots)
            cache.write_text("\n".join(urls) + "\n", encoding="utf-8")
            print(f"[{spec.name}] discovered {len(urls):,} article URLs", flush=True)
        results.append(urls)

    return results
