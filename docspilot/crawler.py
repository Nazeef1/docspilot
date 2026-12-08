"""Polite async crawler: sitemap discovery or link-following, robots.txt, conditional requests."""

from __future__ import annotations

import asyncio
import logging
import xml.etree.ElementTree as ET
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urldefrag, urlparse
from urllib.robotparser import RobotFileParser

import httpx

from .extract import ExtractedPage, extract_html, extract_markdown
from .sources import SourceConfig

log = logging.getLogger(__name__)


@dataclass
class Fetched:
    url: str
    status: str  # "ok" | "not_modified" | "gone" | "error" | "blocked"
    page: ExtractedPage | None = None
    etag: str | None = None
    last_modified: str | None = None
    error: str | None = None


def normalize_url(url: str) -> str:
    url = urldefrag(url)[0]
    parsed = urlparse(url)
    if parsed.path.endswith(("/index.html", "/index.htm")):
        url = url.rsplit("/", 1)[0] + "/"
    return url


class Crawler:
    def __init__(
        self,
        user_agent: str,
        concurrency: int = 4,
        delay_s: float = 0.1,
        timeout_s: float = 20.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.user_agent = user_agent
        self.concurrency = concurrency
        self.delay_s = delay_s
        self.timeout_s = timeout_s
        self.transport = transport
        self._robots: dict[str, RobotFileParser | None] = {}

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            headers={"User-Agent": self.user_agent},
            timeout=self.timeout_s,
            follow_redirects=True,
            transport=self.transport,
        )

    # ------------------------------------------------------------------ robots / sitemap
    async def _allowed(self, client: httpx.AsyncClient, url: str) -> bool:
        origin = "{0.scheme}://{0.netloc}".format(urlparse(url))
        if origin not in self._robots:
            parser: RobotFileParser | None = None
            try:
                resp = await client.get(origin + "/robots.txt")
                if resp.status_code == 200:
                    parser = RobotFileParser()
                    parser.parse(resp.text.splitlines())
            except httpx.HTTPError:
                parser = None
            self._robots[origin] = parser
        parser = self._robots[origin]
        return True if parser is None else parser.can_fetch(self.user_agent, url)

    async def sitemap_urls(self, client: httpx.AsyncClient, sitemap_url: str, depth: int = 0) -> list[str]:
        resp = await client.get(sitemap_url)
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
        ns = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
        if root.tag.endswith("sitemapindex") and depth < 2:
            urls: list[str] = []
            for loc in root.findall("sm:sitemap/sm:loc", ns):
                urls.extend(await self.sitemap_urls(client, loc.text.strip(), depth + 1))
            return urls
        return [loc.text.strip() for loc in root.findall("sm:url/sm:loc", ns) if loc.text]

    # ------------------------------------------------------------------ fetching
    async def fetch(
        self,
        client: httpx.AsyncClient,
        url: str,
        source: SourceConfig,
        etag: str | None = None,
        last_modified: str | None = None,
    ) -> Fetched:
        if not await self._allowed(client, url):
            return Fetched(url, "blocked", error="disallowed by robots.txt")
        headers = {}
        if etag:
            headers["If-None-Match"] = etag
        if last_modified:
            headers["If-Modified-Since"] = last_modified
        try:
            resp = await client.get(url, headers=headers)
        except httpx.HTTPError as e:
            return Fetched(url, "error", error=f"{e.__class__.__name__}: {e}")
        finally:
            if self.delay_s:
                await asyncio.sleep(self.delay_s)
        if resp.status_code == 304:
            return Fetched(url, "not_modified", etag=etag, last_modified=last_modified)
        if resp.status_code in (404, 410):
            return Fetched(url, "gone", error=f"HTTP {resp.status_code}")
        if resp.status_code >= 400:
            return Fetched(url, "error", error=f"HTTP {resp.status_code}")
        ctype = resp.headers.get("content-type", "")
        if "html" not in ctype and "markdown" not in ctype and "text/plain" not in ctype:
            return Fetched(url, "error", error=f"unsupported content type {ctype!r}")
        final_url = normalize_url(str(resp.url))
        if "markdown" in ctype or final_url.endswith(".md"):
            page = extract_markdown(resp.text, final_url)
        else:
            page = extract_html(resp.text, final_url, source.content_selector, source.remove_selectors)
        return Fetched(
            final_url,
            "ok",
            page=page,
            etag=resp.headers.get("etag"),
            last_modified=resp.headers.get("last-modified"),
        )

    async def crawl(
        self,
        source: SourceConfig,
        known: dict[str, tuple[str | None, str | None]] | None = None,
    ) -> AsyncIterator[Fetched]:
        """Yield fetch results for every page of ``source``.

        ``known`` maps already-indexed URLs to their (etag, last_modified) so unchanged pages can be
        answered with 304. In link-following mode pages are always fetched in full (their links are
        needed for discovery); unchanged content is still detected by hash and not re-embedded.
        """
        known = known or {}
        if source.type == "local":
            for fetched in self._crawl_local(source):
                yield fetched
            return

        async with self._client() as client:
            sem = asyncio.Semaphore(self.concurrency)
            # load robots.txt once before fetching concurrently
            await self._allowed(client, source.sitemap or source.start_urls[0])

            async def bounded(url: str, conditional: bool) -> Fetched:
                async with sem:
                    validators = known.get(url, (None, None)) if conditional else (None, None)
                    return await self.fetch(client, url, source, *validators)

            if source.sitemap:
                urls = []
                for u in await self.sitemap_urls(client, source.sitemap):
                    u = normalize_url(u)
                    if source.allows(u) and u not in urls:
                        urls.append(u)
                urls = urls[: source.max_pages]
                tasks = [asyncio.create_task(bounded(u, conditional=True)) for u in urls]
                for task in asyncio.as_completed(tasks):
                    yield await task
                return

            # breadth-first link following within the include prefixes
            seen: set[str] = set()
            queue = [normalize_url(u) for u in source.start_urls]
            pending: set[asyncio.Task] = set()
            while queue or pending:
                while queue and len(seen) < source.max_pages:
                    url = queue.pop(0)
                    if url in seen or not source.allows(url):
                        continue
                    seen.add(url)
                    pending.add(asyncio.create_task(bounded(url, conditional=False)))
                if not pending:
                    break
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    fetched = task.result()
                    if fetched.page is not None:
                        for link in fetched.page.links:
                            link = normalize_url(link)
                            if link not in seen and source.allows(link):
                                queue.append(link)
                    yield fetched

    def _crawl_local(self, source: SourceConfig):
        root = Path(source.path).expanduser().resolve()
        base = (source.base_url or root.as_uri()).rstrip("/") + "/"
        for path in sorted(root.rglob("*")):
            if path.suffix.lower() not in (".md", ".markdown", ".html", ".htm") or not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            url = base + rel
            content = path.read_text(encoding="utf-8", errors="replace")
            if path.suffix.lower() in (".html", ".htm"):
                page = extract_html(content, url, source.content_selector, source.remove_selectors)
            else:
                page = extract_markdown(content, url)
            yield Fetched(url, "ok", page=page)
