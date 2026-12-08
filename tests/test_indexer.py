import asyncio

import httpx
from conftest import CountingEmbedder

from docspilot.crawler import Crawler
from docspilot.indexer import Indexer
from docspilot.sources import SourceConfig, load_sources
from docspilot.store import Store


def make_indexer(settings, crawler=None):
    store = Store(settings.database_url, dim=settings.embedding_dim)
    store.init_schema()
    embedder = CountingEmbedder(settings.embedding_dim)
    crawler = crawler or Crawler("test-bot", delay_s=0)
    return Indexer(store, embedder, crawler, settings), store, embedder


def run(indexer, source, **kw):
    return asyncio.run(indexer.index_source(source, **kw))


def test_local_source_incremental_indexing(settings, docs_dir):
    indexer, store, embedder = make_indexer(settings)
    source = load_sources(settings.sources_path)[0]

    first = run(indexer, source)
    assert first.added == 4 and first.failed == 0
    assert first.chunks_embedded == first.chunks_written == store.counts()["chunks"] > 0
    version = store.index_version()

    # nothing changed: no embedding work, index version unchanged
    embedder.embedded = 0
    second = run(indexer, source)
    assert second.unchanged == 4 and second.chunks_embedded == 0 and embedder.embedded == 0
    assert store.index_version() == version

    # edit one section of one page: only that page is rewritten and only its changed chunks embedded
    path = docs_dir / "routing.md"
    path.write_text(path.read_text().replace("optional.", "optional, e.g. `q: str | None = None`."))
    third = run(indexer, source)
    assert third.updated == 1 and third.unchanged == 3
    assert 0 < third.chunks_embedded < third.chunks_written
    assert third.chunks_reused > 0
    assert store.index_version() != version

    # a deleted file disappears after `delete_after_missing_runs` (2) runs
    (docs_dir / "deployment.html").unlink()
    assert run(indexer, source).deleted == 0
    assert run(indexer, source).deleted == 1
    assert store.counts()["pages"] == 3

    # --full re-embeds everything
    full = run(indexer, source, full=True)
    assert full.updated == 3 and full.chunks_embedded == full.chunks_written


SITEMAP = """<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url><loc>https://docs.test/a/</loc></url>
  <url><loc>https://docs.test/b/</loc></url>
  <url><loc>https://docs.test/private/c/</loc></url>
  <url><loc>https://docs.test/de/a/</loc></url>
</urlset>"""


def page(title: str, body: str) -> str:
    return f"<html><body><article><h1 id='t'>{title}</h1><p>{body}</p></article></body></html>"


class FakeSite:
    def __init__(self):
        self.pages = {
            "/a/": page("Alpha", "Alpha explains routing."),
            "/b/": page("Beta", "Beta explains testing."),
            "/private/c/": page("Private", "secret"),
        }
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nDisallow: /private/\n")
        if path == "/sitemap.xml":
            return httpx.Response(200, text=SITEMAP, headers={"content-type": "application/xml"})
        if path not in self.pages:
            return httpx.Response(404)
        etag = f'"{hash(self.pages[path])}"'
        if request.headers.get("if-none-match") == etag:
            return httpx.Response(304)
        return httpx.Response(200, text=self.pages[path], headers={"content-type": "text/html", "etag": etag})


def test_web_source_sitemap_robots_etags_and_deletion(settings):
    site = FakeSite()
    crawler = Crawler("test-bot", delay_s=0, transport=httpx.MockTransport(site.handler))
    indexer, store, _ = make_indexer(settings, crawler)
    source = SourceConfig(
        name="site",
        sitemap="https://docs.test/sitemap.xml",
        include_prefixes=["https://docs.test/"],
        exclude_patterns=[r"docs\.test/de/"],
    )

    first = run(indexer, source)
    assert first.added == 2 and first.blocked == 1  # /private/ is disallowed by robots.txt, /de/ excluded
    assert {p for p in store.pages_for_source(1)} == {"https://docs.test/a/", "https://docs.test/b/"}

    # second run sends If-None-Match and gets 304 for both pages
    second = run(indexer, source)
    assert second.not_modified == 2 and second.chunks_embedded == 0
    conditional = [r for r in site.requests if r.headers.get("if-none-match")]
    assert len(conditional) == 2

    # a changed page is re-fetched in full and re-indexed; a removed page (404) is deleted
    site.pages["/a/"] = page("Alpha", "Alpha now explains routing and middleware.")
    del site.pages["/b/"]
    third = run(indexer, source)
    assert third.updated == 1 and third.deleted == 1
    assert set(store.pages_for_source(1)) == {"https://docs.test/a/"}


def test_link_following_stays_within_prefix(settings):
    pages = {
        "/docs/": "<html><body><article><h1>Home</h1><p><a href='/docs/one/'>one</a> <a href='/blog/'>blog</a></p></article></body></html>",
        "/docs/one/": "<html><body><article><h1>One</h1><p><a href='/docs/two/'>two</a></p></article></body></html>",
        "/docs/two/": "<html><body><article><h1>Two</h1><p>end</p></article></body></html>",
        "/blog/": "<html><body><h1>Blog</h1></body></html>",
    }

    def handler(request):
        if request.url.path in pages:
            return httpx.Response(200, text=pages[request.url.path], headers={"content-type": "text/html"})
        return httpx.Response(404)

    crawler = Crawler("test-bot", delay_s=0, transport=httpx.MockTransport(handler))
    indexer, store, _ = make_indexer(settings, crawler)
    stats = run(indexer, SourceConfig(name="bfs", start_urls=["https://docs.test/docs/"]))
    assert stats.added == 3
    assert "https://docs.test/blog/" not in store.pages_for_source(1)
