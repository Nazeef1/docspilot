"""Incremental indexing.

For every page of a source:

* HTTP 304 (ETag / Last-Modified unchanged)          -> nothing to do
* content hash unchanged                              -> nothing to re-embed
* content changed                                     -> re-chunk; embed only chunks whose text is new
                                                         (unchanged chunks reuse their stored vectors)
* page gone (404/410) or missing from N runs in a row -> delete it and its chunks

so a nightly re-crawl of a large index re-embeds only what actually changed.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from dataclasses import asdict, dataclass, field

from .chunker import chunk_markdown
from .config import Settings
from .crawler import Crawler, Fetched
from .embeddings import Embedder
from .sources import SourceConfig
from .store import NewChunk, PageRecord, Store

log = logging.getLogger(__name__)


@dataclass
class IndexStats:
    source: str
    fetched: int = 0
    not_modified: int = 0
    unchanged: int = 0
    added: int = 0
    updated: int = 0
    deleted: int = 0
    failed: int = 0
    blocked: int = 0
    chunks_written: int = 0
    chunks_embedded: int = 0
    chunks_reused: int = 0
    seconds: float = 0.0
    errors: list[str] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.added or self.updated or self.deleted)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["errors"] = d["errors"][:20]
        return d


def content_hash(markdown: str) -> str:
    return hashlib.sha256(markdown.encode()).hexdigest()


class Indexer:
    def __init__(self, store: Store, embedder: Embedder, crawler: Crawler, settings: Settings):
        self.store = store
        self.embedder = embedder
        self.crawler = crawler
        self.settings = settings

    async def index_source(self, source: SourceConfig, full: bool = False) -> IndexStats:
        started = time.perf_counter()
        stats = IndexStats(source=source.name)
        source_id = self.store.upsert_source(source.name)
        run_id = self.store.start_run(source_id)
        known = self.store.pages_for_source(source_id)
        validators = {} if full else {url: (p.etag, p.last_modified) for url, p in known.items()}
        seen: set[str] = set()

        async for fetched in self.crawler.crawl(source, validators):
            stats.fetched += 1
            seen.add(fetched.url)
            try:
                # embedding is CPU-bound: keep the event loop free for in-flight downloads
                await asyncio.to_thread(self._handle, source_id, fetched, known, stats, full)
            except Exception as e:  # noqa: BLE001 - one bad page must not abort the run
                log.exception("failed to index %s", fetched.url)
                stats.failed += 1
                stats.errors.append(f"{fetched.url}: {e}")

        for url, page in known.items():
            if url in seen:
                continue
            if self.store.mark_missing(page.id) >= self.settings.delete_after_missing_runs:
                self.store.delete_page(page.id)
                stats.deleted += 1

        if stats.changed:
            self.store.bump_index_version()
        self.store.set_meta("embedding_model", self.embedder.name)
        stats.seconds = round(time.perf_counter() - started, 2)
        self.store.finish_run(run_id, stats.as_dict())
        log.info("indexed %s: %s", source.name, stats.as_dict())
        return stats

    def _handle(self, source_id: int, fetched: Fetched, known: dict, stats: IndexStats, full: bool) -> None:
        existing = known.get(fetched.url)
        if fetched.status == "not_modified":
            stats.not_modified += 1
            if existing:
                self.store.touch_page(existing.id)
            return
        if fetched.status == "gone":
            if existing:
                self.store.delete_page(existing.id)
                stats.deleted += 1
            return
        if fetched.status == "blocked":
            stats.blocked += 1
            return
        if fetched.status != "ok" or fetched.page is None:
            stats.failed += 1
            stats.errors.append(f"{fetched.url}: {fetched.error}")
            if existing:  # transient error: keep the old version
                self.store.touch_page(existing.id)
            return

        page = fetched.page
        digest = content_hash(page.title + "\n" + page.markdown)
        if existing and existing.content_hash == digest and not full:
            stats.unchanged += 1
            self.store.touch_page(existing.id, fetched.etag, fetched.last_modified)
            return

        chunks = chunk_markdown(
            page.markdown,
            page.title,
            target_tokens=self.settings.chunk_target_tokens,
            max_tokens=self.settings.chunk_max_tokens,
            overlap_tokens=self.settings.chunk_overlap_tokens,
        )
        reuse = self.store.chunk_embeddings_by_hash(existing.id) if existing and not full else {}
        to_embed = [c for c in chunks if c.text_hash not in reuse]
        vectors = self.embedder.embed_documents([c.contextual_text() for c in to_embed]) if to_embed else []
        new_vecs = {c.text_hash: v for c, v in zip(to_embed, vectors, strict=True)}
        stats.chunks_embedded += len(to_embed)
        stats.chunks_reused += len(chunks) - len(to_embed)

        page_id = self.store.save_page(
            source_id,
            fetched.url,
            page.title,
            digest,
            fetched.etag,
            fetched.last_modified,
            [
                NewChunk(
                    ord=c.ord,
                    heading=c.heading,
                    anchor=c.anchor,
                    text=c.text,
                    text_hash=c.text_hash,
                    embedding=reuse.get(c.text_hash, new_vecs.get(c.text_hash)),
                )
                for c in chunks
            ],
            page_id=existing.id if existing else None,
        )
        stats.chunks_written += len(chunks)
        # two discovered URLs can redirect to the same page: the second one must update, not insert
        known[fetched.url] = PageRecord(
            page_id, fetched.url, page.title, digest, fetched.etag, fetched.last_modified, 0
        )
        if existing:
            stats.updated += 1
        else:
            stats.added += 1
