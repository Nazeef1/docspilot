"""Wiring of store, models, retriever, generator and indexer, plus the end-to-end ask pipeline."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, replace
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import inspect

from .config import Settings
from .crawler import Crawler
from .embeddings import Embedder, get_embedder
from .generator import MAX_SOURCE_CHARS, AnswerGenerator, Citation, Usage
from .indexer import Indexer
from .retrieval import HybridRetriever, RetrievalResult, RetrievedChunk, get_reranker
from .store import Store

log = logging.getLogger(__name__)


class SourceChunk(BaseModel):
    id: int
    url: str
    title: str
    heading: str
    text: str
    score: float
    cited: bool = False


class AskResponse(BaseModel):
    question: str
    answer: str
    answerable: bool
    citations: list[Citation] = Field(default_factory=list)
    sources: list[SourceChunk] = Field(default_factory=list)
    mode: str
    timings_ms: dict[str, float] = Field(default_factory=dict)
    usage: Usage = Field(default_factory=Usage)
    error: str | None = None


def sources_from(result: RetrievalResult, cited: set[int] | None = None) -> list[SourceChunk]:
    cited = cited or set()
    return [
        SourceChunk(
            id=i,
            url=rc.chunk.url,
            title=rc.chunk.title,
            heading=rc.chunk.heading,
            text=rc.chunk.text,
            score=round(rc.score, 4),
            cited=i in cited,
        )
        for i, rc in enumerate(result.chunks, start=1)
    ]


@dataclass
class Services:
    settings: Settings
    store: Store
    embedder: Embedder
    retriever: HybridRetriever
    generator: AnswerGenerator | None
    generator_error: str | None
    crawler: Crawler

    def indexer(self) -> Indexer:
        return Indexer(self.store, self.embedder, self.crawler, self.settings)

    def expand_context(self, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Small-to-big context: a short chunk (often a section intro) gets the next chunk of the same
        page appended, which usually holds the example the intro introduces. Retrieval still ranks
        small, focused chunks; the generator and the faithfulness judge see the expanded text."""
        limit = self.settings.expand_below_chars
        short = [rc.chunk.id for rc in chunks if limit and len(rc.chunk.text) < limit]
        nxt = self.store.next_chunks(short)
        present = {rc.chunk.id for rc in chunks}
        out = []
        for rc in chunks:
            follow = nxt.get(rc.chunk.id)
            if follow is not None and follow.id not in present:
                extra = follow.text
                if follow.heading != rc.chunk.heading:
                    extra = f"{follow.heading}\n\n{extra}"
                text = f"{rc.chunk.text}\n\n{extra}"[:MAX_SOURCE_CHARS]
                rc = replace(rc, chunk=replace(rc.chunk, text=text))
                present.add(follow.id)
            out.append(rc)
        return out

    def ask(self, question: str, mode: str | None = None, k: int | None = None) -> AskResponse:
        if self.generator is None:
            raise RuntimeError(self.generator_error or "LLM is not configured")
        t0 = time.perf_counter()
        result = self.retriever.search(
            question, k=k or self.settings.top_k, mode=mode or self.settings.retrieval_mode
        )
        result = replace(result, chunks=self.expand_context(result.chunks))
        retrieval_ms = round((time.perf_counter() - t0) * 1000, 1)
        gen = self.generator.generate(question, result.chunks)
        timings = {**result.timings_ms, "retrieval_ms": retrieval_ms, "generation_ms": gen.generation_ms}
        return AskResponse(
            question=question,
            answer=gen.answer,
            answerable=gen.answerable,
            citations=gen.citations,
            sources=sources_from(result, {c.id for c in gen.citations}),
            mode=result.mode,
            timings_ms=timings,
            usage=gen.usage,
            error=gen.error,
        )


def build_services(settings: Settings, llm_client: Any | None = None, init_schema: bool = True) -> Services:
    store = Store(settings.database_url, dim=settings.embedding_dim)
    if init_schema:
        store.init_schema()
    embedder = get_embedder(settings.embedder, settings.embedding_model, settings.embedding_dim)
    stored_model = store.get_meta("embedding_model") if inspect(store.engine).has_table("meta") else None
    if stored_model and stored_model != embedder.name:
        log.warning(
            "index was built with %s but the configured embedder is %s; run `docspilot index --full`",
            stored_model,
            embedder.name,
        )
    reranker = get_reranker(settings.reranker, settings.reranker_model)
    retriever = HybridRetriever(
        store,
        embedder,
        reranker,
        candidates_per_retriever=settings.candidates_per_retriever,
        rerank_candidates=settings.rerank_candidates,
        rrf_k=settings.rrf_k,
        rerank_max_chars=settings.rerank_max_chars,
    )
    generator, generator_error = None, None
    try:
        generator = AnswerGenerator(settings, client=llm_client)
    except RuntimeError as e:
        generator_error = str(e)
        log.warning("Answer generation disabled: %s", e)
    crawler = Crawler(
        settings.user_agent,
        concurrency=settings.crawl_concurrency,
        delay_s=settings.crawl_delay_s,
        timeout_s=settings.crawl_timeout_s,
    )
    return Services(settings, store, embedder, retriever, generator, generator_error, crawler)
