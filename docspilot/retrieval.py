"""Hybrid retrieval: BM25 (keyword) + dense vectors (pgvector), fused with Reciprocal Rank Fusion,
then re-ranked with a cross-encoder."""

from __future__ import annotations

import heapq
import logging
import math
import re
import threading
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Literal, Protocol

from .embeddings import Embedder
from .store import ChunkRecord, Store

log = logging.getLogger(__name__)

Mode = Literal["bm25", "dense", "hybrid", "hybrid_rerank"]
MODES: tuple[str, ...] = ("bm25", "dense", "hybrid", "hybrid_rerank")

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
STOPWORDS = frozenset(
    "a an and are as at be but by can do does for from how i if in into is it its of on or so that the "
    "their then there these this to was what when where which while who why will with you your".split()
)


def tokenize(text: str) -> list[str]:
    """Code-aware tokenizer: keeps identifiers whole and also emits their snake/camel-case parts.

    ``response_model`` -> response_model, response, model;  ``HTTPException`` -> httpexception, http, exception
    """
    tokens: list[str] = []
    for word in _WORD.findall(text):
        lower = word.lower()
        parts = [p.lower() for piece in word.split("_") for p in _CAMEL.findall(piece)]
        if lower not in STOPWORDS:
            tokens.append(lower)
        if len(parts) > 1:
            tokens.extend(p for p in parts if p not in STOPWORDS and len(p) > 1)
    return tokens


class BM25Index:
    def __init__(self, docs: list[tuple[int, str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.ids: list[int] = []
        self.doc_len: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for idx, (doc_id, text) in enumerate(docs):
            counts = Counter(tokenize(text))
            self.ids.append(doc_id)
            self.doc_len.append(sum(counts.values()))
            for term, tf in counts.items():
                self.postings[term].append((idx, tf))
        n = len(self.ids)
        self.avgdl = (sum(self.doc_len) / n) if n else 0.0
        self.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}

    def __len__(self) -> int:
        return len(self.ids)

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        scores: dict[int, float] = defaultdict(float)
        for term in set(tokenize(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for idx, tf in self.postings[term]:
                norm = self.k1 * (1 - self.b + self.b * self.doc_len[idx] / (self.avgdl or 1))
                scores[idx] += idf * tf * (self.k1 + 1) / (tf + norm)
        top = heapq.nlargest(k, scores.items(), key=lambda kv: kv[1])
        return [(self.ids[idx], score) for idx, score in top]


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


class Reranker(Protocol):
    name: str

    def score(self, query: str, documents: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2"):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.name = f"cross-encoder:{model_name}"
        self._model = TextCrossEncoder(model_name=model_name)

    def score(self, query: str, documents: list[str]) -> list[float]:
        return [float(s) for s in self._model.rerank(query, documents, batch_size=32)]


def get_reranker(kind: str, model_name: str) -> Reranker | None:
    if kind == "none":
        return None
    if kind == "cross-encoder":
        return CrossEncoderReranker(model_name)
    raise ValueError(f"unknown reranker {kind!r}")


@dataclass
class RetrievedChunk:
    chunk: ChunkRecord
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None
    rerank_score: float | None = None


@dataclass
class RetrievalResult:
    query: str
    mode: str
    chunks: list[RetrievedChunk]
    timings_ms: dict[str, float] = field(default_factory=dict)


class HybridRetriever:
    def __init__(
        self,
        store: Store,
        embedder: Embedder,
        reranker: Reranker | None = None,
        candidates_per_retriever: int = 40,
        rerank_candidates: int = 25,
        rrf_k: int = 60,
        rerank_max_chars: int = 1000,
    ):
        self.rerank_max_chars = rerank_max_chars
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self.candidates = candidates_per_retriever
        self.rerank_candidates = rerank_candidates
        self.rrf_k = rrf_k
        self._bm25: BM25Index | None = None
        self._bm25_version: str | None = None
        self._lock = threading.Lock()

    def _ensure_bm25(self) -> BM25Index:
        version = self.store.index_version()
        with self._lock:
            if self._bm25 is None or self._bm25_version != version:
                t0 = time.perf_counter()
                chunks = self.store.all_chunks()
                self._bm25 = BM25Index([(c.id, c.contextual_text()) for c in chunks])
                self._bm25_version = version
                log.info("built BM25 index over %d chunks in %.2fs", len(chunks), time.perf_counter() - t0)
            return self._bm25

    def search(self, query: str, k: int = 5, mode: str = "hybrid_rerank") -> RetrievalResult:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if mode == "hybrid_rerank" and self.reranker is None:
            mode = "hybrid"
        timings: dict[str, float] = {}
        bm25_ids: list[int] = []
        dense_ids: list[int] = []
        pool = self.rerank_candidates if mode == "hybrid_rerank" else k

        if mode in ("bm25", "hybrid", "hybrid_rerank"):
            t0 = time.perf_counter()
            bm25_ids = [cid for cid, _ in self._ensure_bm25().search(query, self.candidates)]
            timings["bm25_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        if mode in ("dense", "hybrid", "hybrid_rerank"):
            t0 = time.perf_counter()
            qvec = self.embedder.embed_query(query)
            dense_ids = [cid for cid, _ in self.store.dense_search(qvec, self.candidates)]
            timings["dense_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        if mode == "bm25":
            fused = [(cid, 1.0 / (self.rrf_k + r)) for r, cid in enumerate(bm25_ids, 1)]
        elif mode == "dense":
            fused = [(cid, 1.0 / (self.rrf_k + r)) for r, cid in enumerate(dense_ids, 1)]
        else:
            fused = reciprocal_rank_fusion([bm25_ids, dense_ids], k=self.rrf_k)
        fused = fused[:pool]

        records = self.store.get_chunks([cid for cid, _ in fused])
        bm25_rank = {cid: r for r, cid in enumerate(bm25_ids, 1)}
        dense_rank = {cid: r for r, cid in enumerate(dense_ids, 1)}
        results = [
            RetrievedChunk(records[cid], score, bm25_rank.get(cid), dense_rank.get(cid))
            for cid, score in fused
            if cid in records
        ]

        if mode == "hybrid_rerank" and results:
            t0 = time.perf_counter()
            # the cross-encoder's cost grows with input length; the heading + opening of a chunk carry
            # most of the relevance signal, so long chunks are truncated for scoring only
            docs = [r.chunk.contextual_text()[: self.rerank_max_chars] for r in results]
            scores = self.reranker.score(query, docs)
            for r, s in zip(results, scores, strict=True):
                r.rerank_score = s
                r.score = s
            results.sort(key=lambda r: r.score, reverse=True)
            timings["rerank_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        return RetrievalResult(query=query, mode=mode, chunks=results[:k], timings_ms=timings)
