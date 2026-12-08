import asyncio

import pytest

from docspilot.retrieval import BM25Index, HybridRetriever, reciprocal_rank_fusion, tokenize
from docspilot.service import build_services
from docspilot.sources import load_sources


def test_tokenizer_splits_identifiers():
    toks = tokenize("Use response_model with HTTPException and the TestClient")
    assert {
        "response_model",
        "response",
        "model",
        "httpexception",
        "http",
        "exception",
        "testclient",
        "test",
    } <= set(toks)
    assert "the" not in toks and "with" not in toks


def test_bm25_ranks_exact_identifier_first():
    idx = BM25Index(
        [
            (1, "Middleware runs for every request"),
            (2, "Use CORSMiddleware to allow other origins"),
            (3, "CORS lets browsers call APIs on other domains; configure CORSMiddleware allow_origins"),
        ]
    )
    ranked = [doc for doc, _ in idx.search("CORSMiddleware allow_origins", k=3)]
    # doc 1 still matches through the identifier part "middleware", but ranks last
    assert ranked == [3, 2, 1]
    assert idx.search("nonexistentterm", k=3) == []


def test_reciprocal_rank_fusion():
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]], k=60)
    assert [d for d, _ in fused][:2] == [1, 3]
    assert {d for d, _ in fused} == {1, 2, 3, 4}


class ReverseReranker:
    name = "reverse"

    def score(self, query, documents):
        return [float(-i) if "WebSocket" not in d else 100.0 for i, d in enumerate(documents)]


@pytest.fixture
def indexed(settings):
    services = build_services(settings)
    source = load_sources(settings.sources_path)[0]
    asyncio.run(services.indexer().index_source(source))
    return services


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_search_modes_find_relevant_page(indexed, mode):
    result = indexed.retriever.search("How do I allow other origins with CORS middleware?", k=3, mode=mode)
    assert result.mode == mode
    assert result.chunks[0].chunk.page_url == "https://docs.example.com/middleware.md"
    assert result.chunks[0].chunk.url == "https://docs.example.com/middleware.md#cors"


def test_rerank_mode_uses_reranker_and_falls_back_without_one(indexed):
    plain = indexed.retriever.search("testing", k=3, mode="hybrid_rerank")
    assert plain.mode == "hybrid"  # no reranker configured
    retriever = HybridRetriever(indexed.store, indexed.embedder, ReverseReranker())
    result = retriever.search("how to test", k=3, mode="hybrid_rerank")
    assert result.mode == "hybrid_rerank" and "rerank_ms" in result.timings_ms
    assert "WebSocket" in result.chunks[0].chunk.contextual_text()
    assert result.chunks[0].rerank_score == 100.0


def test_invalid_mode(indexed):
    with pytest.raises(ValueError):
        indexed.retriever.search("x", mode="magic")


def test_bm25_index_refreshes_when_index_version_changes(indexed, docs_dir, settings):
    retriever = indexed.retriever
    assert not retriever.search("zebrafish", k=3, mode="bm25").chunks
    (docs_dir / "new.md").write_text("# Zebrafish\n\nZebrafish configuration options.", encoding="utf-8")
    asyncio.run(indexed.indexer().index_source(load_sources(settings.sources_path)[0]))
    hits = retriever.search("zebrafish", k=3, mode="bm25").chunks
    assert hits and hits[0].chunk.title == "Zebrafish"
