"""Integration test against PostgreSQL + pgvector. Runs when DOCSPILOT_TEST_PG_URL is set (CI does this)."""

import asyncio
import os

import pytest
from sqlalchemy import text

from docspilot.service import build_services
from docspilot.sources import load_sources
from docspilot.store import Store

PG_URL = os.environ.get("DOCSPILOT_TEST_PG_URL")
pytestmark = pytest.mark.skipif(not PG_URL, reason="DOCSPILOT_TEST_PG_URL not set")


@pytest.fixture
def pg_settings(settings):
    store = Store(PG_URL)
    with store.engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS index_runs, chunks, pages, sources, meta CASCADE"))
    store.engine.dispose()
    return settings.model_copy(update={"database_url": PG_URL})


def test_pgvector_index_and_search(pg_settings):
    services = build_services(pg_settings)
    source = load_sources(pg_settings.sources_path)[0]
    stats = asyncio.run(services.indexer().index_source(source))
    assert stats.added == 4

    with services.store.engine.connect() as conn:
        index = conn.execute(
            text("SELECT indexdef FROM pg_indexes WHERE indexname = 'chunks_embedding_hnsw'")
        ).scalar()
        assert "hnsw" in index and "vector_cosine_ops" in index

    dense = services.retriever.search("allow browsers on other origins (CORS)", k=3, mode="dense")
    assert dense.chunks and dense.chunks[0].chunk.page_url.endswith("middleware.md")
    assert -1.0 <= dense.chunks[0].score <= 1.0

    hybrid = services.retriever.search("TestClient websocket_connect", k=3, mode="hybrid")
    assert hybrid.chunks[0].chunk.page_url.endswith("guide/testing.md")

    again = asyncio.run(services.indexer().index_source(source))
    assert again.unchanged == 4 and again.chunks_embedded == 0
