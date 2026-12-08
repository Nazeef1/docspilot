import asyncio

import pytest
from conftest import FakeLLM
from fastapi.testclient import TestClient

from docspilot.api import create_app
from docspilot.cli import DEFAULT_GOLDEN
from docspilot.evals import GoldenItem, eval_answers, eval_retrieval, load_golden, retrieval_metrics
from docspilot.generator import normalize_citations
from docspilot.service import build_services
from docspilot.sources import load_sources


def indexed_services(settings, replies=None):
    services = build_services(settings, llm_client=FakeLLM(replies or []))
    asyncio.run(services.indexer().index_source(load_sources(settings.sources_path)[0]))
    return services


def test_normalize_citations():
    text, cited = normalize_citations("Use X [2, 1]. Also Y [7] and Z [1] .", n_sources=3)
    assert text == "Use X [2][1]. Also Y and Z [1]."
    assert cited == [2, 1]


def test_ask_returns_answer_with_citations(settings):
    services = indexed_services(
        settings, [{"answer": "Add `CORSMiddleware` with `allow_origins` [1].", "answerable": True}]
    )
    resp = services.ask("How do I enable CORS?", mode="hybrid", k=3)
    assert resp.answerable and resp.error is None
    assert resp.citations[0].id == 1
    assert resp.citations[0].url == resp.sources[0].url
    assert resp.sources[0].cited and not any(s.cited for s in resp.sources[1:])
    prompt = services.generator.client.requests[0]["messages"][1]["content"]
    assert prompt.startswith("Sources:") and "[1] " in prompt and "Question: How do I enable CORS?" in prompt


def test_expand_context_appends_next_chunk_of_same_page(settings):
    services = indexed_services(settings)
    chunks = services.retriever.search("How do I allow other origins with CORS?", k=1, mode="bm25").chunks
    first = chunks[0].chunk
    nxt = services.store.next_chunks([first.id]).get(first.id)
    expanded = services.expand_context(chunks)[0].chunk
    if nxt is None:
        assert expanded.text == first.text
    else:
        assert expanded.text.startswith(first.text) and nxt.text[:40] in expanded.text
        assert nxt.page_id == first.page_id
    # disabled when the threshold is 0
    services.settings = services.settings.model_copy(update={"expand_below_chars": 0})
    assert services.expand_context(chunks)[0].chunk.text == first.text


def test_next_chunks_follow_page_order(settings):
    services = indexed_services(settings)
    records = services.store.all_chunks()
    by_page: dict[int, list] = {}
    for r in records:
        by_page.setdefault(r.page_id, []).append(r)
    page_chunks = max(by_page.values(), key=len)
    assert len(page_chunks) >= 2
    nxt = services.store.next_chunks([c.id for c in page_chunks])
    assert nxt[page_chunks[0].id].id == page_chunks[1].id
    assert page_chunks[-1].id not in nxt


def test_generator_retries_on_invalid_json(settings):
    services = indexed_services(
        settings, ["Sure! CORS is easy.", '```json\n{"answer": "Use it [1].", "answerable": true}\n```']
    )
    resp = services.ask("How do I enable CORS?", mode="hybrid", k=3)
    assert resp.answer == "Use it [1]." and resp.usage.llm_calls == 2


def test_unanswerable_and_uncited_answers(settings):
    services = indexed_services(settings, [{"answer": "The docs don't cover this.", "answerable": False}])
    resp = services.ask("What is the airspeed of a swallow?", mode="hybrid", k=3)
    assert not resp.answerable and resp.citations == []


def test_api_endpoints(settings, monkeypatch):
    services = indexed_services(settings, [{"answer": "Use TestClient [1].", "answerable": True}])
    services.settings = services.settings.model_copy(update={"admin_token": "s3cret"})
    with TestClient(create_app(services)) as client:
        health = client.get("/health").json()
        assert health["status"] == "ok" and health["index"]["pages"] == 4 and health["llm"] == "ready"

        search = client.post("/api/search", json={"query": "websocket test", "mode": "bm25", "k": 2}).json()
        assert len(search["results"]) == 2 and search["mode"] == "bm25"

        ask = client.post("/api/ask", json={"question": "How do I test my app?", "mode": "hybrid"}).json()
        assert ask["answer"] == "Use TestClient [1]." and ask["citations"]

        assert client.post("/api/ask", json={"question": "hello?", "mode": "nope"}).status_code == 422
        assert client.post("/api/index").status_code == 401
        assert client.post("/api/index", headers={"X-Admin-Token": "wrong"}).status_code == 401
        assert client.post("/api/index", headers={"X-Admin-Token": "s3cret"}).status_code == 202

        sources = client.get("/api/sources").json()["sources"]
        assert sources[0]["name"] == "tiny" and sources[0]["last_run"]["stats"]["source"] == "tiny"
        assert "DocsPilot" in client.get("/").text


def test_api_without_llm_key(settings):
    services = indexed_services(settings)
    services.generator, services.generator_error = None, "No LLM API key configured."
    with TestClient(create_app(services)) as client:
        assert client.post("/api/ask", json={"question": "anything?"}).status_code == 503
        assert client.post("/api/search", json={"query": "cors"}).status_code == 200


def test_retrieval_metrics():
    m = retrieval_metrics(
        ["https://a/x#s", "https://a/y/", "https://a/z"], ["https://a/y", "https://a/q"], k=2
    )
    assert m == {"recall_at_k": 0.5, "hit_at_k": 1.0, "mrr_at_10": 0.5}
    assert retrieval_metrics(["https://a/x"], ["https://a/q"], k=5)["mrr_at_10"] == 0.0


def test_golden_set_file():
    items = load_golden(DEFAULT_GOLDEN)
    assert len(items) >= 60
    assert all(
        i.relevant and all(u.startswith("https://fastapi.tiangolo.com/") for u in i.relevant) for i in items
    )


def test_eval_retrieval_and_answers(settings):
    items = [
        GoldenItem(
            id="t1",
            question="How do I allow other origins with CORS?",
            relevant=["https://docs.example.com/middleware.md"],
        ),
    ]
    replies = [
        {"answer": "Use CORSMiddleware [1].", "answerable": True},  # answer
        {"statements": ["CORSMiddleware allows other origins.", "It makes coffee."]},  # judge: statements
        {
            "verdicts": [{"statement": "a", "supported": True}, {"statement": "b", "supported": False}]
        },  # judge
    ]
    services = indexed_services(settings, replies)
    retrieval = eval_retrieval(services.retriever, items, modes=["bm25", "hybrid"], k=3)
    assert retrieval["modes"]["hybrid"]["hit_at_k"] == 1.0
    answers = eval_answers(services, items, modes=["hybrid"], k=3)
    assert answers["modes"]["hybrid"]["faithfulness"] == 0.5
    assert answers["modes"]["hybrid"]["citation_rate"] == 1.0


@pytest.mark.parametrize("bad", ["", "x"])
def test_ask_validation(settings, bad):
    services = indexed_services(settings)
    with TestClient(create_app(services)) as client:
        assert client.post("/api/ask", json={"question": bad}).status_code == 422


def test_provider_errors_are_skipped(settings):
    from docspilot.evals import is_provider_error

    assert is_provider_error("LLM request failed: RateLimitError: Error code: 429")
    assert not is_provider_error("judge returned invalid JSON")
    items = [GoldenItem(id="t1", question="How do I allow other origins with CORS?", relevant=["x"])]
    services = indexed_services(settings)

    class Resp:
        answer, answerable, citations, sources = "", False, [], []
        error = "LLM request failed: RateLimitError: tokens per day"

    services.ask = lambda *a, **k: Resp()
    report = eval_answers(services, items, modes=["hybrid"], k=3)
    m = report["modes"]["hybrid"]
    assert m["evaluated"] == 0 and m["skipped_provider_errors"] == 1
    assert report["records"][0]["skipped"]
