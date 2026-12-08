"""FastAPI service."""

from __future__ import annotations

import logging
import secrets
from contextlib import asynccontextmanager
from importlib import resources

from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from . import __version__
from .config import get_settings
from .retrieval import MODES
from .service import AskResponse, Services, SourceChunk, build_services, sources_from
from .sources import load_sources

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger(__name__)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    mode: str | None = Field(default=None, description=f"one of {MODES}")
    k: int | None = Field(default=None, ge=1, le=20)


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=2000)
    mode: str = "hybrid_rerank"
    k: int = Field(default=5, ge=1, le=50)


class SearchResponse(BaseModel):
    query: str
    mode: str
    results: list[SourceChunk]
    timings_ms: dict[str, float]


def create_app(services: Services | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.services = services or build_services(get_settings())
        app.state.indexing = False
        yield
        app.state.services.store.engine.dispose()

    app = FastAPI(title="DocsPilot", version=__version__, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware, allow_origins=get_settings().cors_origins, allow_methods=["*"], allow_headers=["*"]
    )

    def svc(request: Request) -> Services:
        return request.app.state.services

    def check_mode(mode: str | None) -> None:
        if mode is not None and mode not in MODES:
            raise HTTPException(422, f"mode must be one of {MODES}")

    @app.get("/health")
    def health(request: Request):
        s = svc(request)
        return {
            "status": "ok",
            "version": __version__,
            "index": s.store.counts(),
            "index_version": s.store.index_version(),
            "llm": "ready" if s.generator else f"disabled: {s.generator_error}",
            "embedder": s.embedder.name,
            "reranker": s.retriever.reranker.name if s.retriever.reranker else None,
        }

    @app.post("/api/ask", response_model=AskResponse)
    async def ask(body: AskRequest, request: Request):
        s = svc(request)
        check_mode(body.mode)
        if s.generator is None:
            raise HTTPException(503, s.generator_error or "LLM is not configured")
        return await run_in_threadpool(s.ask, body.question.strip(), body.mode, body.k)

    @app.post("/api/search", response_model=SearchResponse)
    async def search(body: SearchRequest, request: Request):
        s = svc(request)
        check_mode(body.mode)
        result = await run_in_threadpool(s.retriever.search, body.query, body.k, body.mode)
        return SearchResponse(
            query=body.query, mode=result.mode, results=sources_from(result), timings_ms=result.timings_ms
        )

    @app.get("/api/sources")
    def sources(request: Request):
        return {"sources": svc(request).store.source_overview()}

    @app.post("/api/index", status_code=202)
    async def reindex(
        request: Request,
        background: BackgroundTasks,
        source: str | None = None,
        x_admin_token: str | None = Header(default=None),
    ):
        s = svc(request)
        token = s.settings.admin_token
        if not token or not x_admin_token or not secrets.compare_digest(token, x_admin_token):
            raise HTTPException(401, "missing or invalid X-Admin-Token (set DOCSPILOT_ADMIN_TOKEN to enable)")
        if request.app.state.indexing:
            raise HTTPException(409, "an indexing run is already in progress")
        configs = load_sources(s.settings.sources_path, only=[source] if source else None)

        async def run() -> None:
            request.app.state.indexing = True
            try:
                indexer = s.indexer()
                for cfg in configs:
                    await indexer.index_source(cfg)
            except Exception:
                log.exception("background indexing failed")
            finally:
                request.app.state.indexing = False

        background.add_task(run)
        return {"status": "started", "sources": [c.name for c in configs]}

    @app.get("/", response_class=HTMLResponse)
    def index():
        return resources.files("docspilot").joinpath("static/index.html").read_text(encoding="utf-8")

    return app


app = create_app()
