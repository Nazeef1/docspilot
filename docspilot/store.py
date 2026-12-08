"""Persistence: sources, pages, chunks (with embeddings) and indexing runs.

PostgreSQL + pgvector is the production backend (HNSW cosine index). SQLite works for tests and
small local experiments: embeddings are stored as float32 blobs and searched with numpy.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from typing import Any

import numpy as np
from sqlalchemy import (
    JSON,
    Column,
    DateTime,
    Engine,
    ForeignKey,
    Integer,
    LargeBinary,
    MetaData,
    String,
    Table,
    Text,
    TypeDecorator,
    create_engine,
    delete,
    event,
    func,
    insert,
    select,
    text,
    update,
)


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.UTC).replace(tzinfo=None)


class EmbeddingType(TypeDecorator):
    """pgvector ``vector(dim)`` on PostgreSQL, float32 bytes elsewhere."""

    impl = LargeBinary
    cache_ok = True

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def load_dialect_impl(self, dialect):
        if dialect.name == "postgresql":
            from pgvector.sqlalchemy import Vector

            return dialect.type_descriptor(Vector(self.dim))
        return dialect.type_descriptor(LargeBinary())

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        arr = np.asarray(value, dtype=np.float32)
        return arr if dialect.name == "postgresql" else arr.tobytes()

    def process_result_value(self, value, dialect):
        if value is None:
            return None
        if dialect.name == "postgresql":
            return np.asarray(value, dtype=np.float32)
        return np.frombuffer(value, dtype=np.float32)


def build_tables(dim: int) -> tuple[MetaData, dict[str, Table]]:
    md = MetaData()
    sources = Table(
        "sources",
        md,
        Column("id", Integer, primary_key=True),
        Column("name", String(100), unique=True, nullable=False),
        Column("created_at", DateTime, nullable=False, default=utcnow),
    )
    pages = Table(
        "pages",
        md,
        Column("id", Integer, primary_key=True),
        Column(
            "source_id", Integer, ForeignKey("sources.id", ondelete="CASCADE"), nullable=False, index=True
        ),
        Column("url", String(1000), unique=True, nullable=False),
        Column("title", String(500), nullable=False),
        Column("content_hash", String(64), nullable=False),
        Column("etag", String(300)),
        Column("last_modified", String(100)),
        Column("missing_count", Integer, nullable=False, default=0),
        Column("fetched_at", DateTime, nullable=False),
        Column("indexed_at", DateTime, nullable=False),
    )
    chunks = Table(
        "chunks",
        md,
        Column("id", Integer, primary_key=True),
        Column("page_id", Integer, ForeignKey("pages.id", ondelete="CASCADE"), nullable=False, index=True),
        Column("ord", Integer, nullable=False),
        Column("heading", String(1000), nullable=False),
        Column("anchor", String(300)),
        Column("text", Text, nullable=False),
        Column("text_hash", String(64), nullable=False, index=True),
        Column("embedding", EmbeddingType(dim), nullable=False),
    )
    runs = Table(
        "index_runs",
        md,
        Column("id", Integer, primary_key=True),
        Column("source_id", Integer, ForeignKey("sources.id", ondelete="CASCADE"), nullable=False),
        Column("started_at", DateTime, nullable=False),
        Column("finished_at", DateTime),
        Column("stats", JSON),
    )
    meta = Table(
        "meta",
        md,
        Column("key", String(100), primary_key=True),
        Column("value", Text, nullable=False),
    )
    return md, {"sources": sources, "pages": pages, "chunks": chunks, "index_runs": runs, "meta": meta}


@dataclass
class PageRecord:
    id: int
    url: str
    title: str
    content_hash: str
    etag: str | None
    last_modified: str | None
    missing_count: int


@dataclass
class ChunkRecord:
    id: int
    page_id: int
    url: str  # page URL with #anchor when the section has one
    page_url: str
    title: str
    heading: str
    text: str

    def contextual_text(self) -> str:
        return f"{self.heading}\n\n{self.text}"


@dataclass
class NewChunk:
    ord: int
    heading: str
    anchor: str | None
    text: str
    text_hash: str
    embedding: np.ndarray


class Store:
    def __init__(self, url: str, dim: int = 384):
        self.engine: Engine = create_engine(url, pool_pre_ping=True)
        self.dim = dim
        self.is_pg = self.engine.dialect.name == "postgresql"
        self.metadata, self.t = build_tables(dim)
        if self.engine.dialect.name == "sqlite":

            @event.listens_for(self.engine, "connect")
            def _fk(dbapi_conn, _):  # pragma: no cover - trivial
                dbapi_conn.execute("PRAGMA foreign_keys = ON")

        self._dense_cache: tuple[str, np.ndarray, list[int]] | None = None

    # ------------------------------------------------------------------ schema
    def init_schema(self) -> None:
        with self.engine.begin() as conn:
            if self.is_pg:
                conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            self.metadata.create_all(conn)
            if self.is_pg:
                conn.execute(
                    text(
                        "CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw "
                        "ON chunks USING hnsw (embedding vector_cosine_ops)"
                    )
                )

    # ------------------------------------------------------------------ meta / versioning
    def get_meta(self, key: str) -> str | None:
        with self.engine.connect() as conn:
            return conn.execute(select(self.t["meta"].c.value).where(self.t["meta"].c.key == key)).scalar()

    def set_meta(self, key: str, value: str, conn=None) -> None:
        m = self.t["meta"]

        def _do(c):
            if c.execute(select(m.c.key).where(m.c.key == key)).first():
                c.execute(update(m).where(m.c.key == key).values(value=value))
            else:
                c.execute(insert(m).values(key=key, value=value))

        if conn is not None:
            _do(conn)
        else:
            with self.engine.begin() as c:
                _do(c)

    def index_version(self) -> str:
        return self.get_meta("index_version") or "0"

    def bump_index_version(self) -> str:
        new = str(int(self.index_version()) + 1)
        self.set_meta("index_version", new)
        return new

    # ------------------------------------------------------------------ sources / pages
    def upsert_source(self, name: str) -> int:
        s = self.t["sources"]
        with self.engine.begin() as conn:
            row = conn.execute(select(s.c.id).where(s.c.name == name)).first()
            if row:
                return row[0]
            return conn.execute(
                insert(s).values(name=name, created_at=utcnow()).returning(s.c.id)
            ).scalar_one()

    def pages_for_source(self, source_id: int) -> dict[str, PageRecord]:
        p = self.t["pages"]
        with self.engine.connect() as conn:
            rows = conn.execute(
                select(
                    p.c.id,
                    p.c.url,
                    p.c.title,
                    p.c.content_hash,
                    p.c.etag,
                    p.c.last_modified,
                    p.c.missing_count,
                ).where(p.c.source_id == source_id)
            ).all()
        return {r.url: PageRecord(*r) for r in rows}

    def chunk_embeddings_by_hash(self, page_id: int) -> dict[str, np.ndarray]:
        c = self.t["chunks"]
        with self.engine.connect() as conn:
            rows = conn.execute(select(c.c.text_hash, c.c.embedding).where(c.c.page_id == page_id)).all()
        return {h: e for h, e in rows}

    def save_page(
        self,
        source_id: int,
        url: str,
        title: str,
        content_hash: str,
        etag: str | None,
        last_modified: str | None,
        chunks: list[NewChunk],
        page_id: int | None = None,
    ) -> int:
        """Insert or replace a page and all of its chunks in one transaction."""
        p, c = self.t["pages"], self.t["chunks"]
        now = utcnow()
        values = dict(
            title=title[:500],
            content_hash=content_hash,
            etag=etag,
            last_modified=last_modified,
            missing_count=0,
            fetched_at=now,
            indexed_at=now,
        )
        with self.engine.begin() as conn:
            if page_id is None:
                page_id = conn.execute(
                    insert(p).values(source_id=source_id, url=url, **values).returning(p.c.id)
                ).scalar_one()
            else:
                conn.execute(update(p).where(p.c.id == page_id).values(**values))
                conn.execute(delete(c).where(c.c.page_id == page_id))
            if chunks:
                conn.execute(
                    insert(c),
                    [
                        dict(
                            page_id=page_id,
                            ord=ch.ord,
                            heading=ch.heading[:1000],
                            anchor=ch.anchor,
                            text=ch.text,
                            text_hash=ch.text_hash,
                            embedding=ch.embedding,
                        )
                        for ch in chunks
                    ],
                )
        return page_id

    def touch_page(self, page_id: int, etag: str | None = None, last_modified: str | None = None) -> None:
        p = self.t["pages"]
        values: dict[str, Any] = {"fetched_at": utcnow(), "missing_count": 0}
        if etag is not None:
            values["etag"] = etag
        if last_modified is not None:
            values["last_modified"] = last_modified
        with self.engine.begin() as conn:
            conn.execute(update(p).where(p.c.id == page_id).values(**values))

    def mark_missing(self, page_id: int) -> int:
        p = self.t["pages"]
        with self.engine.begin() as conn:
            conn.execute(update(p).where(p.c.id == page_id).values(missing_count=p.c.missing_count + 1))
            return conn.execute(select(p.c.missing_count).where(p.c.id == page_id)).scalar_one()

    def delete_page(self, page_id: int) -> None:
        with self.engine.begin() as conn:
            conn.execute(delete(self.t["chunks"]).where(self.t["chunks"].c.page_id == page_id))
            conn.execute(delete(self.t["pages"]).where(self.t["pages"].c.id == page_id))

    # ------------------------------------------------------------------ runs
    def start_run(self, source_id: int) -> int:
        r = self.t["index_runs"]
        with self.engine.begin() as conn:
            return conn.execute(
                insert(r).values(source_id=source_id, started_at=utcnow()).returning(r.c.id)
            ).scalar_one()

    def finish_run(self, run_id: int, stats: dict[str, Any]) -> None:
        r = self.t["index_runs"]
        with self.engine.begin() as conn:
            conn.execute(update(r).where(r.c.id == run_id).values(finished_at=utcnow(), stats=stats))

    def source_overview(self) -> list[dict[str, Any]]:
        s, p, c, r = self.t["sources"], self.t["pages"], self.t["chunks"], self.t["index_runs"]
        with self.engine.connect() as conn:
            out = []
            for src in conn.execute(select(s.c.id, s.c.name)).all():
                n_pages = conn.execute(
                    select(func.count()).select_from(p).where(p.c.source_id == src.id)
                ).scalar()
                n_chunks = conn.execute(
                    select(func.count())
                    .select_from(c.join(p, c.c.page_id == p.c.id))
                    .where(p.c.source_id == src.id)
                ).scalar()
                last = conn.execute(
                    select(r.c.started_at, r.c.finished_at, r.c.stats)
                    .where(r.c.source_id == src.id)
                    .order_by(r.c.id.desc())
                    .limit(1)
                ).first()
                out.append(
                    {
                        "name": src.name,
                        "pages": n_pages,
                        "chunks": n_chunks,
                        "last_run": None
                        if last is None
                        else {
                            "started_at": last.started_at.isoformat(),
                            "finished_at": last.finished_at.isoformat() if last.finished_at else None,
                            "stats": last.stats
                            if isinstance(last.stats, dict)
                            else json.loads(last.stats or "{}"),
                        },
                    }
                )
            return out

    # ------------------------------------------------------------------ retrieval support
    def _chunk_select(self):
        c, p = self.t["chunks"], self.t["pages"]
        return select(c.c.id, c.c.page_id, c.c.anchor, p.c.url, p.c.title, c.c.heading, c.c.text).select_from(
            c.join(p, c.c.page_id == p.c.id)
        )

    @staticmethod
    def _record(row) -> ChunkRecord:
        url = f"{row.url}#{row.anchor}" if row.anchor else row.url
        return ChunkRecord(row.id, row.page_id, url, row.url, row.title, row.heading, row.text)

    def all_chunks(self) -> list[ChunkRecord]:
        with self.engine.connect() as conn:
            rows = conn.execute(self._chunk_select().order_by(self.t["chunks"].c.id)).all()
        return [self._record(r) for r in rows]

    def get_chunks(self, ids: list[int]) -> dict[int, ChunkRecord]:
        if not ids:
            return {}
        with self.engine.connect() as conn:
            rows = conn.execute(self._chunk_select().where(self.t["chunks"].c.id.in_(ids))).all()
        return {r.id: self._record(r) for r in rows}

    def next_chunks(self, ids: list[int]) -> dict[int, ChunkRecord]:
        """Map each chunk id to the chunk that follows it on the same page (if any)."""
        if not ids:
            return {}
        c = self.t["chunks"]
        base = c.alias("base")
        stmt = (
            self._chunk_select()
            .add_columns(base.c.id.label("base_id"))
            .join(base, (base.c.page_id == c.c.page_id) & (c.c.ord == base.c.ord + 1))
            .where(base.c.id.in_(ids))
        )
        with self.engine.connect() as conn:
            rows = conn.execute(stmt).all()
        return {r.base_id: self._record(r) for r in rows}

    def dense_search(self, query_vec: np.ndarray, k: int) -> list[tuple[int, float]]:
        """Return (chunk_id, cosine similarity) for the k nearest chunks."""
        q = np.asarray(query_vec, dtype=np.float32)
        if self.is_pg:
            literal = "[" + ",".join(f"{x:.6f}" for x in q.tolist()) + "]"
            with self.engine.connect() as conn:
                conn.execute(text(f"SET LOCAL hnsw.ef_search = {max(40, int(k) * 2)}"))
                rows = conn.execute(
                    text(
                        "SELECT id, 1 - (embedding <=> CAST(:q AS vector)) AS score FROM chunks "
                        "ORDER BY embedding <=> CAST(:q AS vector) LIMIT :k"
                    ),
                    {"q": literal, "k": k},
                ).all()
            return [(r.id, float(r.score)) for r in rows]

        version = self.index_version()
        if self._dense_cache is None or self._dense_cache[0] != version:
            c = self.t["chunks"]
            with self.engine.connect() as conn:
                rows = conn.execute(select(c.c.id, c.c.embedding).order_by(c.c.id)).all()
            ids = [r.id for r in rows]
            matrix = (
                np.stack([r.embedding for r in rows]) if rows else np.zeros((0, self.dim), dtype=np.float32)
            )
            self._dense_cache = (version, matrix, ids)
        _, matrix, ids = self._dense_cache
        if not ids:
            return []
        sims = matrix @ q
        top = np.argsort(-sims)[:k]
        return [(ids[i], float(sims[i])) for i in top]

    def counts(self) -> dict[str, int]:
        with self.engine.connect() as conn:
            return {
                name: conn.execute(select(func.count()).select_from(self.t[name])).scalar()
                for name in ("sources", "pages", "chunks")
            }
