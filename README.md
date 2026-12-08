# DocsPilot

**A RAG assistant for developer documentation. Ask a question, get an answer grounded in the docs, with inline citations that deep-link to the exact section.**

DocsPilot crawls documentation sites and splits pages into heading-aware chunks. It indexes them for hybrid retrieval: BM25 plus dense embeddings in PostgreSQL/pgvector, fused with Reciprocal Rank Fusion and re-ranked by a cross-encoder. An LLM then answers using only the retrieved sources and cites them inline. A nightly incremental re-crawl keeps the index fresh, and only pages that actually changed get re-embedded.

```
                        ┌──────────── nightly / on demand ────────────┐
 docs site ─► crawler ─►│ extract ─► chunk (heading-aware) ─► embed   │─► PostgreSQL + pgvector
 (sitemap,    robots,   │ unchanged page? skip · unchanged chunk? reuse│    (HNSW cosine index)
  links)      ETags     └─────────────────────────────────────────────┘
                                                                              │
 question ─► BM25 (in-memory, code-aware tokens) ──┐                          │
          └► dense (bge-small, pgvector HNSW) ─────┴► RRF ─► cross-encoder ─► top-5 ─► LLM ─► answer [1][2]
```

![DocsPilot answering "How do I add CORS to my app so my React frontend can call it?" with inline citations and the re-ranked sources](docs/img/ui.png)

<sub>Screenshot of the local web UI. This run used `openai/gpt-oss-20b`; the default model is `openai/gpt-oss-120b`.</sub>

## Results

Measured on the 70-question golden set (`evals/golden.yaml`) over the FastAPI documentation (150 pages, 2,878 chunks). These are retrieval metrics at k=5: a hit means a chunk from one of the question's relevant pages was retrieved.

| retrieval mode | Recall@5 | Hit@5 | MRR@10 | avg latency |
|---|---|---|---|---|
| BM25 only | 0.779 | 0.786 | 0.709 | 13 ms |
| dense only (pgvector) | 0.829 | 0.843 | 0.752 | 26 ms |
| hybrid (BM25 + dense, RRF) | 0.871 | 0.886 | 0.758 | 39 ms |
| **hybrid + cross-encoder re-rank** | **0.914** | **0.929** | **0.846** | 2.3 s |

Latency was measured on a laptop CPU, which spends most of the re-rank step running 25 cross-encoder passes. Lower `DOCSPILOT_RERANK_CANDIDATES` or use a GPU to cut it.

Incremental indexing on the same corpus:

| run | pages re-embedded | chunks embedded | time |
|---|---|---|---|
| first crawl | 150 | 2,878 | 12 min |
| re-crawl, nothing changed | 0 | 0 | 44 s (fetch + hash only) |
| re-crawl after 22 pages changed | 22 | 1,317 (26 reused) | 5 min |

Reproduce with `docspilot eval retrieval`.

Answer quality, using `openai/gpt-oss-120b` on Groq as both generator and judge, on 20 evenly spaced golden questions (`docspilot eval answers --modes hybrid_rerank --limit 20`). The judge uses the RAGAS method: it breaks each answer into atomic statements and checks every statement against the retrieved sources.

| metric | first run | after the context fix |
|---|---|---|
| faithfulness, same 12 questions scored in both runs | 0.726 | **0.908** |
| faithfulness, all scored questions | 0.752 (19 questions) | 0.915 (13 questions) |
| answers with citations | 100% | 100% |
| a relevant page among the sources | 100% | 100% |

Reading the low-scoring answers from the first run showed one main cause. Retrieval sometimes returned only a section's short introduction, without the code example that follows it, and the model then filled in the example from its own knowledge. Short chunks are now sent to the model together with the next chunk of the same page (see Features). On the questions scored in both runs, the biggest gains were on HTTP Basic auth (0.00 → 1.00) and password login (0.10 → 1.00).

The second run covers fewer questions because the free tier's 200K tokens a day ran out after 15; the remaining 5 are reported as skipped, not scored. Run `docspilot eval answers` with a paid key to cover all 70.

## Features

- **Crawler** (`docspilot/crawler.py`). Pages are discovered from a sitemap or by link-following within allowed URL prefixes. It respects robots.txt, runs requests concurrently with a politeness delay, and makes conditional requests (`If-None-Match` / `If-Modified-Since`). Local Markdown/HTML folders work too.
- **Extraction** (`docspilot/extract.py`). It keeps the main content, headings with their anchor ids, fenced code blocks, lists and tables. It drops navigation, footers, header links and per-source boilerplate selectors. For tabbed code examples (one tab per Python version), only the first tab is kept.
- **Heading-aware chunking** (`docspilot/chunker.py`). Chunks follow the section structure and carry their heading path (`Tutorial > Path Parameters > Order matters`) and anchor. Code fences are never split unless oversized, and short tails overlap across chunk boundaries.
- **Incremental indexing** (`docspilot/indexer.py`):
  - an HTTP 304 means nothing to do
  - an unchanged content hash means nothing to re-embed
  - a changed page is re-chunked, and only chunks whose text changed are embedded (the rest reuse their stored vectors)
  - a page that returns 404 or goes missing for 2 runs is deleted

  Every run is recorded in `index_runs` with full statistics.
- **Hybrid retrieval** (`docspilot/retrieval.py`):
  - BM25 with a code-aware tokenizer (`response_model` → `response_model`, `response`, `model`; `HTTPException` → `httpexception`, `http`, `exception`)
  - dense search with `bge-small-en-v1.5` in pgvector (HNSW, cosine)
  - Reciprocal Rank Fusion
  - cross-encoder re-ranking (`ms-marco-MiniLM-L-6-v2`)

  All models run locally on CPU via ONNX (fastembed), so retrieval makes no API calls.
- **Grounded answers with citations** (`docspilot/generator.py`). The model answers only from the numbered sources, in JSON validated by Pydantic, and output that fails to parse is retried. Citation markers are normalized (`[1, 2]` → `[1][2]`), invalid ones are dropped, and each citation links to `page#section`. Retrieval ranks small, focused chunks, but a short chunk (often a section intro) is sent to the model with the next chunk of its page, so it also sees the example that follows the intro (`DOCSPILOT_EXPAND_BELOW_CHARS`).
- **Evaluation** (`docspilot/evals.py`):
  - retrieval: Recall@k, Hit@k and MRR@10 for each mode (an ablation)
  - answers: faithfulness, using the RAGAS method. An LLM judge extracts the atomic statements in an answer and checks each one against the retrieved context. Also reported: answer rate, citation rate and context hit rate.
- **FastAPI service and web UI**, a Docker image with both models baked in, and docker-compose with pgvector, the API, and a scheduler that re-indexes nightly.
- **CI.** Lint and tests run on every push, including an integration test on real pgvector. An eval workflow re-indexes the docs and gates on Recall@5 when retrieval, chunking, extraction, the prompt or the golden set change.

## Quick start (Docker)

```bash
cp .env.example .env            # add GROQ_API_KEY (free key at console.groq.com)
docker compose up --build       # Postgres+pgvector, indexer (first crawl ~10 min on CPU), API
open http://localhost:8000
```

The `indexer` service builds the index on first start and re-crawls every night at 02:00 UTC. Check progress with `docker compose logs -f indexer`.

## Local development

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev,models]"
docker compose up -d db                                # pgvector on localhost:5434
cp .env.example .env                                   # set GROQ_API_KEY

docspilot index                                        # crawl + index everything in sources.yaml
docspilot index                                        # run again: unchanged pages are skipped
docspilot search "optional query parameter" --mode hybrid_rerank
docspilot ask "How do I run code on startup and shutdown?"
docspilot serve --reload                               # http://127.0.0.1:8000
docspilot stats

pytest -q          # unit tests use SQLite, a hashing embedder and a scripted fake LLM
DOCSPILOT_TEST_PG_URL=postgresql+psycopg://docspilot:docspilot@localhost:5434/docspilot_test pytest -q
```

### Evaluations

```bash
docspilot eval retrieval                                 # all four modes, k=5 (no LLM)
docspilot eval answers --modes hybrid,hybrid_rerank      # faithfulness with and without re-ranking
docspilot eval answers --limit 20 --sleep 2              # 20 evenly spaced questions (free-tier rate limits)
```

Reports go to `reports/*.json`, with per-question retrieved pages, answers, statements and verdicts.

## Adding documentation sources

Edit `sources.yaml`:

```yaml
sources:
  - name: fastapi
    type: web
    sitemap: https://fastapi.tiangolo.com/sitemap.xml
    include_prefixes: ["https://fastapi.tiangolo.com/"]
    exclude_patterns: ["/release-notes/"]
    content_selector: article
  - name: my-project
    type: local
    path: ./docs
    base_url: https://example.com/docs/
```

A second source (Pydantic) is included but disabled. Enable it to grow the index and add realistic distractors.

## API

| method | path | description |
|---|---|---|
| `POST` | `/api/ask` | `{"question", "mode"?, "k"?}` returns the answer, citations, sources and timings |
| `POST` | `/api/search` | retrieval only, with any mode |
| `GET` | `/api/sources` | pages and chunks per source, plus last indexing run statistics |
| `POST` | `/api/index` | trigger a background re-index (needs the `X-Admin-Token` header) |
| `GET` | `/health` | index size, models, LLM readiness |

## Configuration

Environment variables (see `docspilot/config.py`):

| variable | default | |
|---|---|---|
| `GROQ_API_KEY` / `DOCSPILOT_LLM_API_KEY` | | key for the LLM endpoint |
| `DOCSPILOT_LLM_BASE_URL` | `https://api.groq.com/openai/v1` | any OpenAI-compatible endpoint |
| `DOCSPILOT_LLM_MODEL` | `openai/gpt-oss-120b` | |
| `DOCSPILOT_DATABASE_URL` | | PostgreSQL with pgvector (SQLite works for experiments) |
| `DOCSPILOT_RETRIEVAL_MODE` | `hybrid_rerank` | `bm25`, `dense`, `hybrid`, `hybrid_rerank` |
| `DOCSPILOT_TOP_K` | `5` | chunks passed to the LLM |
| `DOCSPILOT_CANDIDATES_PER_RETRIEVER` | `40` | BM25 and dense candidates before fusion |
| `DOCSPILOT_RERANK_CANDIDATES` | `25` | fused candidates scored by the cross-encoder |
| `DOCSPILOT_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | change together with `DOCSPILOT_EMBEDDING_DIM`, then `docspilot index --full` |
| `DOCSPILOT_RERANKER` | `cross-encoder` | `none` disables re-ranking |
| `DOCSPILOT_EXPAND_BELOW_CHARS` | `1200` | chunks shorter than this get the following chunk appended; `0` disables |
| `DOCSPILOT_LLM_REASONING_EFFORT` | `low` | for reasoning models; empty for models without the option |
| `DOCSPILOT_ADMIN_TOKEN` | | enables `POST /api/index` |

## Project layout

```
docspilot/
  crawler.py     sitemap / link-following crawler, robots.txt, conditional GET
  extract.py     HTML -> markdown-like text with heading anchors and code
  chunker.py     heading-aware chunking
  indexer.py     incremental indexing pipeline
  store.py       SQLAlchemy schema, pgvector column + HNSW index, dense search
  retrieval.py   BM25, RRF, cross-encoder re-ranking
  generator.py   grounded answers with citation validation
  evals.py       retrieval metrics and faithfulness judge
  api.py, cli.py
  prompts/answer.md
sources.yaml
evals/golden.yaml
```

## License

MIT
