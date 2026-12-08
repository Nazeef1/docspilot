from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = _REPO_ROOT if (_REPO_ROOT / "sources.yaml").is_file() else Path.cwd()


class Settings(BaseSettings):
    """Runtime configuration; every field can be set with a DOCSPILOT_* environment variable."""

    model_config = SettingsConfigDict(env_prefix="DOCSPILOT_", env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://docspilot:docspilot@localhost:5432/docspilot"
    sources_path: Path = PROJECT_ROOT / "sources.yaml"

    # LLM (any OpenAI-compatible chat completions endpoint; Groq by default)
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("DOCSPILOT_LLM_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY"),
    )
    llm_model: str = "openai/gpt-oss-120b"
    judge_model: str | None = None  # model used by the faithfulness judge; defaults to llm_model
    llm_temperature: float = 0.0
    llm_timeout_s: float = 60.0
    max_answer_tokens: int = 2000  # includes the hidden reasoning of reasoning models
    # reasoning models (gpt-oss): low|medium|high; set to an empty string for models without the option
    llm_reasoning_effort: str | None = "low"

    def llm_extra_args(self) -> dict:
        return {"reasoning_effort": self.llm_reasoning_effort} if self.llm_reasoning_effort else {}

    # Embeddings and re-ranking (local ONNX models via fastembed)
    embedder: str = "fastembed"  # "fastembed" or "hash" (tests / offline)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    reranker: str = "cross-encoder"  # "cross-encoder" or "none"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    # Retrieval
    retrieval_mode: str = "hybrid_rerank"  # bm25 | dense | hybrid | hybrid_rerank
    candidates_per_retriever: int = 40
    rerank_candidates: int = 25
    rerank_max_chars: int = 1000
    # chunks shorter than this get the next chunk of the same page appended before generation (0 = off)
    expand_below_chars: int = 1200
    top_k: int = 5
    rrf_k: int = 60

    # Chunking
    chunk_target_tokens: int = 350
    chunk_max_tokens: int = 500
    chunk_overlap_tokens: int = 60

    # Crawling
    crawl_concurrency: int = 4
    crawl_delay_s: float = 0.1
    crawl_timeout_s: float = 20.0
    user_agent: str = "DocsPilotBot/0.1 (+https://github.com/Nazeef1/docspilot)"
    delete_after_missing_runs: int = 2

    admin_token: str | None = None  # required for POST /api/index when set
    cors_origins: list[str] = ["*"]


@lru_cache
def get_settings() -> Settings:
    return Settings()
