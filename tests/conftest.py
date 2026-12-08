from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from docspilot.config import Settings
from docspilot.embeddings import HashingEmbedder

FIXTURE_DOCS = Path(__file__).parent / "fixtures" / "docs"


class CountingEmbedder(HashingEmbedder):
    """Hashing embedder that records how many texts it embedded (to verify incremental indexing)."""

    def __init__(self, dim: int = 384):
        super().__init__(dim)
        self.embedded = 0

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        self.embedded += len(texts)
        return super().embed_documents(texts)


class FakeLLM:
    """OpenAI-compatible stand-in that returns scripted message contents (strings or dicts as JSON)."""

    def __init__(self, replies: list):
        self.replies = list(replies)
        self.requests: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        if not self.replies:
            raise AssertionError("FakeLLM ran out of replies")
        reply = self.replies.pop(0)
        content = reply if isinstance(reply, str) else json.dumps(reply)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=SimpleNamespace(prompt_tokens=50, completion_tokens=10),
        )


@pytest.fixture
def docs_dir(tmp_path) -> Path:
    target = tmp_path / "docs"
    shutil.copytree(FIXTURE_DOCS, target)
    return target


@pytest.fixture
def settings(tmp_path, docs_dir) -> Settings:
    sources = tmp_path / "sources.yaml"
    sources.write_text(
        f"sources:\n  - name: tiny\n    type: local\n    path: {docs_dir.as_posix()}\n    base_url: https://docs.example.com/\n",
        encoding="utf-8",
    )
    return Settings(
        database_url=f"sqlite:///{(tmp_path / 'docspilot.sqlite').as_posix()}",
        sources_path=sources,
        embedder="hash",
        reranker="none",
        llm_api_key="test-key",
        chunk_target_tokens=80,
        chunk_max_tokens=120,
    )
