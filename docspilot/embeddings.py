"""Text embedders for dense retrieval.

``FastEmbedEmbedder`` runs a sentence-embedding model locally through ONNX (no GPU, no API).
``HashingEmbedder`` needs no download; it is used in tests and CI.
"""

from __future__ import annotations

import hashlib
import logging
import re
from typing import Protocol

import numpy as np

log = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype(np.float32)


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class HashingEmbedder:
    """Feature-hashed bag of words + character trigrams. Deterministic and dependency free."""

    name = "hash"

    def __init__(self, dim: int = 1024):
        self.dim = dim

    def _tokens(self, text: str) -> list[str]:
        # split snake_case and camelCase identifiers so "order_items" matches "order items"
        text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text).lower().replace("_", " ")
        words = _TOKEN_RE.findall(text)
        feats = list(words)
        for w in words:
            stem = w[:-1] if len(w) > 3 and w.endswith("s") else w
            feats.append(f"s:{stem}")
            padded = f"#{w}#"
            feats.extend(f"c:{padded[i : i + 3]}" for i in range(len(padded) - 2))
        return feats

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in self._tokens(text):
            h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=8).digest(), "little")
            weight = 0.5 if tok.startswith("c:") else 1.0
            v[h % self.dim] += weight if (h >> 63) & 1 else -weight
        return v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _normalize(np.stack([self._vec(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


class FastEmbedEmbedder:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        from fastembed import TextEmbedding  # imported lazily: optional dependency

        self.name = f"fastembed:{model_name}"
        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        return _normalize(np.array(list(self._model.embed(texts, batch_size=64)), dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalize(np.array(list(self._model.query_embed(text)), dtype=np.float32))[0]


def get_embedder(kind: str, model_name: str, dim: int = 384) -> Embedder:
    """Build the configured embedder. The hashing embedder is sized to ``dim`` to fit the vector column."""
    if kind == "hash":
        return HashingEmbedder(dim)
    if kind == "fastembed":
        try:
            emb = FastEmbedEmbedder(model_name)
        except ImportError as e:
            raise RuntimeError("fastembed is not installed: `pip install docspilot[models]`") from e
        got = emb.embed_query("dimension check").shape[0]
        if got != dim:
            raise RuntimeError(f"{model_name} produces {got}-d vectors but DOCSPILOT_EMBEDDING_DIM={dim}")
        return emb
    raise ValueError(f"unknown embedder {kind!r} (expected 'fastembed' or 'hash')")
