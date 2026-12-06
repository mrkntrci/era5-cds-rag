"""Step 3: turn text into vectors.

* Default model: BAAI/bge-small-en-v1.5 (384 dims, ~33M params). Small, fast on your GPU, strong on
  retrieval benchmarks for its size, runs locally => no doc text leaves your machine for indexing.
* Vectors are L2-normalised, so inner product == cosine similarity (that is what FAISS IndexFlatIP computes).
* Asymmetric retrieval: BGE expects an instruction prefix on the *query* only, never on passages.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np

from .config import SETTINGS


class Embedder(Protocol):
    name: str
    dim: int

    def embed_passages(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str | None = None, device: str | None = None):
        from sentence_transformers import SentenceTransformer  # heavy import, keep lazy

        self.name = model_name or SETTINGS.embedding_model
        self.model = SentenceTransformer(self.name, device=device)  # picks CUDA automatically if available
        get_dim = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self.dim = get_dim()   # method was renamed in newer sentence-transformers
        self.query_instruction = SETTINGS.query_instruction if "bge" in self.name.lower() else ""

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        v = self.model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=len(texts) > 64)
        return np.asarray(v, dtype="float32")

    def embed_query(self, text: str) -> np.ndarray:
        v = self.model.encode([self.query_instruction + text], normalize_embeddings=True)
        return np.asarray(v, dtype="float32")


class HashingEmbedder:
    """Offline stand-in used only by the unit tests (no model download). Not for real use."""

    def __init__(self, dim: int = 512):
        from sklearn.feature_extraction.text import HashingVectorizer

        self.name, self.dim = f"hashing-{dim}", dim
        self._v = HashingVectorizer(n_features=dim, alternate_sign=False, norm="l2", ngram_range=(1, 2))

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._v.transform(texts).toarray().astype("float32")

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_passages([text])
