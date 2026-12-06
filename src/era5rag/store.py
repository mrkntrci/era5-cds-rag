"""Step 4: a tiny vector store = FAISS index + chunks.jsonl + meta.json.

Why FAISS IndexFlatIP and not Chroma / an ANN index:
* The corpus is a few hundred to a few thousand chunks. Exact (brute-force) search over that takes
  well under a millisecond, so approximate indexes (HNSW, IVF) would add tuning knobs and recall loss for nothing.
* Three plain files are easy to inspect, diff and explain. Chroma would be the next step if we needed
  metadata filtering, incremental updates or a server.
* meta.json records the embedding model: loading an index with a different model is a silent,
  classic RAG bug (vectors from two different spaces), so we refuse it explicitly.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import faiss
import numpy as np

from .chunk import Chunk
from .config import SETTINGS
from .embed import Embedder


@dataclass
class Hit:
    chunk: Chunk
    score: float   # cosine similarity in [-1, 1]
    rank: int


class VectorStore:
    def __init__(self, index: faiss.Index, chunks: list[Chunk], meta: dict):
        self.index, self.chunks, self.meta = index, chunks, meta

    # -- build / persist
    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder) -> "VectorStore":
        vecs = embedder.embed_passages([c.embed_text for c in chunks])
        index = faiss.IndexFlatIP(vecs.shape[1])
        index.add(vecs)
        meta = {"embedding_model": embedder.name, "dim": int(vecs.shape[1]), "n_chunks": len(chunks),
                "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        return cls(index, chunks, meta)

    def save(self, directory: Path | None = None) -> Path:
        d = directory or SETTINGS.index_dir
        d.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(d / "index.faiss"))
        with open(d / "chunks.jsonl", "w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
        (d / "meta.json").write_text(json.dumps(self.meta, indent=2))
        return d

    @classmethod
    def load(cls, embedder: Embedder, directory: Path | None = None) -> "VectorStore":
        d = directory or SETTINGS.index_dir
        meta = json.loads((d / "meta.json").read_text())
        if meta["embedding_model"] != embedder.name:
            raise ValueError(f"Index built with {meta['embedding_model']!r}, but query embedder is "
                             f"{embedder.name!r}. Rebuild the index.")
        chunks = [Chunk(**json.loads(line)) for line in open(d / "chunks.jsonl", encoding="utf-8")]
        return cls(faiss.read_index(str(d / "index.faiss")), chunks, meta)

    # -- search
    def search(self, query_vec: np.ndarray, k: int) -> list[Hit]:
        scores, ids = self.index.search(query_vec.reshape(1, -1).astype("float32"), k)
        return [Hit(self.chunks[i], float(s), r) for r, (s, i) in enumerate(zip(scores[0], ids[0])) if i != -1]
