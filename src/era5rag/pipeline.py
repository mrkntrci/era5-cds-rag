"""Convenience wiring used by scripts and the notebook."""
from __future__ import annotations

from .answer import Assistant
from .chunk import chunk_sections
from .embed import SentenceTransformerEmbedder
from .ingest import fetch_all, load_sections
from .llm import get_llm
from .store import VectorStore


def build_index(fetch: bool = True, force_fetch: bool = False, embedder=None) -> VectorStore:
    if fetch:
        fetch_all(force=force_fetch)
    sections = load_sections()
    chunks = chunk_sections(sections)
    print(f"{len(sections)} sections -> {len(chunks)} chunks")
    store = VectorStore.build(chunks, embedder or SentenceTransformerEmbedder())
    store.save()
    return store


def load_assistant(embedder=None, llm=None, **kwargs) -> Assistant:
    embedder = embedder or SentenceTransformerEmbedder()
    return Assistant(VectorStore.load(embedder), embedder, llm or get_llm(), **kwargs)
