"""Central settings. Everything tunable lives here or in .env, so experiments are reproducible."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

try:  # optional: load .env if python-dotenv is installed
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:
    pass


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    return value if value not in (None, "") else default


@dataclass
class Settings:
    # --- paths
    sources_file: Path = ROOT / "config" / "sources.yaml"
    raw_dir: Path = ROOT / "data" / "raw"          # cached HTML (not committed)
    index_dir: Path = ROOT / "data" / "index"      # FAISS index + chunks.jsonl
    eval_file: Path = ROOT / "eval" / "questions.yaml"
    results_dir: Path = ROOT / "eval" / "results"

    # --- chunking (words, not tokens: ~1.3 tokens per English word)
    chunk_words: int = 220
    chunk_overlap_words: int = 40

    # --- embeddings
    embedding_model: str = field(default_factory=lambda: _env("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"))
    # BGE models were trained with this instruction on the *query* side only.
    query_instruction: str = "Represent this sentence for searching relevant passages: "

    # --- retrieval + guardrail
    top_k: int = 5
    # Placeholder. Must be calibrated on the eval set (notebook section 4): the scale of
    # cosine scores is model-specific, so a number copied from a blog post means nothing.
    min_top_score: float = float(_env("MIN_TOP_SCORE", "0.60"))

    # --- LLM
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "openai"))  # openai | anthropic | openai_compatible
    llm_model: str | None = field(default_factory=lambda: _env("LLM_MODEL"))
    llm_base_url: str | None = field(default_factory=lambda: _env("LLM_BASE_URL"))      # e.g. http://localhost:11434/v1 for Ollama
    llm_temperature: float | None = 0.0
    llm_max_tokens: int = 2000   # headroom: newer models may spend output budget on internal reasoning

    support_contact: str = "the ECMWF Support Portal (https://support.ecmwf.int)"


SETTINGS = Settings()
