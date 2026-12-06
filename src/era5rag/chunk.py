"""Step 2: split sections into overlapping, self-describing chunks.

Why these choices:
* Chunks never cross a section boundary -> one chunk = one topic, and its citation anchor is exact.
* ~220 words (~300 tokens) fits comfortably in the embedding model's 512-token window and is
  small enough that one chunk answers one question, but big enough to hold a full paragraph + context.
* 40-word overlap so a fact split across a boundary still appears whole in at least one chunk.
* Each chunk's *embedded* text is prefixed with "Page title > Section heading". Short paragraphs like
  "It is available two months later." are meaningless without that header ("contextual chunk headers").
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

from .config import SETTINGS
from .ingest import Section


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    heading: str
    url: str            # url#anchor when an anchor exists
    text: str           # the raw section text of this chunk (shown to the LLM and the user)

    @property
    def embed_text(self) -> str:
        header = self.title + (f" > {self.heading}" if self.heading else "")
        return f"{header}\n{self.text}"

    def to_dict(self) -> dict:
        return asdict(self)


def _split_words(text: str, size: int, overlap: int) -> list[str]:
    # split on lines first so that list items / table rows are not cut mid-line when avoidable
    lines = [l for l in text.split("\n") if l.strip()]
    pieces, cur, cur_len = [], [], 0
    for line in lines:
        n = len(line.split())
        if n > size:                         # a single very long line: hard-split by words
            if cur:
                pieces.append("\n".join(cur)); cur, cur_len = [], 0
            words = line.split()
            step = size - overlap
            for i in range(0, len(words), step):
                pieces.append(" ".join(words[i:i + size]))
                if i + size >= len(words):
                    break
            continue
        if cur_len + n > size and cur:
            pieces.append("\n".join(cur))
            # carry the tail of the previous piece as overlap
            tail, tail_len = [], 0
            for prev in reversed(cur):
                tail_len += len(prev.split())
                tail.insert(0, prev)
                if tail_len >= overlap:
                    break
            cur, cur_len = (tail, tail_len) if tail_len < size else ([], 0)
        cur.append(line)
        cur_len += n
    if cur:
        pieces.append("\n".join(cur))
    return pieces


def chunk_sections(sections: list[Section], size: int | None = None, overlap: int | None = None,
                   min_words: int = 8) -> list[Chunk]:
    size = size or SETTINGS.chunk_words
    overlap = overlap if overlap is not None else SETTINGS.chunk_overlap_words
    chunks: list[Chunk] = []
    counters: dict[str, int] = {}
    for s in sections:
        url = f"{s.url}#{s.anchor}" if s.anchor else s.url
        for piece in _split_words(s.text, size, overlap):
            if len(piece.split()) < min_words:   # drop crumbs like "Table of Contents"
                continue
            i = counters.get(s.doc_id, 0)
            counters[s.doc_id] = i + 1
            chunks.append(Chunk(f"{s.doc_id}#{i:03d}", s.doc_id, s.title, s.heading, url, piece))
    return chunks
