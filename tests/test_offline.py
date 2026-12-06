"""Offline tests: no network, no model download, no API key.
Run with:  pytest -q
They pin down the behaviour of the parts that must never silently break: cleaning, chunking,
index round-trip, and every guardrail path in Assistant.ask().
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from era5rag.answer import Assistant  # noqa: E402
from era5rag.chunk import chunk_sections  # noqa: E402
from era5rag.embed import HashingEmbedder  # noqa: E402
from era5rag.evaluate import auto_label, facts_found  # noqa: E402
from era5rag.ingest import clean_html  # noqa: E402
from era5rag.store import VectorStore  # noqa: E402

HTML = """<html><head><title>ERA5: data documentation - Copernicus Knowledge Base - ECMWF Confluence Wiki</title></head>
<body><nav>Spaces | Log in</nav>
<div id="main-content" class="wiki-content">
  <div class="toc-macro">Table of Contents</div>
  <h1 id="intro">Introduction</h1>
  <p>Here we document the ERA5 dataset, which covers the period from January 1940 to the present.</p>
  <h2 id="ERA5datadocumentation-Dataupdatefrequency">Data update frequency</h2>
  <p>Initial release data, i.e. data no more than three months behind real time, is called ERA5T.</p>
  <ul><li><p>For the CDS, ERA5T data for a month is overwritten with the final ERA5 data about two months after the month in question.</p></li></ul>
  <h2 id="fmt">Data format</h2>
  <table><tr><th>Field</th><th>Format</th></tr><tr><td>Model level</td><td>GRIB2</td></tr><tr><td>Other</td><td>GRIB1</td></tr></table>
  <pre>import cdsapi
client = cdsapi.Client()</pre>
</div><footer>Powered by Atlassian Confluence</footer></body></html>"""


class FakeLLM:
    def __init__(self, reply):
        self.reply, self.calls = reply, 0

    def complete(self, system, user):
        self.calls += 1
        return self.reply if isinstance(self.reply, str) else json.dumps(self.reply)


@pytest.fixture
def sections():
    return clean_html(HTML, "era5-data-doc", "https://example.org/era5")


@pytest.fixture
def store(sections):
    return VectorStore.build(chunk_sections(sections, size=60, overlap=10, min_words=3), HashingEmbedder())


def test_clean_removes_boilerplate_and_keeps_structure(sections):
    text = " ".join(s.text for s in sections)
    assert sections[0].title == "ERA5: data documentation"
    assert "Log in" not in text and "Atlassian" not in text and "Table of Contents" not in text
    upd = next(s for s in sections if s.heading.endswith("Data update frequency"))
    assert upd.anchor == "ERA5datadocumentation-Dataupdatefrequency"
    assert upd.text.count("two months") == 1           # nested <p> in <li> not duplicated
    fmt = next(s for s in sections if s.heading.endswith("Data format"))
    assert "Model level | GRIB2" in fmt.text and "client = cdsapi.Client()" in fmt.text


def test_chunks_carry_citation_url_and_header(sections):
    chunks = chunk_sections(sections, size=60, overlap=10, min_words=3)
    c = next(c for c in chunks if "ERA5T" in c.text)
    assert c.url.endswith("#ERA5datadocumentation-Dataupdatefrequency")
    assert c.embed_text.startswith("ERA5: data documentation > Introduction > Data update frequency")
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_long_text_is_split_with_overlap():
    from era5rag.chunk import _split_words
    text = " ".join(f"w{i}" for i in range(500))
    parts = _split_words(text, size=200, overlap=40)
    assert len(parts) == 3 and parts[1].split()[0] == "w160"


def test_store_roundtrip(tmp_path, store):
    store.save(tmp_path)
    emb = HashingEmbedder()
    loaded = VectorStore.load(emb, tmp_path)
    hits = loaded.search(emb.embed_query("When is ERA5T overwritten with final ERA5?"), 2)
    assert "ERA5T" in hits[0].chunk.text
    with pytest.raises(ValueError):
        VectorStore.load(HashingEmbedder(dim=256), tmp_path)   # model mismatch must be refused


def test_answer_with_valid_citation(store):
    llm = FakeLLM({"answerable": True, "answer": "About two months after the month [S1].", "citations": ["S1"]})
    r = Assistant(store, HashingEmbedder(), llm, top_k=3, min_top_score=0.0).ask("When is ERA5T replaced?")
    assert r.status == "answered" and r.sources[0]["label"] == "S1" and r.sources[0]["url"].startswith("https://")


def test_retrieval_gate_declines_without_calling_llm(store):
    llm = FakeLLM({"answerable": True, "answer": "x [S1]", "citations": ["S1"]})
    r = Assistant(store, HashingEmbedder(), llm, min_top_score=0.99).ask("Weather in Bonn tomorrow?")
    assert r.status == "declined" and r.reason == "low_retrieval_score" and llm.calls == 0
    assert "contact" in r.answer


@pytest.mark.parametrize("reply,reason", [
    ({"answerable": False, "answer": "", "citations": []}, "llm_says_not_in_sources"),
    ({"answerable": True, "answer": "Two months.", "citations": []}, "answer_without_citation"),
    ({"answerable": True, "answer": "Two months [S9].", "citations": ["S9"]}, "invalid_citation:['S9']"),
    ("Sure! Here's what I think...", "unparseable_llm_output"),
])
def test_output_guardrails_fail_closed(store, reply, reason):
    r = Assistant(store, HashingEmbedder(), FakeLLM(reply), top_k=3, min_top_score=0.0).ask("When is ERA5T replaced?")
    assert r.status == "declined" and r.reason.startswith(reason)


def test_eval_labels():
    assert facts_found("About 2 months later", ["two months|2 months"])
    q = {"answerable": True, "key_facts": ["two months|2 months"]}
    assert auto_label(q, "answered", "after two months") == "correct"
    assert auto_label(q, "answered", "after a while") == "needs_review"
    assert auto_label(q, "declined", "") == "wrongly_declined"
    assert auto_label({"answerable": False}, "answered", "x") == "hallucinated"
    assert auto_label({"answerable": False}, "declined", "") == "correctly_declined"
