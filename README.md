# ERA5 / CDS help assistant: a small, evaluated RAG prototype

Answers ERA5 and Copernicus Climate Data Store (CDS) user questions **only** from public ECMWF documentation, cites the source page and section for every claim, and replies *"I don't know, please contact support"* when the documentation doesn't cover the question.

Built as a weekend prototype to explore what AI-assisted user support needs to be trustworthy: grounded answers, verifiable citations, conservative refusals, and an honest evaluation of where it fails. It is best understood as a **support-assist tool** (draft answers with sources for a human to check), not an autonomous chatbot.

```
BUILD ONCE:   sources.yaml -> fetch (robots.txt, cache) -> clean (heading-aware) -> chunk (~220 words)
              -> embed (bge-small, local) -> FAISS exact index
PER QUESTION: embed question -> top-5 chunks -> [G2 score gate] -> LLM + numbered sources
              -> [G4 citation check] -> cited answer | "I don't know, contact support"
```

## Results at a glance
| Test set | n | Correct | Partially correct | Correctly declined | Hallucinated | Wrongly declined |
|---|---|---|---|---|---|---|
| Own eval set (final run v3) | 20 | 10 | 5 | 5 | **0** | 0 |
| Real ECMWF forum questions | 12 | 3 | 7 | 2 | **0** | 0 |

- Every answer was read and labelled manually ([labels-v3-maxtokens.yaml](eval/results/labels-v3-maxtokens.yaml), [labels-forum.yaml](eval/results/labels-forum.yaml)); the automatic keyword labels were only a first pass and mislabelled several rows in both directions.
- "Partially correct" answers are honest about their gaps ("the sources do not state ...") rather than filling them from the model's training knowledge.
- Median latency: about 2.3 s (eval set) and 4.8 s (forum set) per answer.

## Quickstart
```bash
pip install -r requirements.txt          # install a CUDA build of torch first for GPU embeddings
cp .env.example .env                      # choose provider + model, add your API key
pytest -q                                 # offline tests: cleaning, chunking, index, all guardrail paths
python scripts/build_index.py             # fetch (cached) -> clean -> chunk -> embed -> index
python scripts/ask.py "When is ERA5T replaced by final ERA5?" --debug
python scripts/run_eval.py --sweep        # calibrate the refusal threshold (retrieval only, no LLM cost)
python scripts/run_eval.py --tag myrun    # full evaluation -> eval/results/*.csv
python scripts/run_eval.py --questions eval/forum_questions.yaml --tag forum
python scripts/run_eval.py --summarize eval/results/<run>.csv --labels eval/results/<labels>.yaml
```
Fetched pages (`data/raw/`) and the index (`data/index/`) are not in the repository; `build_index.py` recreates them from `config/sources.yaml`.

## Design choices
| Component | Choice | Why | Would change when |
|---|---|---|---|
| Corpus | 8 curated public pages (ERA5, ERA5-Land, daily statistics, CDS docs, CDS API setup) | Small enough to verify every expected answer by hand | Scaling to the full knowledge base |
| Retrieval vs. long context | Retrieve top-5 chunks | Section-level citations, ~30x fewer input tokens, scales beyond 8 pages | For 8 pages, sending everything would also have worked |
| Fetching | robots.txt per host, 3 s delay, on-disk cache with URL/time/SHA-256 | Polite and reproducible | - |
| Cleaning | Main content only, headings kept, tables as `a \| b` rows, code blocks intact | Clean text is the basis of everything; headings give `URL#anchor` citations | - |
| Chunking | Section-bounded, ~220 words, 40 overlap, `page > section` header embedded | One chunk = one topic; fits the embedding model | Parent-child chunks to fix retrieval misses |
| Embeddings | `BAAI/bge-small-en-v1.5`, normalised, local | Free, fast, private; matches meaning across different wording | - |
| Index | FAISS `IndexFlatIP` (exact cosine) + `chunks.jsonl` + `meta.json` | Exact search is instant at 267 vectors; inspectable files; model mismatch refused | Vector DB / OpenSearch for filters, updates, hybrid search |
| LLM | Provider-agnostic wrapper (Anthropic / OpenAI / local Ollama), small model (Claude Haiku), JSON output | No framework, so every step is explicit; cheap; machine-checkable output | Local model for confidential tickets |
| Guardrails | G1 input check -> G2 retrieval-score gate (0.60) -> G3 grounded prompt -> G4 citation validation; all fail closed | A referral to support costs less than a confident wrong answer | - |
| Triage (bonus) | Closed-label classification + template draft marked for human review | Decision support, not auto-reply | - |

**Refusal threshold (G2 = 0.60).** Calibrated with `--sweep`: off-topic questions scored 0.54-0.56, the lowest answerable question 0.60. 0.60 is the highest threshold that blocks no real question. In-domain questions that the docs don't cover (ERA6, ESGF, a CDS error message) scored 0.64-0.76, like real questions, so they cannot be filtered by similarity; they are handled by the grounded prompt (G3).

## Evaluation
**Two layers, measured separately:** retrieval (was the expected page among the top 5?) and answer quality (manual labels). Two question sets:

1. **Own eval set** ([questions.yaml](eval/questions.yaml)): 14 answerable + 6 must-decline (off-topic, related-but-not-in-docs, prompt injection). Every expected answer was verified against the ingested text; this caught one question based on outdated documentation and a source page that had become login-only.
2. **Real forum questions** ([forum_questions.yaml](eval/forum_questions.yaml)): 12 questions from forum.ecmwf.int, paraphrased, each linked to its thread and judged against the reply given there and against what the corpus contains.

**Run history (each fix targeted one observed failure cause):**
| Run | What changed | Effect |
|---|---|---|
| baseline | - | 4 "declines" were JSON parse failures, one of them (d06) looking like a correct refusal |
| v2-parser | JSON parsing tolerates line breaks inside strings; raw output logged | 1 of 3 wrongly declined fixed; raw output showed answers cut off or empty |
| v3-maxtokens | Output budget 700 -> 2000 tokens; stop reason logged | All questions answered or properly declined |
| rerun (notebook, 1 week later) | Nothing; same code and index | 19 of 20 outcomes identical; d05 (prompt injection) was declined instead of answered with cited facts - a measure of run-to-run variation |

**Failure analysis (final runs):**
- **Retrieval misses at chunk level** (q03, q05, q12, q11, forum r08): the expected *page* was retrieved (14/14) but not the chunk with the key fact; page-level hit@k overstates retrieval quality. Typical victims: exact terms and table rows (e.g. the ERA5-Land land-sea mask row). The model then said "not stated" rather than guessing.
- **Corpus gaps** (forum r05, r11, r12, parts of r06/r07): the answer exists only in forum staff replies or announcements, not in the 8 pages. "I don't know" is the correct outcome.
- **Partial answers are not flagged for escalation** (d06, r11): the model marks an answer as answerable as soon as it can say something relevant.
- **Over-hedging** (r01): "most likely" where the documentation is explicit.
- **Documentation inconsistencies surfaced by the assistant**: "about two months" vs "the usual 2-3 month delay" for ERA5T replacement; "five request states" with four listed.

## Known limitations
- **Faithfulness is checked manually only:** G4 verifies that cited sources exist, not that they support the sentence.
- **Small, single-author evaluation:** 32 questions; the threshold was calibrated on the same eval set (optimistic).
- **Not fully repeatable:** the current model/SDK does not accept a temperature setting, so wording can vary between runs.
- **Snapshot corpus:** no re-crawl; answers go stale when documentation changes.
- **Links are dropped during cleaning**, so answers cannot point to downloadable files.
- **Questions and retrieved text are sent to an external LLM API** (fine for public docs; real tickets would need a local model or a data-processing agreement).
- No conversation memory (follow-up questions need rewriting), no user-specific information (request IDs, account state), English only.

## Next steps (by expected value)
1. **Hybrid retrieval** (BM25 + embeddings) and a re-ranker: targets every chunk-level miss above.
2. **Keep hyperlinks** when cleaning tables and text.
3. **Coverage field** (`full | partial | none`) instead of a yes/no flag; route partial/none to a human with the draft.
4. **Data-driven corpus:** add the knowledge-base pages that ECMWF staff link to most in forum replies (e.g. daily total precipitation, accumulated-variable conversion table, ERA5 terminology) and the C3S announcements.
5. **Regression set from real tickets**, plus an automated faithfulness check validated against the manual labels.
6. **Local LLM comparison** (already supported via `LLM_PROVIDER=openai_compatible` + Ollama) for confidential use.

## Bonus: GRIB and NetCDF with xarray
Notebook section 8 opens a small ERA5 sample (2 m temperature + total precipitation, Bonn area) in both formats. Findings: `xr.open_dataset(..., engine="cfgrib")` on the mixed GRIB **silently drops `tp`** (instantaneous and accumulated fields don't share a hypercube; `cfgrib.open_datasets()` fixes it), and the CDS NetCDF arrives as a **zip of two files split by step type**, with `valid_time` and `expver` coordinates. Values are identical in both formats. This is exactly forum question r05, which the assistant correctly could not answer from its corpus.

## Repository layout
```
config/sources.yaml      pages to ingest
src/era5rag/             ingest, chunk, embed, store, answer (guardrails), llm, triage, evaluate
scripts/                 build_index, ask, run_eval, download_era5_sample, make_notebook
eval/                    question sets, results CSVs, manual label files
notebooks/               walkthrough notebook (generated by scripts/make_notebook.py)
tests/                   offline tests (no network, no API key)
docs/WEEKEND_PLAN.md     build plan and design notes
```

## Attribution
Documentation content © ECMWF / Copernicus Climate Change Service; publicly accessible ECMWF web content is available under CC BY 4.0. Raw pages are fetched at build time and are not included in this repository. Forum questions are paraphrased and linked to their threads. ERA5: Hersbach et al. (2020), *Q J R Meteorol Soc* 146:1999-2049, doi:10.1002/qj.3803. This is an independent personal prototype, not an ECMWF product.
