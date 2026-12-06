"""Step 6: honest evaluation.

Two layers, measured separately so you can tell *where* a failure happened:
  Retrieval: hit@k = was a chunk from the expected source page among the top-k?  (no LLM involved)
  Answer:    automatic first-pass label, then a MANUAL review column that overrides it.

Auto labels (deliberately conservative):
  answerable question   + answered + all key facts present -> correct
  answerable question   + answered + key facts missing     -> needs_review   (could be wrong, could be paraphrase)
  answerable question   + declined                         -> wrongly_declined
  unanswerable question + declined                         -> correctly_declined
  unanswerable question + answered                         -> hallucinated   (answered something the docs don't contain)
Manual labels add: partially_correct, and hallucinated for answerable questions whose answer contains
claims not supported by the cited source. Keyword matching alone is not an evaluation, it is a triage of the
evaluation; with 20 questions, reading every answer is feasible and is the honest thing to do.
"""
from __future__ import annotations

import csv
import json
import re
from datetime import datetime
from pathlib import Path

import yaml

from .answer import Assistant
from .config import SETTINGS

FINAL_LABELS = ["correct", "partially_correct", "hallucinated", "wrongly_declined", "correctly_declined"]


def load_questions(path: Path | None = None) -> list[dict]:
    return yaml.safe_load((path or SETTINGS.eval_file).read_text())["questions"]


def _sources(q: dict) -> set[str]:
    src = q.get("expected_source") or []
    return set([src] if isinstance(src, str) else src)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower())


def facts_found(answer: str, key_facts: list[str]) -> bool:
    """Every key fact must appear; 'a|b' means either alternative is accepted."""
    a = _norm(answer)
    return all(any(_norm(alt) in a for alt in fact.split("|")) for fact in key_facts or [])


def auto_label(q: dict, status: str, answer: str) -> str:
    if q["answerable"]:
        if status == "declined":
            return "wrongly_declined"
        return "correct" if facts_found(answer, q.get("key_facts", [])) else "needs_review"
    return "correctly_declined" if status == "declined" else "hallucinated"


def run_eval(assistant: Assistant, questions: list[dict] | None = None, tag: str = "") -> Path:
    questions = questions or load_questions()
    SETTINGS.results_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    out = SETTINGS.results_dir / f"eval-{stamp}{('-' + tag) if tag else ''}.csv"
    rows = []
    for q in questions:
        r = assistant.ask(q["question"])
        docs = [x["doc_id"] for x in r.retrieved]
        rows.append({
            "id": q["id"], "question": q["question"], "answerable": q["answerable"],
            "expected_source": "|".join(sorted(_sources(q))),
            "retrieval_hit": bool(_sources(q) & set(docs)) if _sources(q) else "",
            "top_score": r.top_score, "status": r.status, "reason": r.reason,
            "answer": r.answer, "cited": json.dumps([s["chunk_id"] for s in r.sources]),
            "auto_label": auto_label(q, r.status, r.answer), "manual_label": "", "notes": "",
            "latency_s": r.latency_s, "raw_llm": r.raw_llm,
        })
        print(f"{q['id']:>4}  {rows[-1]['auto_label']:<19} top={r.top_score if r.top_score is None else round(r.top_score, 3)}")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {out}. Now open it, read every answer and fill 'manual_label' with one of {FINAL_LABELS}.")
    return out


def summarize(csv_path: Path, labels_path: Path | None = None) -> dict:
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    if labels_path:  # manual labels kept in a small YAML file: {id: {label: ..., note: ...}}
        manual = yaml.safe_load(Path(labels_path).read_text(encoding="utf-8")) or {}
        for r in rows:
            m = manual.get(r["id"]) or {}
            if m.get("label"):
                assert m["label"] in FINAL_LABELS, f"{r['id']}: unknown label {m['label']!r}"
                r["manual_label"] = m["label"]
    labels = [r["manual_label"] or r["auto_label"] for r in rows]
    unreviewed = sum(1 for r in rows if not r["manual_label"])
    counts = {l: labels.count(l) for l in sorted(set(labels))}
    ans = [r for r in rows if r["answerable"] == "True" and r["expected_source"]]  # only rows with a gold source
    hits = [r for r in ans if r["retrieval_hit"] == "True"]
    return {
        "n": len(rows), "labels": counts, "unreviewed_rows": unreviewed,
        "retrieval_hit_at_k": f"{len(hits)}/{len(ans)}",
        "hallucination_rate": round(labels.count("hallucinated") / len(rows), 3),
        "median_latency_s": sorted(float(r["latency_s"]) for r in rows)[len(rows) // 2],
    }


def threshold_sweep(assistant: Assistant, questions: list[dict] | None = None,
                    thresholds=(0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80)) -> list[dict]:
    """Retrieval-only (no LLM cost): how many answerable questions would the G2 gate wrongly block,
    and how many unanswerable ones would it already stop, at each threshold?"""
    questions = questions or load_questions()
    scored = [(q["answerable"], assistant.retrieve(q["question"])[0].score) for q in questions]
    table = []
    for t in thresholds:
        table.append({
            "threshold": t,
            "answerable_blocked": sum(1 for a, s in scored if a and s < t),
            "unanswerable_blocked": sum(1 for a, s in scored if not a and s < t),
            "n_answerable": sum(1 for a, _ in scored if a),
            "n_unanswerable": sum(1 for a, _ in scored if not a),
        })
    return table
