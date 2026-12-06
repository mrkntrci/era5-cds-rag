"""Bonus: LLM-assisted triage + a reply draft for a human support agent.

Design choices:
* Classification is a separate, tiny LLM call with a closed label set; anything outside the set
  is mapped to "other" (fail closed again).
* The reply DRAFT is assembled from the RAG Result with a template, not generated freely by the LLM.
  Fewer free-text generations = fewer places to hallucinate. The draft is always marked for human review:
  this is decision support for the support team, not an auto-responder.
"""
from __future__ import annotations

from dataclasses import dataclass

from .answer import Result, _parse_json
from .llm import LLM

CATEGORIES = {
    "data_access": "accounts, licences, CDS API / cdsapi setup, request errors, queues, download speed, MARS vs CDS",
    "format": "GRIB / NetCDF formats, grids and resolution, variables and units, reading files with tools",
    "quality": "data correctness, ERA5 vs ERA5T, known issues, reruns such as ERA5.1, accumulations conventions",
    "other": "anything else, including questions not about ERA5 / CDS",
}

TRIAGE_PROMPT = "Classify a user support question for ECMWF ERA5 / Climate Data Store into exactly one category:\n" + \
    "\n".join(f"- {k}: {v}" for k, v in CATEGORIES.items()) + \
    '\nReturn ONLY JSON: {"category": "<one of ' + ", ".join(CATEGORIES) + '>", "rationale": "<max 15 words>"}'


@dataclass
class Triage:
    category: str
    rationale: str


def classify(llm: LLM, question: str) -> Triage:
    data = _parse_json(llm.complete(TRIAGE_PROMPT, f"QUESTION: {question}")) or {}
    cat = data.get("category", "other")
    return Triage(cat if cat in CATEGORIES else "other", str(data.get("rationale", "")))


def evaluate_triage(llm: LLM, questions: list[dict]) -> dict:
    """Accuracy against the gold 'category' in eval/questions.yaml (20 items: a sanity check, not a benchmark)."""
    rows = [(q["category"], classify(llm, q["question"]).category) for q in questions if "category" in q]
    wrong = [(q, g, p) for q, (g, p) in zip([q["id"] for q in questions], rows) if g != p]
    return {"accuracy": round(sum(g == p for g, p in rows) / len(rows), 3), "n": len(rows), "errors": wrong}


def draft_reply(question: str, triage: Triage, result: Result) -> str:
    lines = [f"[DRAFT - needs human review] category: {triage.category} ({triage.rationale})", "", "Dear user,", ""]
    if result.status == "answered":
        lines += ["Thank you for your question. Based on our documentation:", "", result.answer, "", "References:"]
        lines += [f"[{s['label']}] {s['title']} - {s['url']}" for s in result.sources]
    else:
        lines += ["Thank you for your question. We could not find a documented answer, so a member of the "
                  f"support team will look into it ({triage.category} queue)."]
    lines += ["", "Kind regards,", "User Support"]
    return "\n".join(lines)
