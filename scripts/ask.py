"""Ask one question from the command line.

    python scripts/ask.py "When is ERA5T replaced by final ERA5?" [--debug] [--triage]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from era5rag.pipeline import load_assistant  # noqa: E402
from era5rag.triage import classify, draft_reply  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("question")
ap.add_argument("--debug", action="store_true", help="show retrieved chunks and scores")
ap.add_argument("--triage", action="store_true", help="classify and print a reply draft")
a = ap.parse_args()

assistant = load_assistant()
res = assistant.ask(a.question)
print(res.pretty())
if a.debug:
    print(f"\nstatus={res.status} reason={res.reason or '-'} top_score={res.top_score} latency={res.latency_s}s")
    for r in res.retrieved:
        print(f"  {r['label']} {r['score']:.3f} {r['chunk_id']:<28} {r['heading'][:60]}")
if a.triage:
    print("\n" + draft_reply(a.question, classify(assistant.llm, a.question), res))
