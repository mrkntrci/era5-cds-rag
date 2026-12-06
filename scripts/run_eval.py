"""Run the evaluation set and print a summary.

    python scripts/run_eval.py --sweep          # retrieval-only threshold table (no LLM cost)
    python scripts/run_eval.py --tag baseline   # full run -> eval/results/eval-<time>-baseline.csv
    python scripts/run_eval.py --summarize eval/results/<file>.csv   # after manual review
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from era5rag.evaluate import run_eval, summarize, threshold_sweep  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="")
ap.add_argument("--sweep", action="store_true")
ap.add_argument("--questions", type=Path, help="alternative question file, e.g. eval/forum_questions.yaml")
ap.add_argument("--summarize", type=Path)
ap.add_argument("--labels", type=Path, help="YAML with manual labels, e.g. eval/results/labels-v2.yaml")
a = ap.parse_args()

if a.summarize:
    print(json.dumps(summarize(a.summarize, a.labels), indent=2))
    sys.exit()

from era5rag.pipeline import load_assistant  # noqa: E402

assistant = load_assistant()
if a.sweep:
    for row in threshold_sweep(assistant):
        print(row)
    print("\nPer-question top-1 score (lowest first):")
    from era5rag.evaluate import load_questions
    rows = [(assistant.retrieve(q["question"])[0].score, q) for q in load_questions()]
    for score, q in sorted(rows, key=lambda r: r[0]):
        kind = "answerable  " if q["answerable"] else "should-decl."
        print(f"  {score:.3f}  {kind} {q['id']}  {q['question'][:70]}")
else:
    from era5rag.evaluate import load_questions
    out = run_eval(assistant, load_questions(a.questions) if a.questions else None, tag=a.tag)
    print(json.dumps(summarize(out), indent=2))
