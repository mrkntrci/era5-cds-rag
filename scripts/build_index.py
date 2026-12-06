"""Fetch (politely, cached) -> clean -> chunk -> embed -> save FAISS index.

    python scripts/build_index.py            # uses cached HTML when present
    python scripts/build_index.py --refetch  # re-download all pages
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from era5rag.pipeline import build_index  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--refetch", action="store_true")
ap.add_argument("--no-fetch", action="store_true", help="only use already cached pages")
a = ap.parse_args()
store = build_index(fetch=not a.no_fetch, force_fetch=a.refetch)
print(store.meta)
