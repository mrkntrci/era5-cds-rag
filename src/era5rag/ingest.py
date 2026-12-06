"""Step 1 of the pipeline: polite fetching + HTML cleaning into heading-aware sections.

Design choices (be ready to explain these):
* robots.txt is checked per host before any page request; 401/403 on robots.txt => treat as "disallow all".
* Raw HTML is cached on disk, so re-running the notebook never re-hits ECMWF servers.
* We keep the heading structure (h1-h4) because (a) chunks that respect sections are more coherent,
  and (b) Confluence headings carry `id` anchors, which gives citations a precise URL#anchor.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import requests
import yaml
from bs4 import BeautifulSoup, Tag

from .config import SETTINGS

# ----------------------------------------------------------------------------- fetching

_robots_cache: dict[str, RobotFileParser] = {}


def _robots_for(url: str, user_agent: str) -> RobotFileParser:
    root = f"{urlparse(url).scheme}://{urlparse(url).netloc}"
    if root in _robots_cache:
        return _robots_cache[root]
    rp = RobotFileParser()
    resp = requests.get(urljoin(root, "/robots.txt"), headers={"User-Agent": user_agent}, timeout=30)
    if resp.status_code in (401, 403):
        rp.disallow_all = True          # conservative: access to robots.txt itself is refused
    elif resp.status_code >= 400:
        rp.allow_all = True             # no robots.txt => no restrictions declared (RFC 9309)
    else:
        rp.parse(resp.text.splitlines())
    _robots_cache[root] = rp
    return rp


def raw_path(doc_id: str) -> Path:
    return SETTINGS.raw_dir / f"{doc_id}.html"


def fetch_page(doc_id: str, url: str, user_agent: str, delay: float, force: bool = False) -> Path | None:
    """Download one page unless it is cached. Returns the cache path, or None if robots.txt disallows it."""
    SETTINGS.raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_path(doc_id)
    if path.exists() and not force:
        return path
    if not _robots_for(url, user_agent).can_fetch(user_agent, url):
        print(f"[robots] disallowed, skipping: {url}")
        return None
    time.sleep(delay)
    resp = requests.get(url, headers={"User-Agent": user_agent}, timeout=60)
    resp.raise_for_status()
    path.write_text(resp.text, encoding="utf-8")
    meta = {"id": doc_id, "url": url, "final_url": resp.url, "status": resp.status_code,
            "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "sha256": hashlib.sha256(resp.content).hexdigest()}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return path


def load_sources(path: Path | None = None) -> dict:
    return yaml.safe_load((path or SETTINGS.sources_file).read_text())


def fetch_all(force: bool = False) -> list[dict]:
    cfg = load_sources()
    fetched = []
    for page in cfg["pages"]:
        try:
            p = fetch_page(page["id"], page["url"], cfg["user_agent"], cfg.get("delay_seconds", 3), force)
            if p:
                fetched.append(page)
        except requests.HTTPError as exc:
            print(f"[http] {page['id']}: {exc}")
    return fetched

# ----------------------------------------------------------------------------- cleaning


@dataclass
class Section:
    doc_id: str
    title: str          # page title
    heading: str        # "H2 > H3" path inside the page ("" for the intro)
    anchor: str         # html id of the nearest heading, for URL#anchor citations
    url: str
    text: str


MAIN_SELECTORS = ["#main-content", "div.wiki-content", "main", "article", "body"]
DROP_SELECTORS = ["script", "style", "noscript", "nav", "header", "footer", "aside", "form",
                  ".toc-macro", ".page-metadata", "#comments-section", "#likes-and-labels-container",
                  ".confluence-information-macro-icon", ".aui-icon"]
HEADINGS = ["h1", "h2", "h3", "h4"]
BLOCKS = ["p", "li", "pre", "table", "dt", "dd", "blockquote"]
# Confluence page furniture that survives the selectors (page header lines)
CRUMB_LINE = re.compile(r"^(last modified on .*|created by .*last modified.*|table of contents)$", re.I)
TITLE_SUFFIX = re.compile(r"\s*[-|–]\s*(Copernicus Knowledge Base|ECMWF Confluence Wiki|Climate Data Store).*$", re.I)


def _table_to_text(table: Tag) -> str:
    rows = []
    for tr in table.find_all("tr"):
        cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
        if any(cells):
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def _norm(text: str) -> str:
    return re.sub(r"[ \t ]+", " ", text).strip()


def clean_html(html: str, doc_id: str, url: str) -> list[Section]:
    soup = BeautifulSoup(html, "html.parser")
    title_tag = soup.find("title")
    title = TITLE_SUFFIX.sub("", title_tag.get_text(strip=True)) if title_tag else doc_id
    main = next((soup.select_one(s) for s in MAIN_SELECTORS if soup.select_one(s)), soup)
    for sel in DROP_SELECTORS:
        for el in main.select(sel):
            el.decompose()

    sections: list[Section] = []
    path: dict[int, str] = {}
    anchor, buf = "", []

    def flush():
        text = "\n".join(t for t in buf if t and not CRUMB_LINE.match(t.strip()))
        if text.strip():
            heading = " > ".join(path[k] for k in sorted(path))
            sections.append(Section(doc_id, title, heading, anchor, url, text))
        buf.clear()

    for el in main.find_all(HEADINGS + BLOCKS):
        # skip blocks nested inside another block (e.g. <p> in <li>); the outer block already has the text
        if any(isinstance(p, Tag) and p.name in BLOCKS for p in el.parents if p is not main):
            continue
        if el.name in HEADINGS:
            flush()
            level = int(el.name[1])
            path = {k: v for k, v in path.items() if k < level}
            path[level] = _norm(el.get_text(" ", strip=True))
            anchor = el.get("id", "") or anchor
        elif el.name == "table":
            buf.append(_table_to_text(el))
        elif el.name == "pre":
            buf.append(el.get_text().strip())           # keep code layout (highlighting spans carry their own whitespace)
        else:
            prefix = "- " if el.name == "li" else ""
            buf.append(prefix + _norm(el.get_text(" ", strip=True)))
    flush()
    return sections


def load_sections() -> list[Section]:
    """Clean every cached page listed in sources.yaml."""
    out: list[Section] = []
    for page in load_sources()["pages"]:
        p = raw_path(page["id"])
        if not p.exists():
            continue
        meta_p = p.with_suffix(".json")
        url = json.loads(meta_p.read_text()).get("final_url", page["url"]) if meta_p.exists() else page["url"]
        out.extend(clean_html(p.read_text(encoding="utf-8"), page["id"], url))
    return out


def sections_as_dicts(sections: list[Section]) -> list[dict]:
    return [asdict(s) for s in sections]
