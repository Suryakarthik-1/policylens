"""Text cleaning: repeated headers/footers, hyphenation, whitespace."""

import re
from collections import Counter

from app.ingest.parse import Page

_PAGE_NUM = re.compile(r"^\s*(page\s*)?\d+(\s*(of|/)\s*\d+)?\s*$", re.IGNORECASE)


def _edge_lines(text: str, n: int = 2) -> list[str]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[:n] + lines[-n:]


def clean_pages(pages: list[Page]) -> list[Page]:
    """Drop lines repeated at page edges on >=50% of pages, de-hyphenate, normalise space."""
    counts: Counter[str] = Counter()
    for p in pages:
        counts.update(set(_edge_lines(p.text)))
    threshold = max(2, len(pages) // 2)
    boilerplate = {ln for ln, c in counts.items() if c >= threshold}

    out: list[Page] = []
    for p in pages:
        kept = [
            ln
            for ln in p.text.splitlines()
            if ln.strip() not in boilerplate and not _PAGE_NUM.match(ln)
        ]
        text = "\n".join(kept)
        text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # hyphen-ated line breaks
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        out.append(Page(p.number, text, p.ocr))
    return out
