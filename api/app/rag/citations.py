"""Citation validation: a quote must actually appear in the cited source."""

import re
from difflib import SequenceMatcher

import pymupdf

_WS = re.compile(r"\s+")
_PUNCT = re.compile(r"[\"'“”‘’`]")


def normalise(text: str) -> str:
    """Lowercase, unify quotes, collapse whitespace, join hyphenated breaks."""
    text = re.sub(r"(\w)-\s+(\w)", r"\1\2", text)
    return _WS.sub(" ", _PUNCT.sub("", text)).strip().lower()


def quote_in_text(quote: str, text: str, min_ratio: float = 0.9) -> bool:
    """True if `quote` appears in `text` exactly or near-exactly (after normalising)."""
    q, t = normalise(quote), normalise(text)
    if not q:
        return False
    if q in t:
        return True
    if len(q) > len(t):
        return False
    # Fuzzy: best matching window of the quote's length.
    m = SequenceMatcher(None, t, q, autojunk=False).find_longest_match(0, len(t), 0, len(q))
    start = max(0, m.a - m.b)
    window = t[start : start + len(q)]
    return SequenceMatcher(None, window, q, autojunk=False).ratio() >= min_ratio


def locate_page(storage_path: str, quote: str, page_start: int, page_end: int) -> int:
    """Return the page (1-based) within the chunk's range that contains the quote."""
    if page_start == page_end:
        return page_start
    try:
        with pymupdf.open(storage_path) as doc:
            for n in range(page_start, page_end + 1):
                if quote_in_text(quote, doc[n - 1].get_text("text")):
                    return n
    except Exception:
        pass
    return page_start
