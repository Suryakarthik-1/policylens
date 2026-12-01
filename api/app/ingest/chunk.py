"""Structure-aware chunking that keeps page ranges and section headings."""

import re
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.ingest.parse import Page

CHARS_PER_TOKEN = 4

# Headings typical of policy wordings: "SECTION 3 ...", "PART B", "4.2 Waiting Periods",
# "EXCLUSIONS". Deliberately case-sensitive: short Title-case form labels ("Name",
# "Gender") must NOT count, or every form field becomes its own section.
_KEYWORD = re.compile(r"^(SECTION|PART|CHAPTER|SCHEDULE|CLAUSE|ARTICLE|ANNEXURE)\b", re.I)
_NUMBERED = re.compile(r"^\d+(\.\d+)*\.?\s+[A-Z][\w ,&/()'-]{2,70}$")


@dataclass
class ChunkData:
    """A chunk ready for embedding."""

    index: int
    text: str
    page_start: int
    page_end: int
    section: str | None


def is_heading(line: str) -> bool:
    """Heuristic heading detector: keyword+number, numbered title, or real ALL-CAPS text."""
    s = line.strip()
    if not s or len(s) > 90 or s.endswith((".", ",", ";", ":")) or len(s.split()) > 12:
        return False
    letters = [c for c in s if c.isalpha()]
    if _KEYWORD.match(s) and any(c.isdigit() for c in s) or _KEYWORD.match(s) and s.isupper():
        return True
    if _NUMBERED.match(s):
        return True
    return len(letters) >= 6 and s.isupper() and len(s.split()) >= 1 and not s[0].isdigit()


@dataclass
class _Section:
    heading: str | None
    # (char offset in text, page number) markers
    text: str
    page_marks: list[tuple[int, int]]


def _split_sections(pages: list[Page]) -> list[_Section]:
    sections: list[_Section] = []
    cur = _Section(None, "", [])
    for page in pages:
        for line in page.text.splitlines():
            if is_heading(line) and cur.text.strip():
                sections.append(cur)
                cur = _Section(line.strip(), "", [])
            elif is_heading(line) and cur.heading is None:
                cur.heading = line.strip()
            if not cur.page_marks or cur.page_marks[-1][1] != page.number:
                cur.page_marks.append((len(cur.text), page.number))
            cur.text += line + "\n"
    if cur.text.strip():
        sections.append(cur)
    return sections


def _page_at(marks: list[tuple[int, int]], offset: int) -> int:
    page = marks[0][1]
    for off, num in marks:
        if off <= offset:
            page = num
        else:
            break
    return page


def _pack(sections: list[_Section], max_chars: int) -> list[_Section]:
    """Greedily merge consecutive small sections up to `max_chars`.

    Big sections stay on their own (and get split by size later); runs of short ones
    (definitions, form fields, list items) become one coherent chunk instead of fragments.
    """
    packed: list[_Section] = []
    buf: _Section | None = None
    for sec in sections:
        if buf is not None and len(buf.text) + len(sec.text) <= max_chars:
            shift = len(buf.text)
            buf.page_marks.extend((off + shift, n) for off, n in sec.page_marks)
            buf.text += sec.text
            buf.heading = buf.heading or sec.heading
            continue
        if buf is not None:
            packed.append(buf)
        buf = _Section(sec.heading, sec.text, list(sec.page_marks))
    if buf is not None:
        packed.append(buf)
    return packed


def chunk_pages(
    pages: list[Page], chunk_tokens: int = 800, overlap_tokens: int = 120
) -> list[ChunkData]:
    """Split by section headings first, then recursively by size with overlap."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_tokens * CHARS_PER_TOKEN,
        chunk_overlap=overlap_tokens * CHARS_PER_TOKEN,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )
    chunks: list[ChunkData] = []
    for sec in _pack(_split_sections(pages), chunk_tokens * CHARS_PER_TOKEN):
        for piece in splitter.create_documents([sec.text]):
            text = piece.page_content.strip()
            if len(text) < 20:
                continue
            start = int(piece.metadata["start_index"])
            end = start + len(piece.page_content)
            chunks.append(
                ChunkData(
                    index=len(chunks),
                    text=text,
                    page_start=_page_at(sec.page_marks, start),
                    page_end=_page_at(sec.page_marks, max(start, end - 1)),
                    section=sec.heading,
                )
            )
    return chunks
