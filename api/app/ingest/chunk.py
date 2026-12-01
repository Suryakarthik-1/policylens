"""Structure-aware chunking that keeps page ranges and section headings."""

import re
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.ingest.parse import Page

CHARS_PER_TOKEN = 4

# Headings typical of policy wordings: "SECTION 3", "4.2 Exclusions", "PART B - COVER", ALL CAPS.
_HEADING = re.compile(
    r"^(?:(?:section|part|chapter|schedule|clause|article)\s+[\w.]+.*"
    r"|\d+(?:\.\d+)*\.?\s+[A-Z][^\n]{2,80}"
    r"|[A-Z][A-Z0-9 &/,()'-]{3,80})$",
    re.IGNORECASE,
)


@dataclass
class ChunkData:
    """A chunk ready for embedding."""

    index: int
    text: str
    page_start: int
    page_end: int
    section: str | None


def is_heading(line: str) -> bool:
    """Heuristic: short line that looks like a numbered/capitalised heading."""
    s = line.strip()
    if not s or len(s) > 90 or s.endswith((".", ",", ";")):
        return False
    if s.isupper() and len(s) >= 4:
        return True
    return bool(_HEADING.match(s)) and not s.islower()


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
    for sec in _split_sections(pages):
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
