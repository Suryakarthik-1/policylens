"""PDF text extraction with page numbers and an OCR fallback."""

import logging
from dataclasses import dataclass

import pymupdf

log = logging.getLogger(__name__)

MIN_TEXT_CHARS = 40  # below this a page is treated as scanned


@dataclass
class Page:
    """Text of one PDF page (1-based number)."""

    number: int
    text: str
    ocr: bool = False


def _ocr_page(page: "pymupdf.Page") -> str | None:
    """OCR a page if pytesseract + tesseract are available, else None."""
    try:
        import io

        import pytesseract
        from PIL import Image
    except ImportError:
        return None
    try:
        pix = page.get_pixmap(dpi=200)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        return str(pytesseract.image_to_string(img))
    except Exception:  # tesseract binary missing or OCR failure
        log.warning("OCR failed on page %s", page.number + 1, exc_info=True)
        return None


def extract_pages(data: bytes) -> list[Page]:
    """Extract text per page. Pages with almost no text get OCR and are flagged."""
    pages: list[Page] = []
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        for i, page in enumerate(doc):
            text = page.get_text("text")
            if len(text.strip()) < MIN_TEXT_CHARS:
                ocr_text = _ocr_page(page)
                pages.append(Page(i + 1, ocr_text or text, ocr=True))
            else:
                pages.append(Page(i + 1, text))
    return pages
