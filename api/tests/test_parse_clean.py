from app.ingest.clean import clean_pages
from app.ingest.parse import Page, extract_pages

from .conftest import make_pdf


def test_extract_pages_keeps_page_numbers(policy_pdf: bytes) -> None:
    pages = extract_pages(policy_pdf)
    assert [p.number for p in pages] == [1, 2, 3]
    assert "Cosmetic surgery" in pages[2].text
    assert not any(p.ocr for p in pages)


def test_blank_page_is_flagged_for_ocr() -> None:
    pages = extract_pages(make_pdf(["Real content " * 10, ""]))
    assert pages[1].ocr is True
    assert pages[0].ocr is False


def test_clean_removes_repeated_headers_and_page_numbers() -> None:
    pages = [Page(i, f"ACME LTD\nBody text {i} here.\nPage {i} of 3") for i in (1, 2, 3)]
    cleaned = clean_pages(pages)
    for p in cleaned:
        assert "ACME LTD" not in p.text
        assert "Page" not in p.text
        assert "Body text" in p.text


def test_clean_joins_hyphenated_words() -> None:
    [p] = clean_pages([Page(1, "The hospital-\nisation benefit applies.")])
    assert "hospitalisation" in p.text
