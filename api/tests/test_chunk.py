from app.ingest.chunk import chunk_pages, is_heading
from app.ingest.parse import Page


def test_is_heading() -> None:
    assert is_heading("SECTION 3 EXCLUSIONS")
    assert is_heading("4.2 Waiting Periods")
    assert is_heading("GENERAL CONDITIONS")
    assert not is_heading("The insurer shall pay the claim.")
    assert not is_heading("")


def test_chunks_split_on_sections_with_metadata() -> None:
    pages = [
        Page(
            1, "SECTION 1 DEFINITIONS\nAccident means a sudden unforeseen event caused externally."
        ),
        Page(2, "SECTION 2 EXCLUSIONS\nCosmetic surgery is not covered under this policy at all."),
    ]
    chunks = chunk_pages(pages)
    assert [c.section for c in chunks] == ["SECTION 1 DEFINITIONS", "SECTION 2 EXCLUSIONS"]
    assert [(c.page_start, c.page_end) for c in chunks] == [(1, 1), (2, 2)]
    assert [c.index for c in chunks] == [0, 1]


def test_long_section_is_split_with_overlap_and_page_ranges() -> None:
    sentence = "The policyholder must notify the insurer within thirty days of any claim. "
    pages = [Page(n, "SECTION 9 CLAIMS\n" * (n == 1) + sentence * 40) for n in (1, 2, 3)]
    chunks = chunk_pages(pages, chunk_tokens=200, overlap_tokens=30)
    assert len(chunks) > 3
    assert all(len(c.text) <= 200 * 4 for c in chunks)
    assert chunks[0].page_start == 1
    assert chunks[-1].page_end == 3
    assert all(c.page_start <= c.page_end for c in chunks)
    assert all(c.section == "SECTION 9 CLAIMS" for c in chunks)
    # overlap: the tail of one chunk reappears at the start of the next
    assert chunks[1].text[:40] in chunks[0].text
