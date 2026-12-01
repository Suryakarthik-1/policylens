from app.rag.citations import quote_in_text


def test_exact_quote_matches_despite_whitespace_and_case() -> None:
    text = "Room rent is covered up to\n1% of the  sum insured per day."
    assert quote_in_text("room rent is covered up to 1% of the sum insured", text)


def test_near_exact_quote_matches() -> None:
    text = "Injuries from adventure sports are excluded from cover."
    assert quote_in_text("Injuries from adventure sport are excluded", text)  # one char off


def test_fabricated_quote_rejected() -> None:
    text = "Cosmetic surgery is not covered."
    assert not quote_in_text("Cosmetic surgery is covered up to Rs 50,000", text)
    assert not quote_in_text("", text)


def test_curly_quotes_and_hyphen_breaks_normalised() -> None:
    text = "The insured’s hospital-\nisation benefit"
    assert quote_in_text("the insured's hospitalisation benefit", text)
