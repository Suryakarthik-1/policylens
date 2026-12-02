import json

from app.rag.jsonstream import JsonFieldStreamer

DOC = json.dumps(
    {
        "answer": 'Room rent: 2% [1].\nSay "ok" \\ done é',
        "citations": [{"source": 1, "quote": "x"}],
        "confidence": 0.9,
        "answerable": True,
    }
)


def _stream(chunk_size: int) -> str:
    s = JsonFieldStreamer("answer")
    return "".join(s.feed(DOC[i : i + chunk_size]) for i in range(0, len(DOC), chunk_size))


def test_extracts_field_for_any_chunking() -> None:
    expected = json.loads(DOC)["answer"]
    for size in (1, 2, 3, 5, 7, 64, len(DOC)):
        assert _stream(size) == expected, size


def test_ignores_text_after_field_and_other_fields() -> None:
    s = JsonFieldStreamer("answer")
    assert s.feed('{"confidence": 0.5, "answer": "hi"') == "hi"
    assert s.feed(', "x": "not this"}') == ""


def test_field_absent_yields_nothing() -> None:
    assert JsonFieldStreamer("answer").feed('{"answerable": false}') == ""
