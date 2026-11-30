import pytest

from hybrid_rag.chunking import chunk_text


def test_short_text_is_one_chunk():
    chunks = chunk_text("A short passage about recovery.", "doc", chunk_size=100, overlap=10)
    assert len(chunks) == 1
    assert chunks[0].chunk_id == "doc:0"
    assert chunks[0].doc_id == "doc"
    assert chunks[0].text == "A short passage about recovery."


def test_empty_text_returns_no_chunks():
    assert chunk_text("  \n\t ", "doc") == []


def test_windows_overlap_on_a_long_string():
    text = "a" * 30
    chunks = chunk_text(text, "doc", chunk_size=10, overlap=4)
    assert [chunk.text for chunk in chunks] == [
        "a" * 10,
        "a" * 10,
        "a" * 10,
        "a" * 10,
        "a" * 6,
    ]
    assert chunks[1].text[:4] == chunks[0].text[-4:]
    assert [chunk.position for chunk in chunks] == [0, 1, 2, 3, 4]


def test_split_prefers_a_paragraph_break():
    text = ("word " * 30).strip() + "\n\n" + ("tail " * 30).strip()
    chunks = chunk_text(text, "doc", chunk_size=80, overlap=0)
    assert len(chunks) >= 2
    assert "tail" not in chunks[0].text
    assert any("tail" in chunk.text for chunk in chunks)


def test_overlap_must_be_smaller_than_the_window():
    with pytest.raises(ValueError):
        chunk_text("hello", "doc", chunk_size=10, overlap=10)
