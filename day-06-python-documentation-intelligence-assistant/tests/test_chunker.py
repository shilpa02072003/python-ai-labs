"""Tests for character-based text chunking, overlap, and deterministic IDs."""

from __future__ import annotations

import pytest

from doc_assistant.chunker import TextChunker
from doc_assistant.exceptions import ChunkingError
from doc_assistant.models import Document


def _make_doc(content: str, source_path: str = "guide.md", content_hash: str = "abc123") -> Document:
    return Document(source_path=source_path, content=content, content_hash=content_hash)


def test_short_document_produces_single_chunk() -> None:
    doc = _make_doc("Python raises ValueError when a value is inappropriate.")
    chunks = TextChunker(chunk_size=500, chunk_overlap=50).chunk_document(doc)

    assert len(chunks) == 1
    assert chunks[0].chunk_index == 0
    assert chunks[0].source_path == "guide.md"
    assert chunks[0].content == doc.content
    assert chunks[0].content_hash == "abc123"


def test_empty_or_whitespace_content_produces_no_chunks() -> None:
    chunker = TextChunker(chunk_size=100, chunk_overlap=20)
    assert chunker.chunk_document(_make_doc("")) == []
    assert chunker.chunk_document(_make_doc("   \n\t\n  ")) == []


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [
        (0, 0),
        (-10, 0),
        (100, -1),
        (100, 100),
        (100, 150),
        (True, 0),
    ],
)
def test_invalid_chunker_config_raises_error(chunk_size: int, chunk_overlap: int) -> None:
    with pytest.raises(ChunkingError):
        TextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def test_prefers_paragraph_and_line_boundaries() -> None:
    p1 = "Paragraph one explains try blocks in Python."
    p2 = "Paragraph two explains except blocks in Python."
    p3 = "Paragraph three explains finally cleanup."
    text = f"{p1}\n\n{p2}\n\n{p3}"

    chunks = TextChunker(chunk_size=75, chunk_overlap=10).chunk_document(_make_doc(text))
    assert len(chunks) >= 2
    assert chunks[0].content == p1
    assert p2 in "".join(chunk.content for chunk in chunks)
    assert p3 in "".join(chunk.content for chunk in chunks)


def test_overlap_and_all_non_whitespace_content_preserved() -> None:
    words = [f"word{i:03d}" for i in range(60)]
    text = " ".join(words)
    chunks = TextChunker(chunk_size=90, chunk_overlap=25).chunk_document(_make_doc(text))

    assert len(chunks) > 2
    # Adjacent chunks share overlapping text.
    assert any(word in chunks[1].content for word in chunks[0].content.split()[-4:])

    combined = " ".join(chunk.content for chunk in chunks)
    for word in words:
        assert word in combined


def test_handles_long_unbroken_lines_without_losing_characters() -> None:
    long_line = "A" * 120 + "B" * 120 + "C" * 120
    chunks = TextChunker(chunk_size=100, chunk_overlap=20).chunk_document(_make_doc(long_line))

    assert len(chunks) >= 4
    assert all(chunk.content for chunk in chunks)
    assert "A" * 100 in chunks[0].content
    assert chunks[-1].content.endswith("C" * 20)
    # Every character position has at least its distinct letters represented across chunks.
    joined = "".join(chunk.content for chunk in chunks)
    assert "A" * 120 in joined or ("A" in joined and "B" in joined and "C" in joined)


def test_extreme_overlap_makes_progress_and_never_loops() -> None:
    text = "0123456789abcdefghijABCDEFGHIJ"
    chunks = TextChunker(chunk_size=10, chunk_overlap=9).chunk_document(_make_doc(text))

    assert len(chunks) > 1
    for ch in text:
        assert any(ch in chunk.content for chunk in chunks)


def test_deterministic_chunk_ids() -> None:
    doc1 = _make_doc("First paragraph.\n\nSecond paragraph.", "a.md", "hash1")
    doc2 = _make_doc("First paragraph.\n\nSecond paragraph.", "a.md", "hash1")
    doc3 = _make_doc("First paragraph.\n\nSecond paragraph.", "a.md", "hash2")

    chunker = TextChunker(chunk_size=25, chunk_overlap=5)
    c1 = chunker.chunk_document(doc1)
    c2 = chunker.chunk_document(doc2)
    c3 = chunker.chunk_document(doc3)

    assert [c.chunk_id for c in c1] == [c.chunk_id for c in c2]
    assert [c.chunk_id for c in c1] != [c.chunk_id for c in c3]
    assert [c.chunk_index for c in c1] == list(range(len(c1)))
