"""Tests for SQLite vector store persistence, updates, and model checks."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from doc_assistant.exceptions import VectorStoreError
from doc_assistant.models import Document, DocumentChunk, build_chunk_id
from doc_assistant.vector_store import SQLiteVectorStore


def _make_chunks(
    source_path: str,
    content_hash: str,
    texts: list[str],
) -> tuple[Document, list[DocumentChunk], list[list[float]]]:
    doc = Document(
        source_path=source_path,
        content="\n\n".join(texts),
        content_hash=content_hash,
    )
    chunks = [
        DocumentChunk(
            chunk_id=build_chunk_id(source_path, content_hash, idx),
            source_path=source_path,
            chunk_index=idx,
            content=text,
            content_hash=content_hash,
        )
        for idx, text in enumerate(texts)
    ]
    vectors = [[float(idx + 1), 0.5, 0.25] for idx in range(len(texts))]
    return doc, chunks, vectors


def test_schema_persistence_and_listing(tmp_path: Path) -> None:
    db_path = tmp_path / "test_store.db"
    doc, chunks, vectors = _make_chunks("docs/a.md", "hash_a", ["Chunk 0", "Chunk 1"])

    with SQLiteVectorStore(db_path) as store:
        store.upsert_document(doc, chunks, vectors, embedding_model="mock-embed")
        sources = store.list_sources()
        stored = store.get_all_chunks(expected_model="mock-embed")

    assert len(sources) == 1
    assert sources[0].source_path == "docs/a.md"
    assert sources[0].chunk_count == 2
    assert sources[0].embedding_model == "mock-embed"
    assert len(stored) == 2
    assert stored[0].embedding == [1.0, 0.5, 0.25]


def test_reindexing_unchanged_and_updating_changed_document(tmp_path: Path) -> None:
    db_path = tmp_path / "test_store.db"
    doc_v1, chunks_v1, vecs_v1 = _make_chunks(
        "docs/a.md",
        "hash_v1",
        ["Chunk A", "Chunk B", "Chunk C"],
    )
    doc_v2, chunks_v2, vecs_v2 = _make_chunks(
        "docs/a.md",
        "hash_v2",
        ["Updated single chunk"],
    )

    with SQLiteVectorStore(db_path) as store:
        store.upsert_document(doc_v1, chunks_v1, vecs_v1, embedding_model="mock-embed")
        assert store.is_document_current("docs/a.md", "hash_v1", "mock-embed") is True

        # Re-upserting identical version replaces cleanly without duplicates.
        store.upsert_document(doc_v1, chunks_v1, vecs_v1, embedding_model="mock-embed")
        assert len(store.get_all_chunks()) == 3

        # Updating with fewer chunks deletes stale chunks from v1.
        assert store.is_document_current("docs/a.md", "hash_v2", "mock-embed") is False
        store.upsert_document(doc_v2, chunks_v2, vecs_v2, embedding_model="mock-embed")
        remaining = store.get_all_chunks()

        assert len(remaining) == 1
        assert remaining[0].content == "Updated single chunk"
        assert remaining[0].content_hash == "hash_v2"


def test_detects_embedding_model_mismatch_without_deleting_data(tmp_path: Path) -> None:
    db_path = tmp_path / "test_store.db"
    doc, chunks, vectors = _make_chunks("docs/a.md", "hash_a", ["Chunk 0"])

    with SQLiteVectorStore(db_path) as store:
        store.upsert_document(doc, chunks, vectors, embedding_model="model-a")

        with pytest.raises(VectorStoreError, match="Embedding model mismatch"):
            store.get_all_chunks(expected_model="model-b")

        with pytest.raises(VectorStoreError, match="Embedding model mismatch"):
            store.upsert_document(doc, chunks, vectors, embedding_model="model-b")

        # Existing data remains intact.
        assert len(store.get_all_chunks(expected_model="model-a")) == 1


def test_corrupt_embedding_json_raises_vector_store_error(tmp_path: Path) -> None:
    db_path = tmp_path / "corrupt.db"
    doc, chunks, vectors = _make_chunks("docs/a.md", "hash_a", ["Chunk 0"])

    with SQLiteVectorStore(db_path) as store:
        store.upsert_document(doc, chunks, vectors, embedding_model="mock-embed")

    conn = sqlite3.connect(db_path)
    try:
        with conn:
            conn.execute("UPDATE chunks SET embedding_json = '{bad json';")
    finally:
        conn.close()

    with SQLiteVectorStore(db_path) as store:
        with pytest.raises(VectorStoreError, match="Corrupt embedding JSON"):
            store.get_all_chunks()
