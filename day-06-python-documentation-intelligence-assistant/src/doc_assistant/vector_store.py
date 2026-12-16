"""SQLite persistence layer for indexed documents, chunks, and vectors."""

from __future__ import annotations

import json
import math
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from doc_assistant.exceptions import VectorStoreError
from doc_assistant.models import Document, DocumentChunk, IndexedSourceInfo


@dataclass(frozen=True, slots=True)
class StoredChunkRecord:
    """Chunk and embedding vector loaded from SQLite for similarity search."""

    chunk_id: str
    source_path: str
    chunk_index: int
    content: str
    content_hash: str
    embedding: list[float]
    embedding_model: str


class SQLiteVectorStore:
    """Transactional SQLite store for document metadata, chunks, and embeddings."""

    def __init__(self, database_path: Path | str) -> None:
        self._database_path = str(database_path)
        if self._database_path != ":memory:":
            db_file = Path(self._database_path)
            try:
                db_file.parent.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                raise VectorStoreError(
                    f"Unable to create directory for SQLite database: {db_file.parent}"
                ) from exc

        try:
            self._conn = sqlite3.connect(self._database_path)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA foreign_keys = ON;")
            self._initialize_schema()
        except sqlite3.Error as exc:
            raise VectorStoreError(
                f"Failed to initialize SQLite vector store at {self._database_path}."
            ) from exc

    def __enter__(self) -> SQLiteVectorStore:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        try:
            self._conn.close()
        except sqlite3.Error as exc:
            raise VectorStoreError("Failed to close SQLite vector store.") from exc

    def _initialize_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    source_path TEXT PRIMARY KEY,
                    content_hash TEXT NOT NULL,
                    embedding_model TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    source_path TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    embedding_dim INTEGER NOT NULL,
                    embedding_model TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE (source_path, chunk_index),
                    FOREIGN KEY (source_path) REFERENCES documents(source_path) ON DELETE CASCADE
                );
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_chunks_source_path
                ON chunks (source_path);
                """
            )

    def clear(self) -> None:
        """Remove all indexed documents and chunks (used only on explicit re-index)."""
        try:
            with self._conn:
                self._conn.execute("DELETE FROM chunks;")
                self._conn.execute("DELETE FROM documents;")
        except sqlite3.Error as exc:
            raise VectorStoreError("Failed to clear vector store contents.") from exc

    def get_indexed_models(self) -> set[str]:
        """Return distinct embedding model identifiers currently present in the store."""
        try:
            doc_rows = self._conn.execute(
                "SELECT DISTINCT embedding_model FROM documents;"
            ).fetchall()
            chunk_rows = self._conn.execute(
                "SELECT DISTINCT embedding_model FROM chunks;"
            ).fetchall()
        except sqlite3.Error as exc:
            raise VectorStoreError("Failed to inspect indexed embedding models.") from exc

        models = {str(row["embedding_model"]) for row in doc_rows}
        models.update(str(row["embedding_model"]) for row in chunk_rows)
        return models

    def ensure_model_compatible(self, embedding_model: str) -> None:
        """Verify the index does not contain vectors from a different embedding model."""
        existing_models = self.get_indexed_models()
        if not existing_models:
            return
        if existing_models != {embedding_model}:
            found = ", ".join(sorted(existing_models))
            raise VectorStoreError(
                f"Embedding model mismatch: index uses [{found}], but configured model is "
                f"'{embedding_model}'. Re-index with --reindex before indexing or querying."
            )

    def is_document_current(
        self,
        source_path: str,
        content_hash: str,
        embedding_model: str,
    ) -> bool:
        """Return True if ``source_path`` is already stored with matching hash and model."""
        try:
            row = self._conn.execute(
                """
                SELECT d.content_hash, d.embedding_model, COUNT(c.chunk_id) AS chunk_count
                FROM documents AS d
                LEFT JOIN chunks AS c ON c.source_path = d.source_path
                WHERE d.source_path = ?
                GROUP BY d.source_path;
                """,
                (source_path,),
            ).fetchone()
        except sqlite3.Error as exc:
            raise VectorStoreError(
                f"Failed to check document status for '{source_path}'."
            ) from exc

        if row is None:
            return False
        return (
            row["content_hash"] == content_hash
            and row["embedding_model"] == embedding_model
            and int(row["chunk_count"]) > 0
        )

    def upsert_document(
        self,
        document: Document,
        chunks: Sequence[DocumentChunk],
        embeddings: Sequence[Sequence[float]],
        embedding_model: str,
    ) -> None:
        """Atomically insert or replace a document and all of its chunks and vectors."""
        if len(chunks) != len(embeddings):
            raise VectorStoreError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
            )
        if not chunks:
            raise VectorStoreError(
                f"Cannot store document '{document.source_path}' without chunks."
            )

        self.ensure_model_compatible(embedding_model)
        timestamp = datetime.now(timezone.utc).isoformat()

        serialized_rows: list[tuple[str, str, int, str, str, str, int, str, str]] = []
        for chunk, vec in zip(chunks, embeddings, strict=True):
            if chunk.source_path != document.source_path:
                raise VectorStoreError(
                    f"Chunk source_path '{chunk.source_path}' does not match "
                    f"document '{document.source_path}'."
                )
            validated_vec = _validate_vector(vec, chunk.chunk_id)
            serialized_rows.append(
                (
                    chunk.chunk_id,
                    chunk.source_path,
                    chunk.chunk_index,
                    chunk.content,
                    chunk.content_hash,
                    json.dumps(validated_vec),
                    len(validated_vec),
                    embedding_model,
                    timestamp,
                )
            )

        try:
            with self._conn:
                self._conn.execute(
                    "DELETE FROM chunks WHERE source_path = ?;",
                    (document.source_path,),
                )
                self._conn.execute(
                    """
                    INSERT INTO documents (source_path, content_hash, embedding_model, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(source_path) DO UPDATE SET
                        content_hash = excluded.content_hash,
                        embedding_model = excluded.embedding_model,
                        updated_at = excluded.updated_at;
                    """,
                    (
                        document.source_path,
                        document.content_hash,
                        embedding_model,
                        timestamp,
                    ),
                )
                self._conn.executemany(
                    """
                    INSERT INTO chunks (
                        chunk_id,
                        source_path,
                        chunk_index,
                        content,
                        content_hash,
                        embedding_json,
                        embedding_dim,
                        embedding_model,
                        created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    serialized_rows,
                )
        except sqlite3.Error as exc:
            raise VectorStoreError(
                f"Failed to persist document '{document.source_path}' to SQLite."
            ) from exc

    def list_sources(self) -> list[IndexedSourceInfo]:
        """Return indexed documents and their chunk counts ordered by source path."""
        try:
            rows = self._conn.execute(
                """
                SELECT
                    d.source_path,
                    d.content_hash,
                    d.embedding_model,
                    d.updated_at,
                    COUNT(c.chunk_id) AS chunk_count
                FROM documents AS d
                LEFT JOIN chunks AS c ON c.source_path = d.source_path
                GROUP BY d.source_path
                ORDER BY d.source_path ASC;
                """
            ).fetchall()
        except sqlite3.Error as exc:
            raise VectorStoreError("Failed to list indexed documents.") from exc

        return [
            IndexedSourceInfo(
                source_path=str(row["source_path"]),
                content_hash=str(row["content_hash"]),
                chunk_count=int(row["chunk_count"]),
                embedding_model=str(row["embedding_model"]),
                updated_at=str(row["updated_at"]),
            )
            for row in rows
        ]

    def get_all_chunks(
        self,
        expected_model: str | None = None,
    ) -> list[StoredChunkRecord]:
        """Load all stored chunks and vectors, optionally enforcing model consistency."""
        if expected_model is not None:
            self.ensure_model_compatible(expected_model)

        try:
            rows = self._conn.execute(
                """
                SELECT
                    chunk_id,
                    source_path,
                    chunk_index,
                    content,
                    content_hash,
                    embedding_json,
                    embedding_dim,
                    embedding_model
                FROM chunks
                ORDER BY source_path ASC, chunk_index ASC;
                """
            ).fetchall()
        except sqlite3.Error as exc:
            raise VectorStoreError("Failed to read stored chunks from SQLite.") from exc

        records: list[StoredChunkRecord] = []
        for row in rows:
            chunk_id = str(row["chunk_id"])
            vector = _deserialize_vector(
                row["embedding_json"],
                int(row["embedding_dim"]),
                chunk_id,
            )
            records.append(
                StoredChunkRecord(
                    chunk_id=chunk_id,
                    source_path=str(row["source_path"]),
                    chunk_index=int(row["chunk_index"]),
                    content=str(row["content"]),
                    content_hash=str(row["content_hash"]),
                    embedding=vector,
                    embedding_model=str(row["embedding_model"]),
                )
            )
        return records


def _validate_vector(vector: Sequence[float], chunk_id: str) -> list[float]:
    if not vector:
        raise VectorStoreError(f"Chunk '{chunk_id}' has an empty embedding vector.")
    result: list[float] = []
    for elem in vector:
        if isinstance(elem, bool) or not isinstance(elem, (int, float)):
            raise VectorStoreError(
                f"Chunk '{chunk_id}' embedding contains non-numeric value: {elem!r}."
            )
        value = float(elem)
        if not math.isfinite(value):
            raise VectorStoreError(
                f"Chunk '{chunk_id}' embedding contains non-finite value: {elem!r}."
            )
        result.append(value)
    return result


def _deserialize_vector(
    raw_json: str,
    expected_dim: int,
    chunk_id: str,
) -> list[float]:
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise VectorStoreError(
            f"Corrupt embedding JSON stored for chunk '{chunk_id}'."
        ) from exc

    if not isinstance(parsed, list):
        raise VectorStoreError(
            f"Stored embedding for chunk '{chunk_id}' is not a list."
        )
    vector = _validate_vector(parsed, chunk_id)
    if len(vector) != expected_dim:
        raise VectorStoreError(
            f"Stored embedding dimension mismatch for chunk '{chunk_id}': "
            f"expected {expected_dim}, got {len(vector)}."
        )
    return vector
