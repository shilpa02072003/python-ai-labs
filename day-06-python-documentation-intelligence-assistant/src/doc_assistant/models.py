"""Typed data models for the RAG pipeline."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any


def build_chunk_id(source_path: str, content_hash: str, chunk_index: int) -> str:
    """Create a deterministic, collision-resistant chunk identifier."""
    if chunk_index < 0:
        raise ValueError("chunk_index must be non-negative.")
    digest = hashlib.sha256(
        f"{source_path}\0{content_hash}\0{chunk_index}".encode("utf-8")
    ).hexdigest()[:10]
    return f"{source_path}#chunk-{chunk_index}-{digest}"


@dataclass(frozen=True, slots=True)
class Document:
    """Represents a loaded source document."""

    source_path: str
    content: str
    content_hash: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize document metadata and content to a plain dictionary."""
        return {
            "source_path": self.source_path,
            "content": self.content,
            "content_hash": self.content_hash,
        }


@dataclass(frozen=True, slots=True)
class DocumentChunk:
    """Represents a deterministic slice of a source document."""

    chunk_id: str
    source_path: str
    chunk_index: int
    content: str
    content_hash: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize chunk details to a plain dictionary."""
        return {
            "chunk_id": self.chunk_id,
            "source_path": self.source_path,
            "chunk_index": self.chunk_index,
            "content": self.content,
            "content_hash": self.content_hash,
        }


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """Represents a chunk retrieved from the vector store with its similarity score."""

    chunk_id: str
    source_path: str
    chunk_index: int
    content: str
    similarity_score: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize retrieved chunk details to a plain dictionary."""
        return {
            "chunk_id": self.chunk_id,
            "source_path": self.source_path,
            "chunk_index": self.chunk_index,
            "content": self.content,
            "similarity_score": self.similarity_score,
        }


@dataclass(frozen=True, slots=True)
class AssistantAnswer:
    """Structured answer returned by DocumentationAssistant."""

    question: str
    answer: str
    sources: list[str] = field(default_factory=list)
    evidence_sufficient: bool = False
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    model: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize the structured answer for CLI JSON output or logging."""
        return {
            "question": self.question,
            "answer": self.answer,
            "sources": list(self.sources),
            "evidence_sufficient": self.evidence_sufficient,
            "retrieved_chunks": [chunk.to_dict() for chunk in self.retrieved_chunks],
            "model": self.model,
        }


@dataclass(frozen=True, slots=True)
class IndexedSourceInfo:
    """Summary metadata for a document stored in the SQLite vector store."""

    source_path: str
    content_hash: str
    chunk_count: int
    embedding_model: str
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize indexed source metadata to a plain dictionary."""
        return {
            "source_path": self.source_path,
            "content_hash": self.content_hash,
            "chunk_count": self.chunk_count,
            "embedding_model": self.embedding_model,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True, slots=True)
class IndexingSummary:
    """Summary returned after ingesting a documentation directory."""

    discovered_files: int
    indexed_documents: int
    skipped_unchanged: int
    total_chunks_written: int
    embedding_model: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize indexing statistics to a plain dictionary."""
        return {
            "discovered_files": self.discovered_files,
            "indexed_documents": self.indexed_documents,
            "skipped_unchanged": self.skipped_unchanged,
            "total_chunks_written": self.total_chunks_written,
            "embedding_model": self.embedding_model,
        }
