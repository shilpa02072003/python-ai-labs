"""Character-based text chunking with overlap and boundary preference.

Note: This first implementation uses character-based chunking rather than
token-based chunking to avoid external tokenizer dependencies.
"""

from __future__ import annotations

from collections.abc import Sequence

from doc_assistant.exceptions import ChunkingError
from doc_assistant.models import Document, DocumentChunk, build_chunk_id


class TextChunker:
    """Split documents into deterministic overlapping character-based chunks."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 150) -> None:
        if isinstance(chunk_size, bool) or chunk_size <= 0:
            raise ChunkingError("chunk_size must be a positive integer.")
        if (
            isinstance(chunk_overlap, bool)
            or chunk_overlap < 0
            or chunk_overlap >= chunk_size
        ):
            raise ChunkingError(
                "chunk_overlap must be non-negative and smaller than chunk_size."
            )
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_document(self, document: Document) -> list[DocumentChunk]:
        """Split a single ``Document`` into non-empty ``DocumentChunk`` instances."""
        text = document.content
        if not text or not text.strip():
            return []

        chunks: list[DocumentChunk] = []
        n = len(text)
        start = 0
        chunk_index = 0

        while start < n:
            if n - start <= self.chunk_size:
                split_end = n
            else:
                split_end = self._find_split_end(text, start)

            raw_slice = text[start:split_end]
            cleaned = raw_slice.strip()
            if cleaned:
                chunk_id = build_chunk_id(
                    document.source_path,
                    document.content_hash,
                    chunk_index,
                )
                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        source_path=document.source_path,
                        chunk_index=chunk_index,
                        content=cleaned,
                        content_hash=document.content_hash,
                    )
                )
                chunk_index += 1

            if split_end >= n:
                break

            next_start = split_end - self.chunk_overlap
            if next_start <= start:
                next_start = start + 1
            start = next_start

        return chunks

    def chunk_documents(self, documents: Sequence[Document]) -> list[DocumentChunk]:
        """Chunk an ordered sequence of documents."""
        all_chunks: list[DocumentChunk] = []
        for document in documents:
            all_chunks.extend(self.chunk_document(document))
        return all_chunks

    def _find_split_end(self, text: str, start: int) -> int:
        end_limit = min(start + self.chunk_size, len(text))
        # Ensure any chosen boundary leaves forward progress beyond overlap.
        min_acceptable = min(
            end_limit,
            start + max(self.chunk_overlap + 1, self.chunk_size // 2),
        )
        window = text[start:end_limit]

        # 1. Prefer paragraph boundary ("\n\n").
        para_idx = window.rfind("\n\n", min_acceptable - start)
        if para_idx != -1:
            return start + para_idx + 2

        # 2. Prefer single newline ("\n").
        line_idx = window.rfind("\n", min_acceptable - start)
        if line_idx != -1:
            return start + line_idx + 1

        # 3. Prefer space boundary (" ").
        space_idx = window.rfind(" ", min_acceptable - start)
        if space_idx != -1:
            return start + space_idx + 1

        # 4. Fallback to exact character cut so long unbroken lines never lose content.
        return end_limit
