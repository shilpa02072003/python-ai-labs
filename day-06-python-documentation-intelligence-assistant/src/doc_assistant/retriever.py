"""Pure-Python cosine similarity and deterministic chunk retriever."""

from __future__ import annotations

import math
from collections.abc import Sequence

from doc_assistant.embeddings import EmbeddingProvider
from doc_assistant.exceptions import RetrievalError
from doc_assistant.models import RetrievedChunk
from doc_assistant.vector_store import SQLiteVectorStore


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute exact cosine similarity between two dense vectors in pure Python.

    Zero-magnitude vectors safely return ``0.0``. Empty vectors, mismatched
    dimensions, or non-finite values raise ``RetrievalError``.
    """
    if not vec_a or not vec_b:
        raise RetrievalError("Cannot compute cosine similarity for empty vectors.")
    if len(vec_a) != len(vec_b):
        raise RetrievalError(
            f"Vector dimension mismatch: query has {len(vec_a)} dimensions, "
            f"stored vector has {len(vec_b)} dimensions."
        )

    dot = 0.0
    norm_a_sq = 0.0
    norm_b_sq = 0.0

    for idx, (raw_a, raw_b) in enumerate(zip(vec_a, vec_b, strict=True)):
        a = _validate_scalar(raw_a, idx, "first")
        b = _validate_scalar(raw_b, idx, "second")
        dot += a * b
        norm_a_sq += a * a
        norm_b_sq += b * b

    if norm_a_sq == 0.0 or norm_b_sq == 0.0:
        return 0.0

    similarity = dot / (math.sqrt(norm_a_sq) * math.sqrt(norm_b_sq))
    if similarity > 1.0:
        return 1.0
    if similarity < -1.0:
        return -1.0
    return similarity


def _validate_scalar(value: float, idx: int, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RetrievalError(
            f"Non-numeric component at index {idx} of {label} vector: {value!r}."
        )
    as_float = float(value)
    if not math.isfinite(as_float):
        raise RetrievalError(
            f"Non-finite component at index {idx} of {label} vector: {value!r}."
        )
    return as_float


class Retriever:
    """Embed user questions and retrieve threshold-filtered top-k chunks."""

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        vector_store: SQLiteVectorStore,
        top_k: int = 4,
        min_similarity: float = 0.35,
    ) -> None:
        if isinstance(top_k, bool) or top_k <= 0:
            raise RetrievalError("top_k must be a positive integer.")
        if (
            isinstance(min_similarity, bool)
            or not math.isfinite(min_similarity)
            or min_similarity < -1.0
            or min_similarity > 1.0
        ):
            raise RetrievalError("min_similarity must be within [-1.0, 1.0].")

        self._embedding_provider = embedding_provider
        self._vector_store = vector_store
        self._top_k = top_k
        self._min_similarity = float(min_similarity)

    def retrieve(
        self,
        question: str,
        *,
        top_k: int | None = None,
        min_similarity: float | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve up to ``top_k`` chunks meeting ``min_similarity`` for ``question``."""
        if not isinstance(question, str) or not question.strip():
            raise RetrievalError("Question must be a non-empty string.")

        effective_top_k = self._top_k if top_k is None else top_k
        if isinstance(effective_top_k, bool) or effective_top_k <= 0:
            raise RetrievalError("top_k must be a positive integer.")

        effective_min_sim = (
            self._min_similarity if min_similarity is None else float(min_similarity)
        )
        if (
            isinstance(min_similarity, bool)
            or not math.isfinite(effective_min_sim)
            or effective_min_sim < -1.0
            or effective_min_sim > 1.0
        ):
            raise RetrievalError("min_similarity must be within [-1.0, 1.0].")

        query_vector = self._embedding_provider.embed_query(question.strip())
        candidates = self._vector_store.get_all_chunks(
            expected_model=self._embedding_provider.model_name
        )
        if not candidates:
            return []

        scored: list[RetrievedChunk] = []
        for record in candidates:
            score = cosine_similarity(query_vector, record.embedding)
            if score >= effective_min_sim:
                scored.append(
                    RetrievedChunk(
                        chunk_id=record.chunk_id,
                        source_path=record.source_path,
                        chunk_index=record.chunk_index,
                        content=record.content,
                        similarity_score=score,
                    )
                )

        scored.sort(
            key=lambda item: (
                -item.similarity_score,
                item.source_path,
                item.chunk_index,
                item.chunk_id,
            )
        )
        return scored[:effective_top_k]
