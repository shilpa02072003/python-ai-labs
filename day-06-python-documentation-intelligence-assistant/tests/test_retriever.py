"""Tests for pure-Python cosine similarity, ranking, thresholding, and retrieval."""

from __future__ import annotations

import math

import pytest

from doc_assistant.embeddings import EmbeddingProvider
from doc_assistant.exceptions import RetrievalError, VectorStoreError
from doc_assistant.models import Document, DocumentChunk, build_chunk_id
from doc_assistant.retriever import Retriever, cosine_similarity
from doc_assistant.vector_store import SQLiteVectorStore


class _FixedEmbeddingProvider(EmbeddingProvider):
    def __init__(self, mapping: dict[str, list[float]], model_name: str = "fixed-embed") -> None:
        self._mapping = mapping
        self._model_name = model_name

    @property
    def model_name(self) -> str:
        return self._model_name

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._mapping[text] for text in texts]


def test_cosine_similarity_cases() -> None:
    assert pytest.approx(cosine_similarity([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])) == 1.0
    assert pytest.approx(cosine_similarity([1.0, 0.0], [0.0, 1.0])) == 0.0
    assert pytest.approx(cosine_similarity([1.0, -1.0], [-1.0, 1.0])) == -1.0
    assert cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0


@pytest.mark.parametrize(
    ("vec_a", "vec_b"),
    [
        ([], [1.0]),
        ([1.0, 2.0], [1.0]),
        ([1.0, math.nan], [1.0, 2.0]),
        ([1.0, math.inf], [1.0, 2.0]),
        ([True, 1.0], [1.0, 1.0]),
    ],
)
def test_cosine_similarity_validation_errors(vec_a: list[float], vec_b: list[float]) -> None:
    with pytest.raises(RetrievalError):
        cosine_similarity(vec_a, vec_b)


def test_retriever_ranking_threshold_topk_and_tie_breaking() -> None:
    provider = _FixedEmbeddingProvider(
        {
            "query": [1.0, 0.0],
            "exact": [1.0, 0.0],
            "tie_b": [0.8, 0.6],
            "tie_a": [0.8, 0.6],
            "low": [0.1, 0.994987],
        }
    )

    with SQLiteVectorStore(":memory:") as store:
        for path, text in [
            ("b.md", "tie_b"),
            ("a.md", "tie_a"),
            ("c.md", "exact"),
            ("d.md", "low"),
        ]:
            doc = Document(source_path=path, content=text, content_hash=f"h-{path}")
            chunk = DocumentChunk(
                chunk_id=build_chunk_id(path, doc.content_hash, 0),
                source_path=path,
                chunk_index=0,
                content=text,
                content_hash=doc.content_hash,
            )
            store.upsert_document(doc, [chunk], provider.embed([text]), provider.model_name)

        retriever = Retriever(provider, store, top_k=4, min_similarity=0.5)
        results = retriever.retrieve("query")

        # 'low' (~0.1) is filtered out and NOT included just to pad top_k=4.
        assert [r.source_path for r in results] == ["c.md", "a.md", "b.md"]
        assert results[0].similarity_score == pytest.approx(1.0)
        assert results[1].similarity_score == pytest.approx(0.8)

        # top_k limit respected.
        top_two = retriever.retrieve("query", top_k=2)
        assert [r.source_path for r in top_two] == ["c.md", "a.md"]


def test_retriever_empty_index_and_model_mismatch() -> None:
    provider_a = _FixedEmbeddingProvider({"query": [1.0, 0.0], "doc": [1.0, 0.0]}, "model-a")
    provider_b = _FixedEmbeddingProvider({"query": [1.0, 0.0]}, "model-b")

    with SQLiteVectorStore(":memory:") as store:
        retriever_a = Retriever(provider_a, store, top_k=3, min_similarity=0.3)
        assert retriever_a.retrieve("query") == []

        doc = Document(source_path="doc.md", content="doc", content_hash="h1")
        chunk = DocumentChunk(
            chunk_id=build_chunk_id("doc.md", "h1", 0),
            source_path="doc.md",
            chunk_index=0,
            content="doc",
            content_hash="h1",
        )
        store.upsert_document(doc, [chunk], [[1.0, 0.0]], "model-a")

        retriever_b = Retriever(provider_b, store, top_k=3, min_similarity=0.3)
        with pytest.raises(VectorStoreError, match="Embedding model mismatch"):
            retriever_b.retrieve("query")


def test_retriever_dimension_mismatch_between_query_and_index() -> None:
    provider = _FixedEmbeddingProvider({"query": [1.0, 0.0, 0.0]}, "model-a")
    with SQLiteVectorStore(":memory:") as store:
        doc = Document(source_path="doc.md", content="doc", content_hash="h1")
        chunk = DocumentChunk(
            chunk_id=build_chunk_id("doc.md", "h1", 0),
            source_path="doc.md",
            chunk_index=0,
            content="doc",
            content_hash="h1",
        )
        store.upsert_document(doc, [chunk], [[1.0, 0.0]], "model-a")

        retriever = Retriever(provider, store, top_k=3, min_similarity=0.3)
        with pytest.raises(RetrievalError, match="dimension mismatch"):
            retriever.retrieve("query")
