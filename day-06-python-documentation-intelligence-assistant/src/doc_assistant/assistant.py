"""End-to-end RAG orchestration for indexing and grounded question answering."""

from __future__ import annotations

from pathlib import Path

from doc_assistant.answer_generator import AnswerGenerator
from doc_assistant.chunker import TextChunker
from doc_assistant.config import AssistantConfig
from doc_assistant.document_loader import DocumentLoader
from doc_assistant.embeddings import EmbeddingProvider
from doc_assistant.exceptions import RetrievalError
from doc_assistant.models import AssistantAnswer, IndexedSourceInfo, IndexingSummary
from doc_assistant.prompts import INSUFFICIENT_EVIDENCE_MESSAGE
from doc_assistant.retriever import Retriever
from doc_assistant.vector_store import SQLiteVectorStore


class DocumentationAssistant:
    """Coordinates document loading, chunking, embedding, retrieval, and generation."""

    def __init__(
        self,
        document_loader: DocumentLoader,
        chunker: TextChunker,
        embedding_provider: EmbeddingProvider,
        vector_store: SQLiteVectorStore,
        retriever: Retriever,
        answer_generator: AnswerGenerator,
        config: AssistantConfig,
        embedding_batch_size: int = 32,
    ) -> None:
        if isinstance(embedding_batch_size, bool) or embedding_batch_size <= 0:
            raise ValueError("embedding_batch_size must be a positive integer.")

        self._document_loader = document_loader
        self._chunker = chunker
        self._embedding_provider = embedding_provider
        self._vector_store = vector_store
        self._retriever = retriever
        self._answer_generator = answer_generator
        self._config = config
        self._embedding_batch_size = embedding_batch_size

    def ingest_directory(
        self,
        path: Path | str,
        *,
        reindex: bool = False,
    ) -> IndexingSummary:
        """Discover, chunk, embed, and persist documentation from ``path``."""
        documents = self._document_loader.load_directory(path)
        model_name = self._embedding_provider.model_name

        if reindex:
            self._vector_store.clear()
        else:
            self._vector_store.ensure_model_compatible(model_name)

        indexed_documents = 0
        skipped_unchanged = 0
        total_chunks_written = 0

        for document in documents:
            if not reindex and self._vector_store.is_document_current(
                document.source_path,
                document.content_hash,
                model_name,
            ):
                skipped_unchanged += 1
                continue

            chunks = self._chunker.chunk_document(document)
            if not chunks:
                continue

            embeddings = self._embed_in_batches([chunk.content for chunk in chunks])
            self._vector_store.upsert_document(
                document=document,
                chunks=chunks,
                embeddings=embeddings,
                embedding_model=model_name,
            )
            indexed_documents += 1
            total_chunks_written += len(chunks)

        return IndexingSummary(
            discovered_files=len(documents),
            indexed_documents=indexed_documents,
            skipped_unchanged=skipped_unchanged,
            total_chunks_written=total_chunks_written,
            embedding_model=model_name,
        )

    def ask(
        self,
        question: str,
        *,
        top_k: int | None = None,
        min_similarity: float | None = None,
    ) -> AssistantAnswer:
        """Answer ``question`` grounded strictly in retrieved documentation evidence."""
        if not isinstance(question, str) or not question.strip():
            raise RetrievalError("Question must be a non-empty string.")

        cleaned_question = question.strip()
        retrieved_chunks = self._retriever.retrieve(
            cleaned_question,
            top_k=top_k,
            min_similarity=min_similarity,
        )

        if not retrieved_chunks:
            return AssistantAnswer(
                question=cleaned_question,
                answer=INSUFFICIENT_EVIDENCE_MESSAGE,
                sources=[],
                evidence_sufficient=False,
                retrieved_chunks=[],
                model=self._answer_generator.model_name,
            )

        answer_text = self._answer_generator.generate(cleaned_question, retrieved_chunks)
        evidence_sufficient = not _is_abstention(answer_text)
        sources = list(dict.fromkeys(chunk.source_path for chunk in retrieved_chunks))

        return AssistantAnswer(
            question=cleaned_question,
            answer=answer_text,
            sources=sources,
            evidence_sufficient=evidence_sufficient,
            retrieved_chunks=retrieved_chunks,
            model=self._answer_generator.model_name,
        )

    def list_sources(self) -> list[IndexedSourceInfo]:
        """Return metadata for all documents currently indexed in SQLite."""
        return self._vector_store.list_sources()

    def _embed_in_batches(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._embedding_batch_size):
            batch = texts[start : start + self._embedding_batch_size]
            vectors.extend(self._embedding_provider.embed(batch))
        return vectors


def _is_abstention(answer_text: str) -> bool:
    normalized = " ".join(answer_text.strip().lower().split())
    target = " ".join(INSUFFICIENT_EVIDENCE_MESSAGE.lower().split())
    return target in normalized or normalized.startswith("insufficient evidence")
