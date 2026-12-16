"""End-to-end tests for configuration, DocumentationAssistant, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.main import run_cli
from doc_assistant.answer_generator import AnswerGenerator, MockAnswerGenerator
from doc_assistant.assistant import DocumentationAssistant
from doc_assistant.chunker import TextChunker
from doc_assistant.config import AssistantConfig
from doc_assistant.document_loader import DocumentLoader
from doc_assistant.embeddings import MockEmbeddingProvider
from doc_assistant.exceptions import ConfigurationError, RetrievalError
from doc_assistant.models import RetrievedChunk
from doc_assistant.prompts import INSUFFICIENT_EVIDENCE_MESSAGE
from doc_assistant.retriever import Retriever
from doc_assistant.vector_store import SQLiteVectorStore


class _SpyAnswerGenerator(AnswerGenerator):
    def __init__(self, response: str) -> None:
        self.calls = 0
        self._response = response

    @property
    def model_name(self) -> str:
        return "spy-llm"

    def generate(self, question: str, retrieved_chunks: list[RetrievedChunk]) -> str:
        self.calls += 1
        return self._response


def test_config_from_env_normalizes_and_validates(tmp_path: Path) -> None:
    cfg = AssistantConfig.from_env(
        {
            "DOC_ASSISTANT_OLLAMA_BASE_URL": "http://localhost:11434///",
            "DOC_ASSISTANT_EMBEDDING_MODEL": "nomic-embed-text",
            "DOC_ASSISTANT_LLM_MODEL": "qwen2.5-coder:7b",
            "DOC_ASSISTANT_TIMEOUT_SECONDS": "120",
            "DOC_ASSISTANT_CHUNK_SIZE": "800",
            "DOC_ASSISTANT_CHUNK_OVERLAP": "100",
            "DOC_ASSISTANT_TOP_K": "5",
            "DOC_ASSISTANT_MIN_SIMILARITY": "0.4",
            "DOC_ASSISTANT_DATABASE_PATH": str(tmp_path / "db.sqlite"),
        }
    )
    assert cfg.ollama_base_url == "http://localhost:11434"
    assert cfg.chunk_size == 800
    assert cfg.chunk_overlap == 100
    assert cfg.top_k == 5
    assert cfg.min_similarity == 0.4


@pytest.mark.parametrize(
    "overrides",
    [
        {"DOC_ASSISTANT_OLLAMA_BASE_URL": "ftp://invalid"},
        {"DOC_ASSISTANT_CHUNK_SIZE": "0"},
        {"DOC_ASSISTANT_CHUNK_OVERLAP": "-1"},
        {"DOC_ASSISTANT_CHUNK_OVERLAP": "1000"},
        {"DOC_ASSISTANT_TOP_K": "0"},
        {"DOC_ASSISTANT_TIMEOUT_SECONDS": "-5"},
        {"DOC_ASSISTANT_MIN_SIMILARITY": "1.5"},
        {"DOC_ASSISTANT_MIN_SIMILARITY": "-1.5"},
        {"DOC_ASSISTANT_CHUNK_SIZE": "not-an-int"},
    ],
)
def test_config_rejects_invalid_values(overrides: dict[str, str]) -> None:
    with pytest.raises(ConfigurationError):
        AssistantConfig.from_env(overrides)


def test_assistant_end_to_end_ingest_update_ask_and_abstention(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    guide_file = docs_dir / "exceptions.md"
    guide_file.write_text(
        "# Python Exceptions\n\n"
        "Use try and except blocks to catch specific exceptions such as ValueError.\n\n"
        "The finally clause always runs cleanup code before leaving the try statement.",
        encoding="utf-8",
    )
    db_path = tmp_path / "assistant.db"
    config = AssistantConfig(
        chunk_size=120,
        chunk_overlap=20,
        top_k=3,
        min_similarity=0.2,
        database_path=db_path,
    )

    embedder = MockEmbeddingProvider()
    generator = MockAnswerGenerator()

    with SQLiteVectorStore(db_path) as store:
        retriever = Retriever(
            embedder,
            store,
            top_k=config.top_k,
            min_similarity=config.min_similarity,
        )
        assistant = DocumentationAssistant(
            document_loader=DocumentLoader(),
            chunker=TextChunker(config.chunk_size, config.chunk_overlap),
            embedding_provider=embedder,
            vector_store=store,
            retriever=retriever,
            answer_generator=generator,
            config=config,
        )

        first = assistant.ingest_directory(docs_dir)
        assert first.discovered_files == 1
        assert first.indexed_documents == 1
        assert first.skipped_unchanged == 0
        assert first.total_chunks_written >= 2

        # Re-ingesting unchanged docs skips re-embedding.
        second = assistant.ingest_directory(docs_dir)
        assert second.indexed_documents == 0
        assert second.skipped_unchanged == 1

        # Grounded answer succeeds with retrieved evidence.
        answer = assistant.ask("How does Python finally cleanup work?")
        assert answer.evidence_sufficient is True
        assert answer.sources == ["exceptions.md"]
        assert len(answer.retrieved_chunks) >= 1
        assert answer.retrieved_chunks[0].chunk_id in answer.answer

        # Updating document replaces old chunks cleanly.
        guide_file.write_text("Raising custom exceptions uses the raise statement.", encoding="utf-8")
        third = assistant.ingest_directory(docs_dir)
        assert third.indexed_documents == 1
        assert third.total_chunks_written == 1
        sources = assistant.list_sources()
        assert len(sources) == 1
        assert sources[0].chunk_count == 1

        with pytest.raises(RetrievalError):
            assistant.ask("   ")


def test_insufficient_evidence_skips_llm_call_when_nothing_retrieved(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "exceptions.md").write_text(
        "Python uses try, except, finally, and raise for exception handling.",
        encoding="utf-8",
    )
    db_path = tmp_path / "assistant.db"
    config = AssistantConfig(min_similarity=0.95, database_path=db_path)
    embedder = MockEmbeddingProvider()
    spy_llm = _SpyAnswerGenerator("Should never be called")

    with SQLiteVectorStore(db_path) as store:
        retriever = Retriever(embedder, store, top_k=3, min_similarity=0.95)
        assistant = DocumentationAssistant(
            document_loader=DocumentLoader(),
            chunker=TextChunker(),
            embedding_provider=embedder,
            vector_store=store,
            retriever=retriever,
            answer_generator=spy_llm,
            config=config,
        )
        assistant.ingest_directory(docs_dir)

        result = assistant.ask("What is the capital of France?")
        assert spy_llm.calls == 0
        assert result.evidence_sufficient is False
        assert result.sources == []
        assert result.retrieved_chunks == []
        assert result.answer == INSUFFICIENT_EVIDENCE_MESSAGE


def test_llm_abstention_marks_evidence_insufficient_while_preserving_chunks(
    tmp_path: Path,
) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "exceptions.md").write_text(
        "Python uses try, except, finally, and raise for exception handling.",
        encoding="utf-8",
    )
    db_path = tmp_path / "assistant.db"
    config = AssistantConfig(min_similarity=0.0, database_path=db_path)
    embedder = MockEmbeddingProvider()
    spy_llm = _SpyAnswerGenerator(INSUFFICIENT_EVIDENCE_MESSAGE)

    with SQLiteVectorStore(db_path) as store:
        retriever = Retriever(embedder, store, top_k=3, min_similarity=0.0)
        assistant = DocumentationAssistant(
            document_loader=DocumentLoader(),
            chunker=TextChunker(),
            embedding_provider=embedder,
            vector_store=store,
            retriever=retriever,
            answer_generator=spy_llm,
            config=config,
        )
        assistant.ingest_directory(docs_dir)

        result = assistant.ask("Does Python use asyncio event loops here?")
        assert spy_llm.calls == 1
        assert result.evidence_sufficient is False
        assert len(result.retrieved_chunks) == 1
        assert result.sources == ["exceptions.md"]


def test_cli_ingest_ask_sources_and_error_exit_codes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "python_errors.md").write_text(
        "# Python Errors\nUse try and except to handle ValueError safely.",
        encoding="utf-8",
    )
    db_path = tmp_path / "cli.db"
    monkeypatch.setenv("DOC_ASSISTANT_DATABASE_PATH", str(db_path))
    monkeypatch.setenv("DOC_ASSISTANT_MIN_SIMILARITY", "0.1")

    # 1. Ingest via CLI
    rc = run_cli(["ingest", "--source", str(docs_dir), "--mock", "--json"])
    assert rc == 0
    ingest_out = json.loads(capsys.readouterr().out)
    assert ingest_out["indexed_documents"] == 1

    # 2. Sources via CLI
    rc = run_cli(["sources", "--mock", "--json"])
    assert rc == 0
    sources_out = json.loads(capsys.readouterr().out)
    assert len(sources_out) == 1
    assert sources_out[0]["source_path"] == "python_errors.md"

    # 3. Ask via CLI
    rc = run_cli(["ask", "How do I handle ValueError with try and except?", "--mock", "--json"])
    assert rc == 0
    ask_out = json.loads(capsys.readouterr().out)
    assert ask_out["evidence_sufficient"] is True
    assert ask_out["sources"] == ["python_errors.md"]

    # 4. Validation error returns non-zero exit code without traceback
    rc = run_cli(["ask", "   ", "--mock"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "Error:" in err
    assert "Traceback" not in err

    # 5. Missing directory returns exit code 1 cleanly
    rc = run_cli(["ingest", "--source", str(tmp_path / "missing"), "--mock"])
    assert rc == 1
    err = capsys.readouterr().err
    assert "Error:" in err
    assert "Traceback" not in err
