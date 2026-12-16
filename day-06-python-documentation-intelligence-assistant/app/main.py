"""Command-line interface for the Python Documentation Intelligence Assistant."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from doc_assistant.answer_generator import (
    AnswerGenerator,
    MockAnswerGenerator,
    OllamaAnswerGenerator,
)
from doc_assistant.assistant import DocumentationAssistant
from doc_assistant.chunker import TextChunker
from doc_assistant.config import AssistantConfig
from doc_assistant.document_loader import DocumentLoader
from doc_assistant.embeddings import (
    EmbeddingProvider,
    MockEmbeddingProvider,
    OllamaEmbeddingProvider,
)
from doc_assistant.exceptions import DocumentAssistantError
from doc_assistant.retriever import Retriever
from doc_assistant.vector_store import SQLiteVectorStore


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the CLI."""
    parser = argparse.ArgumentParser(
        prog="doc-assistant",
        description=(
            "Local-first RAG assistant for querying local Markdown and text "
            "documentation using SQLite and Ollama."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser(
        "ingest",
        help="Discover, chunk, embed, and store documentation files in SQLite.",
    )
    ingest_parser.add_argument(
        "--source",
        required=True,
        help="Path to the directory containing .md and .txt documentation.",
    )
    ingest_parser.add_argument(
        "--reindex",
        action="store_true",
        help="Clear the existing index before ingesting (required when switching embedding models).",
    )
    ingest_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the indexing summary as JSON.",
    )
    ingest_parser.add_argument(
        "--mock",
        action="store_true",
        help="Use deterministic offline mock providers instead of Ollama.",
    )

    ask_parser = subparsers.add_parser(
        "ask",
        help="Ask a question grounded in the indexed documentation.",
    )
    ask_parser.add_argument(
        "question",
        help="Question to answer using retrieved documentation.",
    )
    ask_parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Override the maximum number of retrieved chunks.",
    )
    ask_parser.add_argument(
        "--min-similarity",
        type=float,
        default=None,
        help="Override the minimum cosine similarity threshold in [-1.0, 1.0].",
    )
    ask_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the structured answer as JSON.",
    )
    ask_parser.add_argument(
        "--mock",
        action="store_true",
        help="Use deterministic offline mock providers instead of Ollama.",
    )

    sources_parser = subparsers.add_parser(
        "sources",
        help="List indexed documents and chunk counts stored in SQLite.",
    )
    sources_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the source list as JSON.",
    )
    sources_parser.add_argument(
        "--mock",
        action="store_true",
        help="Use deterministic offline mock providers instead of Ollama.",
    )

    return parser


def create_assistant(
    config: AssistantConfig,
    *,
    use_mock: bool = False,
) -> tuple[DocumentationAssistant, SQLiteVectorStore]:
    """Wire together the RAG components for either Ollama or offline mock mode."""
    provider_env = os.environ.get("DOC_ASSISTANT_PROVIDER", "").strip().lower()
    mock_mode = use_mock or provider_env == "mock"

    embedding_provider: EmbeddingProvider
    answer_generator: AnswerGenerator

    if mock_mode:
        embedding_provider = MockEmbeddingProvider()
        answer_generator = MockAnswerGenerator()
    else:
        embedding_provider = OllamaEmbeddingProvider(
            base_url=config.ollama_base_url,
            model_name=config.embedding_model,
            timeout_seconds=config.timeout_seconds,
        )
        answer_generator = OllamaAnswerGenerator(
            base_url=config.ollama_base_url,
            model_name=config.llm_model,
            timeout_seconds=config.timeout_seconds,
        )

    vector_store = SQLiteVectorStore(config.database_path)
    document_loader = DocumentLoader()
    chunker = TextChunker(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
    )
    retriever = Retriever(
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        top_k=config.top_k,
        min_similarity=config.min_similarity,
    )
    assistant = DocumentationAssistant(
        document_loader=document_loader,
        chunker=chunker,
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        retriever=retriever,
        answer_generator=answer_generator,
        config=config,
    )
    return assistant, vector_store


def run_cli(argv: Sequence[str] | None = None) -> int:
    """Execute the CLI and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    store: SQLiteVectorStore | None = None
    try:
        config = AssistantConfig.from_env()
        assistant, store = create_assistant(config, use_mock=bool(args.mock))

        if args.command == "ingest":
            summary = assistant.ingest_directory(
                args.source,
                reindex=bool(args.reindex),
            )
            if args.json:
                print(json.dumps(summary.to_dict(), indent=2))
            else:
                print("Ingestion complete")
                print(f"  Discovered files   : {summary.discovered_files}")
                print(f"  Indexed documents  : {summary.indexed_documents}")
                print(f"  Skipped unchanged  : {summary.skipped_unchanged}")
                print(f"  Chunks written     : {summary.total_chunks_written}")
                print(f"  Embedding model    : {summary.embedding_model}")
                print(f"  Database           : {config.database_path}")
            return 0

        if args.command == "ask":
            if not args.question.strip():
                print("Error: Question must not be empty.", file=sys.stderr)
                return 2
            result = assistant.ask(
                args.question,
                top_k=args.top_k,
                min_similarity=args.min_similarity,
            )
            if args.json:
                print(json.dumps(result.to_dict(), indent=2))
            else:
                print(f"Question: {result.question}")
                print(f"Model: {result.model}")
                print(
                    f"Evidence sufficient: {'yes' if result.evidence_sufficient else 'no'}"
                )
                print()
                print("Answer:")
                print(result.answer)
                print()
                if result.sources:
                    print("Retrieved sources:")
                    for src in result.sources:
                        print(f"  - {src}")
                else:
                    print("Retrieved sources: none")
                if result.retrieved_chunks:
                    print()
                    print("Retrieved chunks:")
                    for chunk in result.retrieved_chunks:
                        print(
                            f"  - {chunk.chunk_id} "
                            f"(source={chunk.source_path}, index={chunk.chunk_index}, "
                            f"score={chunk.similarity_score:.4f})"
                        )
            return 0

        if args.command == "sources":
            sources = assistant.list_sources()
            if args.json:
                print(json.dumps([src.to_dict() for src in sources], indent=2))
            elif not sources:
                print(f"No indexed documents found in {config.database_path}.")
            else:
                print(f"Indexed sources ({len(sources)}):")
                for src in sources:
                    print(
                        f"  - {src.source_path} | chunks={src.chunk_count} | "
                        f"model={src.embedding_model} | hash={src.content_hash[:12]} | "
                        f"updated={src.updated_at}"
                    )
            return 0

        parser.print_help()
        return 2
    except DocumentAssistantError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except Exception:
        print(
            "Error: An unexpected failure occurred. Check configuration and inputs.",
            file=sys.stderr,
        )
        return 1
    finally:
        if store is not None:
            store.close()


def main() -> int:
    """CLI entrypoint."""
    return run_cli()


if __name__ == "__main__":
    raise SystemExit(main())
