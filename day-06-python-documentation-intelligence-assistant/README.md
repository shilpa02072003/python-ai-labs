# Python Documentation Intelligence Assistant

A standalone, local-first Retrieval-Augmented Generation (RAG) application built with Python's standard library, `sqlite3`, and local Ollama models.

This project demonstrates the core engineering mechanics of a RAG pipeline from scratch—without hiding the architecture behind external RAG or vector-database frameworks.

## Why RAG Is Useful

Large Language Models (LLMs) have static training knowledge and can hallucinate APIs or implementation details when asked about project-specific or local documentation. Retrieval-Augmented Generation solves this by:

1. **Grounding answers in local evidence**: Relevant documentation chunks are retrieved at query time and supplied to the model with explicit chunk identifiers.
2. **Keeping data local**: Local files are indexed into a local SQLite database and queried through a local Ollama server—no cloud APIs or external vector services are required.
3. **Supporting updates without retraining**: Changing or adding a Markdown/text file only requires re-indexing that document.
4. **Enabling explicit abstention**: When retrieved evidence is absent or below threshold, the assistant refuses to fabricate an answer.

## Architecture

```text
+-------------------+     +-----------------+     +----------------------+
|  data/documents/  | --> | DocumentLoader  | --> |     TextChunker      |
|   (.md, .txt)     |     | (UTF-8, SHA256) |     | (char-based overlap) |
+-------------------+     +-----------------+     +----------------------+
                                                             |
                                                             v
+-------------------+     +-----------------+     +----------------------+
|   AssistantAnswer | <-- | AnswerGenerator | <-- |  EmbeddingProvider   |
| (grounded + cites)|     | (POST /api/chat)|     |  (POST /api/embed)   |
+-------------------+     +-----------------+     +----------------------+
         ^                         ^                         |
         |                         |                         v
         |                +-----------------+     +----------------------+
         +--------------- |    Retriever    | <-- |  SQLiteVectorStore   |
                          | (pure-Py cosine)|     |  (documents, chunks) |
                          +-----------------+     +----------------------+
```

### Component Responsibilities

- **`doc_assistant.config`**: Loads and validates `DOC_ASSISTANT_*` environment settings.
- **`doc_assistant.models`**: Typed dataclasses (`Document`, `DocumentChunk`, `RetrievedChunk`, `AssistantAnswer`, `IndexedSourceInfo`, `IndexingSummary`) and deterministic chunk ID generation.
- **`doc_assistant.exceptions`**: Domain-specific exception hierarchy with preserved exception chaining (`__cause__`).
- **`doc_assistant.document_loader`**: Deterministic recursive discovery of `.md` and `.txt` files, UTF-8 reading, SHA-256 hashing, path-escape protection, and exclusion of database/storage files.
- **`doc_assistant.chunker`**: Character-based overlapping text splitter that prefers paragraph (`\n\n`) and line (`\n`) boundaries while preserving all non-whitespace content.
- **`doc_assistant.embeddings`**: `EmbeddingProvider` interface with `MockEmbeddingProvider` (deterministic offline hashing) and `OllamaEmbeddingProvider` (`POST /api/embed` via `urllib.request`) including strict batch, finiteness, and dimension checks.
- **`doc_assistant.vector_store`**: Transactional `sqlite3` persistence (`documents` and `chunks` tables), parameterized SQL, incremental re-indexing, stale-chunk replacement, and embedding model mismatch protection.
- **`doc_assistant.retriever`**: Exact cosine similarity in pure Python, deterministic tie-breaking, `top_k` capping, and `min_similarity` threshold filtering.
- **`doc_assistant.prompts`**: Prompt-injection-resistant system instructions treating retrieved chunks as untrusted data, plus structured `<evidence>` user prompts.
- **`doc_assistant.answer_generator`**: `AnswerGenerator` interface with `MockAnswerGenerator` and `OllamaAnswerGenerator` (`POST /api/chat` non-streaming via `urllib.request`).
- **`doc_assistant.assistant`**: `DocumentationAssistant` orchestrating ingestion, retrieval sufficiency checks, generation, and source listing.
- **`app/main.py`**: CLI (`ingest`, `ask`, `sources`) with `--help`, readable terminal output, optional `--json`, and clean non-zero exit codes.

## Technology Stack

- **Language**: Python 3.14+ (standard library: `urllib.request`, `sqlite3`, `hashlib`, `math`, `json`, `argparse`, `pathlib`, `dataclasses`)
- **Local Embedding Model**: `nomic-embed-text` via Ollama (`POST /api/embed`)
- **Local LLM**: `qwen2.5-coder:7b` via Ollama (`POST /api/chat`)
- **Testing**: `pytest` (offline with deterministic mock providers and mocked HTTP responses)

## Prerequisites

- Python 3.14 (or 3.11+)
- [Ollama](https://ollama.com/) installed and running locally at `http://localhost:11434`

### Ollama Model Setup

Pull the required local models manually (the CLI never downloads models automatically):

```powershell
ollama pull nomic-embed-text
ollama pull qwen2.5-coder:7b
```

## Installation

From inside `day-06-python-documentation-intelligence-assistant/`:

```powershell
py -m pip install -r requirements.txt
```

## Environment Configuration

All settings are configurable through environment variables:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `DOC_ASSISTANT_OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama server base URL (trailing slashes stripped) |
| `DOC_ASSISTANT_EMBEDDING_MODEL` | `nomic-embed-text` | Embedding model name used for both documents and queries |
| `DOC_ASSISTANT_LLM_MODEL` | `qwen2.5-coder:7b` | Chat completion model name |
| `DOC_ASSISTANT_TIMEOUT_SECONDS` | `180` | HTTP request timeout in seconds (`> 0`) |
| `DOC_ASSISTANT_CHUNK_SIZE` | `1000` | Maximum target characters per chunk (`> 0`) |
| `DOC_ASSISTANT_CHUNK_OVERLAP` | `150` | Character overlap between consecutive chunks (`0 <= overlap < chunk_size`) |
| `DOC_ASSISTANT_TOP_K` | `4` | Maximum retrieved chunks (`> 0`) |
| `DOC_ASSISTANT_MIN_SIMILARITY` | `0.35` | Minimum cosine similarity threshold in `[-1.0, 1.0]` |
| `DOC_ASSISTANT_DATABASE_PATH` | `storage/doc_assistant.db` | Path to local SQLite database (gitignored) |

## Usage

### 1. Index Documentation

```powershell
py app/main.py ingest --source data/documents
```

Re-running `ingest` skips unchanged documents automatically. Use `--reindex` to rebuild the index (required if you change `DOC_ASSISTANT_EMBEDDING_MODEL`):

```powershell
py app/main.py ingest --source data/documents --reindex
```

### 2. List Indexed Sources

```powershell
py app/main.py sources
```

### 3. Ask Questions

```powershell
py app/main.py ask "How does Python handle exceptions?"
```

Optional flags:

- `--top-k <N>`: Override `DOC_ASSISTANT_TOP_K`
- `--min-similarity <FLOAT>`: Override `DOC_ASSISTANT_MIN_SIMILARITY`
- `--json`: Print structured JSON output
- `--mock`: Run with deterministic offline mock providers (no Ollama needed)

### Sample Output

```text
Question: How does Python handle exceptions?
Model: qwen2.5-coder:7b
Evidence sufficient: yes

Answer:
Python uses exceptions to signal errors and unwind the call stack until a matching
handler is found. You can intercept specific errors using `try` and `except` blocks
[sample_python_docs.md#chunk-0-...], run guaranteed cleanup code in a `finally`
clause [sample_python_docs.md#chunk-1-...], and trigger errors explicitly with `raise`
[sample_python_docs.md#chunk-2-...].

Retrieved sources:
  - sample_python_docs.md

Retrieved chunks:
  - sample_python_docs.md#chunk-0-... (source=sample_python_docs.md, index=0, score=0.7142)
```

## Testing

All unit tests run completely offline without Ollama, network access, or cloud credentials:

```powershell
py -m pytest -v
```

Tests use temporary directories and temporary/in-memory SQLite databases and do not modify `storage/doc_assistant.db`.

## Design Decisions & Educational Notes

- **Character-based chunking (not token-based)**: Avoids tokenizer dependencies and stays pure Python. Chunk boundaries approximate token budgets and prefer `\n\n` and `\n` breaks before hard character splits.
- **Exact linear cosine similarity search**: Intended for small local corpora (tens to low thousands of chunks). Exact search is deterministic, transparent, and requires no approximate nearest-neighbor (ANN) index.
- **Model-specific retrieval threshold calibration**: Cosine similarity distributions vary substantially across embedding models (`nomic-embed-text`, `mxbai-embed-text`, etc.) and document styles. No single threshold is universally optimal; calibrate `DOC_ASSISTANT_MIN_SIMILARITY` against evaluation queries from your actual corpus and model.
- **Retrieval relevance vs. factual support**: A high cosine similarity score means a chunk shares semantic or lexical proximity with the query—it does *not* prove the chunk actually contains the answer. The pipeline separates **retrieval sufficiency** (whether any chunk clears `min_similarity`) from **generation grounding** (the LLM must still abstain if the retrieved text does not support answering the question).
- **Security & reliability**: Indexed documentation is treated strictly as untrusted data (never executed as Python code, never placed in system-level prompt instructions), all SQL uses parameterized queries, and embedding model mismatches are rejected rather than silently comparing incompatible vector spaces.

## Known Limitations

- Requires a running local Ollama instance with the configured models pulled for live embeddings and answers.
- Character-based chunking may split mid-sentence on dense text without paragraph breaks and does not align exactly with model token counts.
- Exact linear similarity scan over SQLite rows scales linearly with chunk count and is suited for small local documentation sets rather than large-scale corpora.
- Single-turn question answering only (no multi-turn conversation history or query rewriting).
- No incremental deletion of documents removed from disk unless `--reindex` is run.

## Future Improvements

- Optional token-aware and Markdown-heading-aware chunking.
- Hybrid lexical (BM25 / SQLite FTS5) + dense vector retrieval with score fusion.
- Automated evaluation harness for calibrating `min_similarity` and measuring citation faithfulness.
- Support for pruning deleted source files during incremental `ingest`.
