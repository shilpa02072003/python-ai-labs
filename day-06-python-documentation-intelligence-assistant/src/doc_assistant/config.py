"""Environment-based configuration for the Python Documentation Intelligence Assistant."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from doc_assistant.exceptions import ConfigurationError

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_EMBEDDING_MODEL = "nomic-embed-text"
DEFAULT_LLM_MODEL = "qwen2.5-coder:7b"
DEFAULT_TIMEOUT_SECONDS = 180.0
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 150
DEFAULT_TOP_K = 4
DEFAULT_MIN_SIMILARITY = 0.35
DEFAULT_DATABASE_PATH = Path("storage/doc_assistant.db")


@dataclass(frozen=True, slots=True)
class AssistantConfig:
    """Validated runtime configuration for the RAG pipeline."""

    ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    llm_model: str = DEFAULT_LLM_MODEL
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    chunk_size: int = DEFAULT_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    top_k: int = DEFAULT_TOP_K
    min_similarity: float = DEFAULT_MIN_SIMILARITY
    database_path: Path = DEFAULT_DATABASE_PATH

    def __post_init__(self) -> None:
        normalized_url = self.ollama_base_url.strip().rstrip("/")
        parsed = urlparse(normalized_url)
        if not normalized_url or parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ConfigurationError(
                "DOC_ASSISTANT_OLLAMA_BASE_URL must be a valid http(s) URL."
            )
        object.__setattr__(self, "ollama_base_url", normalized_url)

        embedding_model = self.embedding_model.strip()
        if not embedding_model:
            raise ConfigurationError("DOC_ASSISTANT_EMBEDDING_MODEL must not be empty.")
        object.__setattr__(self, "embedding_model", embedding_model)

        llm_model = self.llm_model.strip()
        if not llm_model:
            raise ConfigurationError("DOC_ASSISTANT_LLM_MODEL must not be empty.")
        object.__setattr__(self, "llm_model", llm_model)

        if (
            isinstance(self.timeout_seconds, bool)
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
        ):
            raise ConfigurationError("DOC_ASSISTANT_TIMEOUT_SECONDS must be positive.")

        if isinstance(self.chunk_size, bool) or self.chunk_size <= 0:
            raise ConfigurationError("DOC_ASSISTANT_CHUNK_SIZE must be a positive integer.")

        if (
            isinstance(self.chunk_overlap, bool)
            or self.chunk_overlap < 0
            or self.chunk_overlap >= self.chunk_size
        ):
            raise ConfigurationError(
                "DOC_ASSISTANT_CHUNK_OVERLAP must be non-negative and smaller than chunk_size."
            )

        if isinstance(self.top_k, bool) or self.top_k <= 0:
            raise ConfigurationError("DOC_ASSISTANT_TOP_K must be a positive integer.")

        if (
            isinstance(self.min_similarity, bool)
            or not math.isfinite(self.min_similarity)
            or self.min_similarity < -1.0
            or self.min_similarity > 1.0
        ):
            raise ConfigurationError(
                "DOC_ASSISTANT_MIN_SIMILARITY must be within [-1.0, 1.0]."
            )

        db_path = Path(self.database_path) if not isinstance(self.database_path, Path) else self.database_path
        if not str(db_path).strip():
            raise ConfigurationError("DOC_ASSISTANT_DATABASE_PATH must not be empty.")
        object.__setattr__(self, "database_path", db_path)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> AssistantConfig:
        """Build and validate configuration from environment variables."""
        source = os.environ if env is None else env
        return cls(
            ollama_base_url=source.get(
                "DOC_ASSISTANT_OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL
            ),
            embedding_model=source.get(
                "DOC_ASSISTANT_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL
            ),
            llm_model=source.get("DOC_ASSISTANT_LLM_MODEL", DEFAULT_LLM_MODEL),
            timeout_seconds=_parse_float(
                source.get("DOC_ASSISTANT_TIMEOUT_SECONDS"),
                DEFAULT_TIMEOUT_SECONDS,
                "DOC_ASSISTANT_TIMEOUT_SECONDS",
            ),
            chunk_size=_parse_int(
                source.get("DOC_ASSISTANT_CHUNK_SIZE"),
                DEFAULT_CHUNK_SIZE,
                "DOC_ASSISTANT_CHUNK_SIZE",
            ),
            chunk_overlap=_parse_int(
                source.get("DOC_ASSISTANT_CHUNK_OVERLAP"),
                DEFAULT_CHUNK_OVERLAP,
                "DOC_ASSISTANT_CHUNK_OVERLAP",
            ),
            top_k=_parse_int(
                source.get("DOC_ASSISTANT_TOP_K"),
                DEFAULT_TOP_K,
                "DOC_ASSISTANT_TOP_K",
            ),
            min_similarity=_parse_float(
                source.get("DOC_ASSISTANT_MIN_SIMILARITY"),
                DEFAULT_MIN_SIMILARITY,
                "DOC_ASSISTANT_MIN_SIMILARITY",
            ),
            database_path=Path(
                source.get("DOC_ASSISTANT_DATABASE_PATH", str(DEFAULT_DATABASE_PATH))
            ),
        )


def _parse_int(raw: str | None, default: int, name: str) -> int:
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be a valid integer, got {raw!r}.") from exc


def _parse_float(raw: str | None, default: float, name: str) -> float:
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be a valid number, got {raw!r}.") from exc
