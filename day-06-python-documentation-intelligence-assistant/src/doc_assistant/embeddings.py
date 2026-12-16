"""Embedding provider abstraction, offline mock provider, and Ollama client."""

from __future__ import annotations

import hashlib
import json
import math
import re
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Any

from doc_assistant.exceptions import (
    EmbeddingError,
    OllamaConnectionError,
    OllamaResponseError,
)

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


class EmbeddingProvider(ABC):
    """Abstract interface for converting text sequences into dense vectors."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the identifier of the embedding model."""

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Generate one embedding vector per input string."""

    def embed_query(self, text: str) -> list[float]:
        """Generate a single embedding vector for a query string."""
        vectors = self.embed([text])
        if len(vectors) != 1:
            raise EmbeddingError("Expected exactly one embedding vector for query.")
        return vectors[0]


def validate_embedding_vectors(
    raw_vectors: Any,
    expected_count: int,
) -> list[list[float]]:
    """Validate batch embedding structure, numeric finiteness, and dimension consistency."""
    if not isinstance(raw_vectors, list):
        raise OllamaResponseError("Embedding payload 'embeddings' must be a list.")

    if len(raw_vectors) != expected_count:
        raise OllamaResponseError(
            f"Expected {expected_count} embedding vectors, received {len(raw_vectors)}."
        )

    if expected_count == 0:
        return []

    validated: list[list[float]] = []
    expected_dim: int | None = None

    for idx, vec in enumerate(raw_vectors):
        if not isinstance(vec, list) or len(vec) == 0:
            raise EmbeddingError(
                f"Embedding vector at index {idx} must be a non-empty list."
            )

        if expected_dim is None:
            expected_dim = len(vec)
        elif len(vec) != expected_dim:
            raise EmbeddingError(
                f"Inconsistent embedding dimension at index {idx}: "
                f"expected {expected_dim}, got {len(vec)}."
            )

        parsed_vec: list[float] = []
        for elem in vec:
            if isinstance(elem, bool) or not isinstance(elem, (int, float)):
                raise EmbeddingError(
                    f"Embedding vector at index {idx} contains non-numeric value: {elem!r}."
                )
            value = float(elem)
            if not math.isfinite(value):
                raise EmbeddingError(
                    f"Embedding vector at index {idx} contains non-finite value: {elem!r}."
                )
            parsed_vec.append(value)

        validated.append(parsed_vec)

    return validated


class MockEmbeddingProvider(EmbeddingProvider):
    """Deterministic offline embedding provider using hashed token projections.

    Produces normalized vectors without network calls so tests can verify
    retrieval ranking, thresholding, and persistence deterministically.
    """

    def __init__(
        self,
        model_name: str = "mock-embed",
        dimension: int = 256,
    ) -> None:
        if not model_name.strip():
            raise EmbeddingError("Mock model_name must not be empty.")
        if isinstance(dimension, bool) or dimension <= 0:
            raise EmbeddingError("Mock embedding dimension must be a positive integer.")
        self._model_name = model_name.strip()
        self._dimension = dimension

    @property
    def model_name(self) -> str:
        return self._model_name

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not isinstance(texts, list):
            raise EmbeddingError("texts must be provided as a list of strings.")
        if not texts:
            return []

        vectors: list[list[float]] = []
        for idx, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise EmbeddingError(f"Input text at index {idx} must be non-empty.")
            vectors.append(self._embed_single(text))
        return vectors

    def _embed_single(self, text: str) -> list[float]:
        vec = [0.0] * self._dimension
        tokens = _TOKEN_RE.findall(text.lower())

        features: list[tuple[str, float]] = []
        for token in tokens:
            features.append((f"w:{token}", 2.0))
            if len(token) >= 4:
                for pos in range(len(token) - 2):
                    features.append((f"g:{token[pos : pos + 3]}", 0.25))

        if not features:
            features.append((f"raw:{text}", 1.0))

        for feature, weight in features:
            digest = hashlib.sha256(feature.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % self._dimension
            vec[bucket] += weight

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]


class OllamaEmbeddingProvider(EmbeddingProvider):
    """Embedding provider backed by a local Ollama server (`POST /api/embed`)."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model_name: str = "nomic-embed-text",
        timeout_seconds: float = 180.0,
        urlopen_fn: Callable[..., Any] | None = None,
    ) -> None:
        cleaned_url = base_url.strip().rstrip("/")
        if not cleaned_url:
            raise EmbeddingError("Ollama base_url must not be empty.")
        if not model_name.strip():
            raise EmbeddingError("Ollama embedding model_name must not be empty.")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise EmbeddingError("timeout_seconds must be positive.")

        self._base_url = cleaned_url
        self._model_name = model_name.strip()
        self._timeout_seconds = float(timeout_seconds)
        self._urlopen = urlopen_fn or urllib.request.urlopen

    @property
    def model_name(self) -> str:
        return self._model_name

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not isinstance(texts, list):
            raise EmbeddingError("texts must be provided as a list of strings.")
        if not texts:
            return []

        for idx, item in enumerate(texts):
            if not isinstance(item, str) or not item.strip():
                raise EmbeddingError(
                    f"Input text at index {idx} must be a non-empty string."
                )

        endpoint = f"{self._base_url}/api/embed"
        payload = json.dumps(
            {
                "model": self._model_name,
                "input": texts,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            endpoint,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        raw_body = self._send_request(request, endpoint)
        data = self._parse_json(raw_body)
        if "embeddings" not in data:
            raise OllamaResponseError(
                "Ollama /api/embed response is missing required 'embeddings' field."
            )

        return validate_embedding_vectors(data["embeddings"], expected_count=len(texts))

    def _send_request(self, request: urllib.request.Request, endpoint: str) -> bytes:
        try:
            with self._urlopen(request, timeout=self._timeout_seconds) as response:
                status = getattr(response, "status", 200)
                if status < 200 or status >= 300:
                    raise OllamaResponseError(
                        f"Ollama embedding request failed with HTTP status {status}."
                    )
                return response.read()
        except OllamaResponseError:
            raise
        except urllib.error.HTTPError as exc:
            detail = _read_http_error_detail(exc)
            raise OllamaResponseError(
                f"Ollama embedding endpoint returned HTTP {exc.code}: {detail}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise OllamaConnectionError(
                f"Unable to reach Ollama at {endpoint}. Ensure Ollama is running locally."
            ) from exc

    @staticmethod
    def _parse_json(raw_body: bytes) -> dict[str, Any]:
        try:
            decoded = raw_body.decode("utf-8")
            parsed = json.loads(decoded)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise OllamaResponseError(
                "Ollama embedding endpoint returned invalid JSON."
            ) from exc

        if not isinstance(parsed, dict):
            raise OllamaResponseError(
                "Ollama embedding response JSON must be an object."
            )
        return parsed


def _read_http_error_detail(exc: urllib.error.HTTPError) -> str:
    try:
        body = exc.read().decode("utf-8", errors="replace").strip()
        return body[:300] if body else exc.reason or "Unknown HTTP error"
    except OSError:
        return str(exc.reason or "Unknown HTTP error")
