"""Tests for offline MockEmbeddingProvider and mocked OllamaEmbeddingProvider."""

from __future__ import annotations

import json
import urllib.error
from io import BytesIO
from typing import Any

import pytest

from doc_assistant.embeddings import MockEmbeddingProvider, OllamaEmbeddingProvider
from doc_assistant.exceptions import (
    EmbeddingError,
    OllamaConnectionError,
    OllamaResponseError,
)


class _FakeResponse:
    def __init__(self, payload: bytes, status: int = 200) -> None:
        self._payload = payload
        self.status = status

    def read(self) -> bytes:
        return self._payload

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        return None


def test_mock_embedding_provider_is_deterministic_and_normalized() -> None:
    provider = MockEmbeddingProvider(dimension=32)
    v1 = provider.embed(["try except exception handling"])
    v2 = provider.embed(["try except exception handling"])

    assert v1 == v2
    assert len(v1[0]) == 32
    norm_sq = sum(x * x for x in v1[0])
    assert pytest.approx(norm_sq, rel=1e-6) == 1.0
    assert provider.embed([]) == []


def test_mock_embedding_provider_rejects_empty_text() -> None:
    provider = MockEmbeddingProvider()
    with pytest.raises(EmbeddingError):
        provider.embed(["   "])


def test_ollama_embedding_provider_parses_batch_response() -> None:
    captured: dict[str, Any] = {}

    def fake_urlopen(request: Any, timeout: float) -> _FakeResponse:
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        captured["body"] = json.loads(request.data.decode("utf-8"))
        body = json.dumps({"embeddings": [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]}).encode("utf-8")
        return _FakeResponse(body)

    provider = OllamaEmbeddingProvider(
        base_url="http://localhost:11434/",
        model_name="nomic-embed-text",
        timeout_seconds=45.0,
        urlopen_fn=fake_urlopen,
    )
    vectors = provider.embed(["first text", "second text"])

    assert captured["url"] == "http://localhost:11434/api/embed"
    assert captured["timeout"] == 45.0
    assert captured["body"] == {
        "model": "nomic-embed-text",
        "input": ["first text", "second text"],
    }
    assert vectors == [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]


@pytest.mark.parametrize(
    "payload",
    [
        {"embeddings": [[0.1, 0.2]]},  # count mismatch
        {"other": [[0.1, 0.2], [0.3, 0.4]]},  # missing key
        {"embeddings": "not-a-list"},
    ],
)
def test_ollama_embedding_provider_rejects_malformed_payload(payload: dict[str, Any]) -> None:
    def fake_urlopen(request: Any, timeout: float) -> _FakeResponse:
        return _FakeResponse(json.dumps(payload).encode("utf-8"))

    provider = OllamaEmbeddingProvider(urlopen_fn=fake_urlopen)
    with pytest.raises(OllamaResponseError):
        provider.embed(["one", "two"])


@pytest.mark.parametrize(
    "bad_vectors",
    [
        [[], [0.1, 0.2]],  # empty vector
        [[0.1, 0.2], [0.1, 0.2, 0.3]],  # inconsistent dimensions
        [[0.1, "bad"], [0.3, 0.4]],  # non-numeric
        [[True, 0.2], [0.3, 0.4]],  # bool rejected
    ],
)
def test_ollama_embedding_provider_rejects_invalid_vectors(bad_vectors: list[Any]) -> None:
    def fake_urlopen(request: Any, timeout: float) -> _FakeResponse:
        return _FakeResponse(json.dumps({"embeddings": bad_vectors}).encode("utf-8"))

    provider = OllamaEmbeddingProvider(urlopen_fn=fake_urlopen)
    with pytest.raises(EmbeddingError):
        provider.embed(["one", "two"])


def test_ollama_embedding_provider_rejects_nan_and_inf() -> None:
    def fake_urlopen(request: Any, timeout: float) -> _FakeResponse:
        return _FakeResponse(b'{"embeddings": [[0.1, NaN]]}')

    provider = OllamaEmbeddingProvider(urlopen_fn=fake_urlopen)
    with pytest.raises(EmbeddingError, match="non-finite"):
        provider.embed(["one"])


def test_ollama_embedding_provider_handles_connection_and_http_errors() -> None:
    def conn_error(request: Any, timeout: float) -> _FakeResponse:
        raise urllib.error.URLError("Connection refused")

    provider_conn = OllamaEmbeddingProvider(urlopen_fn=conn_error)
    with pytest.raises(OllamaConnectionError) as exc_info:
        provider_conn.embed(["hello"])
    assert isinstance(exc_info.value.__cause__, urllib.error.URLError)

    def http_error(request: Any, timeout: float) -> _FakeResponse:
        raise urllib.error.HTTPError(
            request.full_url,
            500,
            "Internal Server Error",
            hdrs=None,
            fp=BytesIO(b"model not found"),
        )

    provider_http = OllamaEmbeddingProvider(urlopen_fn=http_error)
    with pytest.raises(OllamaResponseError, match="HTTP 500"):
        provider_http.embed(["hello"])
