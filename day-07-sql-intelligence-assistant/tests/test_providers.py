"""Offline unit tests for MockLLMProvider, OllamaProvider, and create_provider."""

from __future__ import annotations

import io
import json
import socket
import urllib.error
from typing import Any
from unittest.mock import patch

import pytest

from sql_assistant import (
    DEFAULT_MOCK_RESPONSE_PAYLOAD,
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    MockLLMProvider,
    OllamaProvider,
    ProviderConfigurationError,
    ProviderConnectionError,
    ProviderHTTPError,
    ProviderResponseError,
    ProviderTimeoutError,
    SQLAssistantConfig,
    create_provider,
)


class _FakeHTTPResponse:
    """Minimal context-manager mock for urllib.request.urlopen."""

    def __init__(self, body: bytes, status: int = 200) -> None:
        self._body = body
        self.status = status

    def read(self, amt: int = -1) -> bytes:
        if amt is not None and amt >= 0:
            return self._body[:amt]
        return self._body

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None


def test_mock_provider_modes_and_call_recording() -> None:
    messages = [{"role": "user", "content": "Explain SCAN orders"}]

    default_mock = MockLLMProvider()
    assert default_mock.model_name == "mock-llm"
    assert json.loads(default_mock.generate(messages)) == DEFAULT_MOCK_RESPONSE_PAYLOAD
    assert default_mock.calls == [messages]

    single = MockLLMProvider(response='{"ok": true}', model_name="custom-mock")
    assert single.model_name == "custom-mock"
    assert single.generate(messages) == '{"ok": true}'

    seq = MockLLMProvider(responses=["first", "second"])
    assert seq.generate(messages) == "first"
    assert seq.generate(messages) == "second"
    with pytest.raises(ProviderResponseError, match="no remaining"):
        seq.generate(messages)

    dynamic = MockLLMProvider(response_fn=lambda msgs: f"n={len(msgs)}")
    assert dynamic.generate(messages) == "n=1"

    failing = MockLLMProvider(error=ProviderConnectionError("offline"))
    with pytest.raises(ProviderConnectionError, match="offline"):
        failing.generate(messages)


def test_create_provider_uses_config_or_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SQL_ASSISTANT_LLM_PROVIDER", raising=False)
    default_provider = create_provider()
    assert isinstance(default_provider, MockLLMProvider)

    ollama_cfg = SQLAssistantConfig(
        provider="ollama",
        model="qwen2.5-coder:7b",
        ollama_base_url="http://127.0.0.1:11435/",
        timeout_seconds=25.0,
    )
    ollama = create_provider(ollama_cfg)
    assert isinstance(ollama, OllamaProvider)
    assert ollama.model_name == "qwen2.5-coder:7b"
    assert ollama.chat_url == "http://127.0.0.1:11435/api/chat"
    assert ollama.timeout_seconds == 25.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model": "   "},
        {"base_url": ""},
        {"base_url": "ftp://localhost:11434"},
        {"base_url": "http://local host:11434"},
        {"timeout_seconds": 0},
        {"timeout_seconds": -5},
        {"timeout_seconds": True},
        {"timeout_seconds": float("nan")},
        {"max_envelope_bytes": 0},
        {"max_envelope_bytes": True},
    ],
)
def test_ollama_provider_rejects_invalid_constructor_args(
    kwargs: dict[str, object],
) -> None:
    with pytest.raises(ProviderConfigurationError):
        OllamaProvider(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_messages",
    [
        "not-a-sequence",
        [],
        ["not-a-mapping"],
        [{"role": "", "content": "hi"}],
        [{"role": "user", "content": "   "}],
    ],
)
def test_provider_rejects_invalid_messages(bad_messages: object) -> None:
    provider = MockLLMProvider()
    with pytest.raises(ProviderConfigurationError):
        provider.generate(bad_messages)  # type: ignore[arg-type]


def test_ollama_provider_request_payload_and_response_parsing() -> None:
    captured: dict[str, Any] = {}
    envelope = json.dumps(
        {
            "model": DEFAULT_OLLAMA_MODEL,
            "message": {"role": "assistant", "content": '{"summary": "ok"}'},
            "done": True,
        }
    ).encode("utf-8")

    def fake_urlopen(request: Any, timeout: float) -> _FakeHTTPResponse:
        captured["url"] = request.full_url
        captured["method"] = request.get_method()
        captured["timeout"] = timeout
        captured["body"] = json.loads(request.data.decode("utf-8"))
        return _FakeHTTPResponse(envelope)

    provider = OllamaProvider(
        model=DEFAULT_OLLAMA_MODEL,
        base_url=f"{DEFAULT_OLLAMA_BASE_URL}/",
        timeout_seconds=15.0,
        urlopen_fn=fake_urlopen,
    )
    messages = [
        {"role": "system", "content": "System"},
        {"role": "user", "content": "User"},
    ]
    result = provider.generate(messages)

    assert result == '{"summary": "ok"}'
    assert captured["url"] == "http://localhost:11434/api/chat"
    assert captured["method"] == "POST"
    assert captured["timeout"] == 15.0
    assert captured["body"] == {
        "model": DEFAULT_OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "format": "json",
    }


def test_ollama_provider_connection_timeout_and_http_errors() -> None:
    provider = OllamaProvider(timeout_seconds=5.0)
    messages = [{"role": "user", "content": "Test"}]

    with patch(
        "urllib.request.urlopen",
        side_effect=urllib.error.URLError("Connection refused"),
    ):
        with pytest.raises(ProviderConnectionError, match="Failed to connect"):
            provider.generate(messages)

    with patch("urllib.request.urlopen", side_effect=socket.timeout("timed out")):
        with pytest.raises(ProviderTimeoutError, match="timed out"):
            provider.generate(messages)

    with patch(
        "urllib.request.urlopen",
        side_effect=urllib.error.URLError(TimeoutError("timed out")),
    ):
        with pytest.raises(ProviderTimeoutError, match="timed out"):
            provider.generate(messages)

    http_err = urllib.error.HTTPError(
        url="http://localhost:11434/api/chat",
        code=404,
        msg="Not Found",
        hdrs=None,  # type: ignore[arg-type]
        fp=io.BytesIO(b'{"error": "model not found"}'),
    )
    with patch("urllib.request.urlopen", side_effect=http_err):
        with pytest.raises(ProviderHTTPError) as exc_info:
            provider.generate(messages)
    assert exc_info.value.status_code == 404
    assert "404" in str(exc_info.value)


@pytest.mark.parametrize(
    "raw_body",
    [
        b"\xff\xfe",
        b"not json",
        b'["not-an-object"]',
        b'{"error": "model failed"}',
        b'{"done": true}',
        b'{"message": {"role": "assistant", "content": "   "}}',
    ],
)
def test_ollama_provider_rejects_malformed_envelopes(raw_body: bytes) -> None:
    provider = OllamaProvider(urlopen_fn=lambda req, timeout: _FakeHTTPResponse(raw_body))
    with pytest.raises(ProviderResponseError):
        provider.generate([{"role": "user", "content": "Test"}])


def test_ollama_provider_rejects_oversized_envelope() -> None:
    oversized = b'{"message": {"content": "' + (b"x" * 200) + b'"}}'
    provider = OllamaProvider(
        urlopen_fn=lambda req, timeout: _FakeHTTPResponse(oversized),
        max_envelope_bytes=64,
    )
    with pytest.raises(ProviderResponseError, match="maximum allowed size"):
        provider.generate([{"role": "user", "content": "Test"}])
