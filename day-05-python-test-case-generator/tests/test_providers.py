"""Tests for LLM providers (MockLLMProvider and mocked OllamaProvider)."""

from __future__ import annotations

import io
import json
import socket
import sys
import urllib.error
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from test_generator.exceptions import (
    ProviderConfigurationError,
    ProviderConnectionError,
    ProviderHTTPError,
    ProviderResponseError,
    ProviderTimeoutError,
)
from test_generator.providers import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    MockLLMProvider,
    OllamaProvider,
    ProviderConfig,
    create_provider,
)


class _FakeHTTPResponse:
    """Minimal context-manager mock for urllib.request.urlopen."""

    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None


def test_mock_provider_supports_single_sequence_and_callable_responses() -> None:
    messages = [{"role": "user", "content": "Hello"}]

    single = MockLLMProvider(response="custom-json")
    assert single.generate(messages) == "custom-json"
    assert single.calls == [messages]

    seq = MockLLMProvider(responses=["first", "second"])
    assert seq.generate(messages) == "first"
    assert seq.generate(messages) == "second"
    with pytest.raises(ProviderResponseError, match="no remaining"):
        seq.generate(messages)

    dynamic = MockLLMProvider(
        response_fn=lambda msgs: f"count={len(msgs)}:{msgs[0]['content']}"
    )
    assert dynamic.generate(messages) == "count=1:Hello"


def test_provider_config_from_env_defaults_and_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in (
        "TEST_GENERATOR_LLM_PROVIDER",
        "TEST_GENERATOR_LLM_MODEL",
        "TEST_GENERATOR_OLLAMA_BASE_URL",
        "TEST_GENERATOR_LLM_TIMEOUT_SECONDS",
    ):
        monkeypatch.delenv(var, raising=False)

    default_cfg = ProviderConfig.from_env()
    assert default_cfg.provider == "mock"
    assert default_cfg.model == DEFAULT_OLLAMA_MODEL
    assert default_cfg.ollama_base_url == DEFAULT_OLLAMA_BASE_URL
    assert default_cfg.timeout_seconds == 60.0
    assert isinstance(create_provider(default_cfg), MockLLMProvider)

    monkeypatch.setenv("TEST_GENERATOR_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("TEST_GENERATOR_LLM_MODEL", "llama3.1:8b")
    monkeypatch.setenv("TEST_GENERATOR_OLLAMA_BASE_URL", "http://127.0.0.1:11435/")
    monkeypatch.setenv("TEST_GENERATOR_LLM_TIMEOUT_SECONDS", "25")

    ollama_cfg = ProviderConfig.from_env()
    provider = create_provider(ollama_cfg)
    assert isinstance(provider, OllamaProvider)
    assert provider.model == "llama3.1:8b"
    assert provider.chat_url == "http://127.0.0.1:11435/api/chat"
    assert provider.timeout_seconds == 25.0


@pytest.mark.parametrize(
    "env_updates",
    [
        {"TEST_GENERATOR_LLM_PROVIDER": "openai"},
        {"TEST_GENERATOR_LLM_TIMEOUT_SECONDS": "abc"},
        {"TEST_GENERATOR_LLM_TIMEOUT_SECONDS": "0"},
        {"TEST_GENERATOR_LLM_TIMEOUT_SECONDS": "-5"},
    ],
)
def test_provider_config_rejects_invalid_env_values(
    monkeypatch: pytest.MonkeyPatch, env_updates: dict[str, str]
) -> None:
    for key, value in env_updates.items():
        monkeypatch.setenv(key, value)

    with pytest.raises(ProviderConfigurationError):
        ProviderConfig.from_env()


def test_ollama_provider_rejects_invalid_constructor_args() -> None:
    with pytest.raises(ProviderConfigurationError):
        OllamaProvider(model="   ")
    with pytest.raises(ProviderConfigurationError):
        OllamaProvider(base_url="ftp://localhost:11434")
    with pytest.raises(ProviderConfigurationError):
        OllamaProvider(timeout_seconds=0)


def test_ollama_provider_request_construction_and_valid_response() -> None:
    provider = OllamaProvider(
        model="qwen2.5-coder:7b",
        base_url="http://localhost:11434/",
        timeout_seconds=15.0,
    )
    messages = [
        {"role": "system", "content": "Return JSON."},
        {"role": "user", "content": "Login requirement"},
    ]
    ollama_envelope = json.dumps(
        {
            "model": "qwen2.5-coder:7b",
            "message": {"role": "assistant", "content": '{"ok": true}'},
            "done": True,
        }
    ).encode("utf-8")

    captured: dict[str, Any] = {}

    def fake_urlopen(request: Any, timeout: float) -> _FakeHTTPResponse:
        captured["url"] = request.full_url
        captured["method"] = request.get_method()
        captured["headers"] = dict(request.header_items())
        captured["body"] = json.loads(request.data.decode("utf-8"))
        captured["timeout"] = timeout
        return _FakeHTTPResponse(ollama_envelope)

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        result = provider.generate(messages)

    assert result == '{"ok": true}'
    assert captured["url"] == "http://localhost:11434/api/chat"
    assert captured["method"] == "POST"
    assert captured["timeout"] == 15.0
    assert captured["body"]["model"] == "qwen2.5-coder:7b"
    assert captured["body"]["stream"] is False
    assert captured["body"]["format"] == "json"
    assert captured["body"]["messages"] == messages


def test_ollama_provider_connection_and_timeout_errors() -> None:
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


def test_ollama_provider_http_error_handling() -> None:
    provider = OllamaProvider()
    messages = [{"role": "user", "content": "Test"}]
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
        b"\xff\xfe\xfd",
        b"not json",
        b'["array-not-object"]',
        b'{"error": "model crashed"}',
        b'{"done": true}',
        b'{"message": {"role": "assistant", "content": "   "}}',
    ],
)
def test_ollama_provider_malformed_response_handling(raw_body: bytes) -> None:
    provider = OllamaProvider()
    messages = [{"role": "user", "content": "Test"}]

    with patch(
        "urllib.request.urlopen",
        return_value=_FakeHTTPResponse(raw_body),
    ):
        with pytest.raises(ProviderResponseError):
            provider.generate(messages)
