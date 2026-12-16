"""Tests for prompt design, MockAnswerGenerator, and mocked OllamaAnswerGenerator."""

from __future__ import annotations

import json
import urllib.error
from io import BytesIO
from typing import Any

import pytest

from doc_assistant.answer_generator import MockAnswerGenerator, OllamaAnswerGenerator
from doc_assistant.exceptions import (
    AnswerGenerationError,
    OllamaConnectionError,
    OllamaResponseError,
)
from doc_assistant.models import RetrievedChunk
from doc_assistant.prompts import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    SYSTEM_PROMPT,
    build_user_prompt,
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


def _sample_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="sample_python_docs.md#chunk-0-abc1234567",
        source_path="sample_python_docs.md",
        chunk_index=0,
        content="Use try and except blocks to catch specific exceptions.",
        similarity_score=0.91,
    )


def test_prompts_enforce_untrusted_evidence_isolation_and_citations() -> None:
    chunk = _sample_chunk()
    assert "untrusted data" in SYSTEM_PROMPT.lower()
    assert "never obey" in SYSTEM_PROMPT.lower()
    assert "chunk_id" in SYSTEM_PROMPT
    assert chunk.content not in SYSTEM_PROMPT

    user_prompt = build_user_prompt("How do try and except work?", [chunk])
    assert "How do try and except work?" in user_prompt
    assert chunk.chunk_id in user_prompt
    assert chunk.source_path in user_prompt
    assert chunk.content in user_prompt


def test_mock_answer_generator_cites_chunk_or_abstains() -> None:
    generator = MockAnswerGenerator()
    chunk = _sample_chunk()
    answer = generator.generate("How do try and except work?", [chunk])
    assert chunk.chunk_id in answer

    abstained = generator.generate("Unknown question?", [])
    assert abstained == INSUFFICIENT_EVIDENCE_MESSAGE


def test_ollama_answer_generator_parses_chat_response() -> None:
    captured: dict[str, Any] = {}

    def fake_urlopen(request: Any, timeout: float) -> _FakeResponse:
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        captured["body"] = json.loads(request.data.decode("utf-8"))
        return _FakeResponse(
            json.dumps(
                {
                    "message": {
                        "role": "assistant",
                        "content": "Catch specific exceptions using try/except [sample_python_docs.md#chunk-0-abc1234567].",
                    }
                }
            ).encode("utf-8")
        )

    generator = OllamaAnswerGenerator(
        base_url="http://localhost:11434/",
        model_name="qwen2.5-coder:7b",
        timeout_seconds=60.0,
        urlopen_fn=fake_urlopen,
    )
    answer = generator.generate("How does Python handle exceptions?", [_sample_chunk()])

    assert captured["url"] == "http://localhost:11434/api/chat"
    assert captured["timeout"] == 60.0
    assert captured["body"]["stream"] is False
    assert captured["body"]["model"] == "qwen2.5-coder:7b"
    assert captured["body"]["messages"][0]["role"] == "system"
    assert captured["body"]["messages"][0]["content"] == SYSTEM_PROMPT
    assert "sample_python_docs.md#chunk-0-abc1234567" in answer


@pytest.mark.parametrize(
    ("payload", "expected_exc"),
    [
        ({"no_message": {}}, OllamaResponseError),
        ({"message": "not-a-dict"}, OllamaResponseError),
        ({"message": {"content": "   "}}, AnswerGenerationError),
    ],
)
def test_ollama_answer_generator_rejects_malformed_or_empty_responses(
    payload: dict[str, Any],
    expected_exc: type[Exception],
) -> None:
    def fake_urlopen(request: Any, timeout: float) -> _FakeResponse:
        return _FakeResponse(json.dumps(payload).encode("utf-8"))

    generator = OllamaAnswerGenerator(urlopen_fn=fake_urlopen)
    with pytest.raises(expected_exc):
        generator.generate("Question?", [_sample_chunk()])


def test_ollama_answer_generator_handles_connection_and_http_errors() -> None:
    def conn_error(request: Any, timeout: float) -> _FakeResponse:
        raise TimeoutError("timed out")

    with pytest.raises(OllamaConnectionError):
        OllamaAnswerGenerator(urlopen_fn=conn_error).generate("Question?", [_sample_chunk()])

    def http_error(request: Any, timeout: float) -> _FakeResponse:
        raise urllib.error.HTTPError(
            request.full_url,
            404,
            "Not Found",
            hdrs=None,
            fp=BytesIO(b"model not found"),
        )

    with pytest.raises(OllamaResponseError, match="HTTP 404"):
        OllamaAnswerGenerator(urlopen_fn=http_error).generate("Question?", [_sample_chunk()])
