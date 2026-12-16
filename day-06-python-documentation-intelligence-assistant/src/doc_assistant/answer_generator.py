"""Answer generator abstraction, offline mock generator, and Ollama chat client."""

from __future__ import annotations

import json
import math
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Any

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


class AnswerGenerator(ABC):
    """Abstract interface for generating grounded answers from retrieved chunks."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the identifier of the generation model."""

    @abstractmethod
    def generate(
        self,
        question: str,
        retrieved_chunks: Sequence[RetrievedChunk],
    ) -> str:
        """Produce a grounded answer string for ``question`` using ``retrieved_chunks``."""


class MockAnswerGenerator(AnswerGenerator):
    """Deterministic offline answer generator for unit and integration tests."""

    def __init__(
        self,
        model_name: str = "mock-llm",
        canned_response: str | None = None,
    ) -> None:
        if not model_name.strip():
            raise AnswerGenerationError("Mock model_name must not be empty.")
        self._model_name = model_name.strip()
        self._canned_response = canned_response

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate(
        self,
        question: str,
        retrieved_chunks: Sequence[RetrievedChunk],
    ) -> str:
        if not question.strip():
            raise AnswerGenerationError("Question must not be empty.")
        if self._canned_response is not None:
            return self._canned_response
        if not retrieved_chunks:
            return INSUFFICIENT_EVIDENCE_MESSAGE

        top = retrieved_chunks[0]
        citations = ", ".join(f"[{chunk.chunk_id}]" for chunk in retrieved_chunks)
        excerpt = " ".join(top.content.split())
        if len(excerpt) > 280:
            excerpt = excerpt[:277].rstrip() + "..."
        return (
            f"Based on the indexed documentation {citations}, {excerpt}"
        )


class OllamaAnswerGenerator(AnswerGenerator):
    """Answer generator backed by a local Ollama server (`POST /api/chat`)."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model_name: str = "qwen2.5-coder:7b",
        timeout_seconds: float = 180.0,
        urlopen_fn: Callable[..., Any] | None = None,
    ) -> None:
        cleaned_url = base_url.strip().rstrip("/")
        if not cleaned_url:
            raise AnswerGenerationError("Ollama base_url must not be empty.")
        if not model_name.strip():
            raise AnswerGenerationError("Ollama LLM model_name must not be empty.")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise AnswerGenerationError("timeout_seconds must be positive.")

        self._base_url = cleaned_url
        self._model_name = model_name.strip()
        self._timeout_seconds = float(timeout_seconds)
        self._urlopen = urlopen_fn or urllib.request.urlopen

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate(
        self,
        question: str,
        retrieved_chunks: Sequence[RetrievedChunk],
    ) -> str:
        if not isinstance(question, str) or not question.strip():
            raise AnswerGenerationError("Question must be a non-empty string.")

        user_prompt = build_user_prompt(question, retrieved_chunks)
        endpoint = f"{self._base_url}/api/chat"
        payload = json.dumps(
            {
                "model": self._model_name,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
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
        return self._extract_assistant_content(data)

    def _send_request(self, request: urllib.request.Request, endpoint: str) -> bytes:
        try:
            with self._urlopen(request, timeout=self._timeout_seconds) as response:
                status = getattr(response, "status", 200)
                if status < 200 or status >= 300:
                    raise OllamaResponseError(
                        f"Ollama chat request failed with HTTP status {status}."
                    )
                return response.read()
        except OllamaResponseError:
            raise
        except urllib.error.HTTPError as exc:
            detail = _read_http_error_detail(exc)
            raise OllamaResponseError(
                f"Ollama chat endpoint returned HTTP {exc.code}: {detail}"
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
                "Ollama chat endpoint returned invalid JSON."
            ) from exc

        if not isinstance(parsed, dict):
            raise OllamaResponseError("Ollama chat response JSON must be an object.")
        return parsed

    @staticmethod
    def _extract_assistant_content(data: dict[str, Any]) -> str:
        message = data.get("message")
        if not isinstance(message, dict):
            raise OllamaResponseError(
                "Ollama chat response is missing a valid 'message' object."
            )

        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise AnswerGenerationError(
                "Ollama chat response returned empty assistant message content."
            )
        return content.strip()


def _read_http_error_detail(exc: urllib.error.HTTPError) -> str:
    try:
        body = exc.read().decode("utf-8", errors="replace").strip()
        return body[:300] if body else exc.reason or "Unknown HTTP error"
    except OSError:
        return str(exc.reason or "Unknown HTTP error")
