"""LLM provider abstraction, offline Mock provider, and stdlib Ollama client."""

from __future__ import annotations

import json
import math
import socket
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from .config import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_TIMEOUT_SECONDS,
    SQLAssistantConfig,
)
from .exceptions import (
    ProviderConfigurationError,
    ProviderConnectionError,
    ProviderHTTPError,
    ProviderResponseError,
    ProviderTimeoutError,
)

MAX_PROVIDER_ENVELOPE_BYTES = 1_048_576  # 1 MiB ceiling on raw HTTP envelope

DEFAULT_MOCK_RESPONSE_PAYLOAD: dict[str, object] = {
    "summary": (
        "Advisory explanation based on the supplied SQLite EXPLAIN QUERY PLAN "
        "output and deterministic rules."
    ),
    "query_plan_explanation": (
        "SQLite compiled the read-only query into the reported EXPLAIN QUERY PLAN "
        "access steps without executing the query against table rows."
    ),
    "finding_explanations": [
        "Observed findings summarize planner access paths and temporary structures "
        "strictly from the supplied plan metadata."
    ],
    "optimizations": [
        {
            "title": "Evaluate predicate selectivity before adding indexes",
            "rationale": (
                "If a full scan or temporary sorting step operates on a large table "
                "with selective predicates, an aligned index may reduce scanned rows, "
                "depending on actual data distribution."
            ),
            "suggested_sql": None,
            "suggested_indexes": [],
            "expected_impact": "medium",
        }
    ],
    "caveats": [
        "EXPLAIN QUERY PLAN does not report row counts, table sizes, or runtime timings.",
        "Any suggested SQL or index statements are advisory only and have not been executed.",
    ],
}


def _normalize_messages(messages: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    """Validate and normalize chat messages into plain dictionaries."""
    if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence):
        raise ProviderConfigurationError(
            "messages must be a sequence of message mappings."
        )
    if len(messages) == 0:
        raise ProviderConfigurationError("messages must not be empty.")

    normalized: list[dict[str, str]] = []
    for index, msg in enumerate(messages):
        if not isinstance(msg, Mapping):
            raise ProviderConfigurationError(
                f"messages[{index}] must be a mapping, got {type(msg).__name__}."
            )
        role = msg.get("role")
        content = msg.get("content")
        if not isinstance(role, str) or not role.strip():
            raise ProviderConfigurationError(
                f"messages[{index}]['role'] must be a non-empty string."
            )
        if not isinstance(content, str) or not content.strip():
            raise ProviderConfigurationError(
                f"messages[{index}]['content'] must be a non-empty string."
            )
        normalized.append({"role": role, "content": content})
    return normalized


class LLMProvider(ABC):
    """Abstract interface for text-generating LLM providers."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the identifier of the active provider model."""

    @abstractmethod
    def generate(self, messages: Sequence[Mapping[str, str]]) -> str:
        """Generate a raw text response for the given chat messages."""


class MockLLMProvider(LLMProvider):
    """Offline deterministic mock provider for unit and integration tests."""

    def __init__(
        self,
        response: str | None = None,
        *,
        responses: Sequence[str] | None = None,
        response_fn: Callable[[list[dict[str, str]]], str] | None = None,
        error: Exception | None = None,
        model_name: str = "mock-llm",
    ) -> None:
        if response is not None and responses is not None:
            raise ProviderConfigurationError(
                "Specify either 'response' or 'responses', not both."
            )
        if not isinstance(model_name, str) or not model_name.strip():
            raise ProviderConfigurationError("Mock model_name must be a non-empty string.")
        self._model_name = model_name.strip()
        self._single_response = response
        self._responses = list(responses) if responses is not None else None
        self._response_fn = response_fn
        self._error = error
        self.calls: list[list[dict[str, str]]] = []

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate(self, messages: Sequence[Mapping[str, str]]) -> str:
        """Return a configured mock response without making network requests."""
        normalized = _normalize_messages(messages)
        self.calls.append(normalized)

        if self._error is not None:
            raise self._error
        if self._response_fn is not None:
            return self._response_fn(normalized)
        if self._responses is not None:
            if not self._responses:
                raise ProviderResponseError("MockLLMProvider has no remaining responses.")
            return self._responses.pop(0)
        if self._single_response is not None:
            return self._single_response
        return json.dumps(DEFAULT_MOCK_RESPONSE_PAYLOAD, indent=2)


class OllamaProvider(LLMProvider):
    """Stdlib HTTP client for Ollama's non-streaming /api/chat endpoint."""

    def __init__(
        self,
        model: str = DEFAULT_OLLAMA_MODEL,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        *,
        urlopen_fn: Callable[..., Any] | None = None,
        max_envelope_bytes: int = MAX_PROVIDER_ENVELOPE_BYTES,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ProviderConfigurationError("Ollama model name must be a non-empty string.")
        if not isinstance(base_url, str) or not base_url.strip():
            raise ProviderConfigurationError("Ollama base_url must be a non-empty string.")

        cleaned_url = base_url.strip().rstrip("/")
        if any(ch.isspace() for ch in cleaned_url):
            raise ProviderConfigurationError(
                f"Invalid Ollama base_url '{base_url}': URL must not contain whitespace."
            )
        parsed = urllib.parse.urlparse(cleaned_url)
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
            raise ProviderConfigurationError(
                f"Invalid Ollama base_url '{base_url}'. Expected http:// or https:// URL."
            )

        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ProviderConfigurationError(
                "timeout_seconds must be a finite number greater than 0."
            )

        if isinstance(max_envelope_bytes, bool) or not isinstance(max_envelope_bytes, int) or max_envelope_bytes <= 0:
            raise ProviderConfigurationError(
                "max_envelope_bytes must be a positive integer."
            )

        self._model = model.strip()
        self.base_url = cleaned_url
        self.timeout_seconds = float(timeout_seconds)
        self._urlopen = urlopen_fn
        self._max_envelope_bytes = max_envelope_bytes

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def chat_url(self) -> str:
        """Full URL for the Ollama chat endpoint."""
        return f"{self.base_url}/api/chat"

    def build_request_payload(
        self, messages: Sequence[Mapping[str, str]]
    ) -> dict[str, object]:
        """Construct the JSON payload for Ollama /api/chat."""
        normalized = _normalize_messages(messages)
        return {
            "model": self._model,
            "messages": normalized,
            "stream": False,
            "format": "json",
        }

    def generate(self, messages: Sequence[Mapping[str, str]]) -> str:
        """Send chat messages to Ollama /api/chat and return assistant content."""
        payload = self.build_request_payload(messages)
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url=self.chat_url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )

        raw_bytes = self._send_request(request)
        return self._extract_content(raw_bytes)

    def _send_request(self, request: urllib.request.Request) -> bytes:
        urlopen = self._urlopen if self._urlopen is not None else urllib.request.urlopen
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:
                status = getattr(response, "status", 200)
                if status < 200 or status >= 300:
                    raise ProviderHTTPError(
                        f"Ollama returned HTTP {status}.",
                        status_code=int(status),
                    )
                raw_bytes = response.read(self._max_envelope_bytes + 1)
        except (ProviderHTTPError, ProviderResponseError):
            raise
        except urllib.error.HTTPError as exc:
            error_body = ""
            try:
                error_body = exc.read(4096).decode("utf-8", errors="replace").strip()
            except Exception:
                error_body = ""
            detail = f" ({error_body})" if error_body else ""
            raise ProviderHTTPError(
                f"Ollama returned HTTP {exc.code}: {exc.reason}{detail}",
                status_code=exc.code,
                response_body=error_body or None,
            ) from exc
        except (TimeoutError, socket.timeout) as exc:
            raise ProviderTimeoutError(
                f"Ollama request timed out after {self.timeout_seconds}s."
            ) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise ProviderTimeoutError(
                    f"Ollama request timed out after {self.timeout_seconds}s."
                ) from exc
            raise ProviderConnectionError(
                f"Failed to connect to Ollama at '{self.chat_url}': {exc.reason}"
            ) from exc
        except OSError as exc:
            raise ProviderConnectionError(
                f"Network error communicating with Ollama at '{self.chat_url}': {exc}"
            ) from exc

        if not isinstance(raw_bytes, (bytes, bytearray)):
            raise ProviderResponseError(
                f"Ollama response body must be bytes, got {type(raw_bytes).__name__}."
            )
        if len(raw_bytes) > self._max_envelope_bytes:
            raise ProviderResponseError(
                f"Ollama response envelope exceeds maximum allowed size "
                f"({self._max_envelope_bytes} bytes)."
            )
        return bytes(raw_bytes)

    @staticmethod
    def _extract_content(raw_bytes: bytes) -> str:
        try:
            raw_text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ProviderResponseError(
                f"Ollama response could not be decoded as UTF-8: {exc}"
            ) from exc

        try:
            data = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise ProviderResponseError(
                f"Ollama returned invalid JSON: {exc.msg}"
            ) from exc

        if not isinstance(data, dict):
            raise ProviderResponseError(
                f"Ollama response must be a JSON object, got {type(data).__name__}."
            )

        if data.get("error"):
            raise ProviderResponseError(f"Ollama error: {data['error']}")

        message = data.get("message")
        if not isinstance(message, dict):
            raise ProviderResponseError(
                "Ollama response is missing a valid 'message' object."
            )

        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ProviderResponseError(
                "Ollama response 'message.content' must be a non-empty string."
            )
        return content


def create_provider(config: SQLAssistantConfig | None = None) -> LLMProvider:
    """Instantiate an LLMProvider from SQLAssistantConfig or environment variables."""
    resolved = config if config is not None else SQLAssistantConfig.from_env()
    if resolved.provider == "mock":
        return MockLLMProvider()
    if resolved.provider == "ollama":
        return OllamaProvider(
            model=resolved.model,
            base_url=resolved.ollama_base_url,
            timeout_seconds=resolved.timeout_seconds,
        )
    raise ProviderConfigurationError(
        f"Unsupported LLM provider '{resolved.provider}'."
    )
