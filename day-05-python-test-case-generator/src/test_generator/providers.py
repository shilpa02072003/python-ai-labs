"""Provider abstraction, configuration, and Mock/Ollama implementations."""

from __future__ import annotations

import json
import math
import os
import socket
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from .exceptions import (
    ProviderConfigurationError,
    ProviderConnectionError,
    ProviderHTTPError,
    ProviderResponseError,
    ProviderTimeoutError,
)

DEFAULT_PROVIDER = "mock"
DEFAULT_OLLAMA_MODEL = "qwen2.5-coder:7b"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_TIMEOUT_SECONDS = 60.0

ENV_PROVIDER = "TEST_GENERATOR_LLM_PROVIDER"
ENV_MODEL = "TEST_GENERATOR_LLM_MODEL"
ENV_OLLAMA_BASE_URL = "TEST_GENERATOR_OLLAMA_BASE_URL"
ENV_TIMEOUT_SECONDS = "TEST_GENERATOR_LLM_TIMEOUT_SECONDS"

DEFAULT_MOCK_RESPONSE_PAYLOAD: dict[str, object] = {
    "requirement_summary": (
        "Users must be able to log in using an email address and password "
        "to access their account."
    ),
    "test_scenarios": [
        "Positive (explicit): Authenticate with <registered_email> and <valid_password>.",
        "Negative (assumption): Reject login with <registered_email> and <incorrect_password>.",
        "Negative (assumption): Reject login with <unregistered_email>.",
        "Negative (assumption): Reject login when email and password inputs are empty.",
        "Negative (assumption): Reject login when email input does not follow basic email syntax.",
        "Boundary (assumption): Submit minimal non-empty placeholder inputs when length rules are unspecified.",
        "Edge (assumption): Submit <registered_email_with_whitespace_and_mixed_case> to check normalization behavior.",
    ],
    "test_cases": [
        {
            "test_case_id": "TC001",
            "title": "Successful login with valid registered email and matching password",
            "test_type": "positive",
            "requirement_support": "explicit",
            "preconditions": [
                "An account exists for <registered_email> with <valid_password>.",
            ],
            "steps": [
                "Provide <registered_email> as the email input.",
                "Provide <valid_password> as the password input.",
                "Submit the login credentials.",
            ],
            "test_data": {
                "email": "<registered_email>",
                "password": "<valid_password>",
            },
            "expected_result": (
                "The user is authenticated and granted access to their account "
                "(post-login destination is unspecified)."
            ),
        },
        {
            "test_case_id": "TC002",
            "title": "Login rejected when password does not match registered email (assumption-dependent)",
            "test_type": "negative",
            "requirement_support": "assumption",
            "preconditions": [
                "An account exists for <registered_email>.",
                "Assumption: Invalid-credential handling rejects mismatched passwords and withholds account access.",
            ],
            "steps": [
                "Provide <registered_email> as the email input.",
                "Provide <incorrect_password> as the password input.",
                "Submit the login credentials.",
            ],
            "test_data": {
                "email": "<registered_email>",
                "password": "<incorrect_password>",
            },
            "expected_result": (
                "Under the assumption that mismatched passwords are rejected, authentication fails "
                "and account access is not granted; exact failure behavior and error handling require confirmation."
            ),
        },
        {
            "test_case_id": "TC003",
            "title": "Login rejected for unregistered email (assumption-dependent)",
            "test_type": "negative",
            "requirement_support": "assumption",
            "preconditions": [
                "No account is registered for <unregistered_email>.",
                "Assumption: Invalid-credential handling rejects unregistered emails without granting account access.",
            ],
            "steps": [
                "Provide <unregistered_email> as the email input.",
                "Provide <any_non_empty_password> as the password input.",
                "Submit the login credentials.",
            ],
            "test_data": {
                "email": "<unregistered_email>",
                "password": "<any_non_empty_password>",
            },
            "expected_result": (
                "Under the assumption that unregistered emails are rejected, authentication fails "
                "and no account access is granted; exact failure behavior and error handling require confirmation."
            ),
        },
        {
            "test_case_id": "TC004",
            "title": "Login rejected when email and password are empty (assumption-dependent)",
            "test_type": "negative",
            "requirement_support": "assumption",
            "preconditions": [
                "Assumption: Empty email and password inputs are disallowed.",
            ],
            "steps": [
                "Leave the email input empty.",
                "Leave the password input empty.",
                "Submit the login credentials.",
            ],
            "test_data": {
                "email": "",
                "password": "",
            },
            "expected_result": (
                "Under the assumption that empty credentials are rejected, login does not succeed "
                "and account access is not granted; exact validation and error behavior require confirmation."
            ),
        },
        {
            "test_case_id": "TC005",
            "title": "Login rejected for malformed email format (assumption-dependent)",
            "test_type": "negative",
            "requirement_support": "assumption",
            "preconditions": [
                "Assumption: Basic email syntax validation is enforced even though exact format rules are unspecified.",
            ],
            "steps": [
                "Provide <malformed_email_placeholder> as the email input.",
                "Provide <any_non_empty_password> as the password input.",
                "Submit the login credentials.",
            ],
            "test_data": {
                "email": "<malformed_email_placeholder>",
                "password": "<any_non_empty_password>",
            },
            "expected_result": (
                "Under the assumption that malformed email syntax is rejected, login does not succeed; "
                "exact format rules and error behavior require confirmation."
            ),
        },
        {
            "test_case_id": "TC006",
            "title": "Minimal non-empty input handling without assumed length rules (assumption-dependent)",
            "test_type": "boundary",
            "requirement_support": "assumption",
            "preconditions": [
                "Assumption: No minimum or maximum field length constraints are confirmed by the requirement.",
            ],
            "steps": [
                "Provide <minimal_email_placeholder> as the email input.",
                "Provide <minimal_password_placeholder> as the password input.",
                "Submit the login credentials.",
            ],
            "test_data": {
                "email": "<minimal_email_placeholder>",
                "password": "<minimal_password_placeholder>",
            },
            "expected_result": (
                "Under the assumption that length policies are not yet confirmed, the system handles "
                "minimal non-empty inputs cleanly without crashing; acceptance or rejection requires confirmation."
            ),
        },
        {
            "test_case_id": "TC007",
            "title": "Email with leading/trailing whitespace and mixed casing (assumption-dependent)",
            "test_type": "edge",
            "requirement_support": "assumption",
            "preconditions": [
                "An account exists for <registered_email>.",
                "Assumption: Email whitespace trimming and case sensitivity are not specified in the requirement.",
            ],
            "steps": [
                "Provide <registered_email_with_whitespace_and_mixed_case> as the email input.",
                "Provide <valid_password> as the password input.",
                "Submit the login credentials.",
            ],
            "test_data": {
                "email": "<registered_email_with_whitespace_and_mixed_case>",
                "password": "<valid_password>",
            },
            "expected_result": (
                "Depending on unconfirmed normalization rules, the system either trims/normalizes case "
                "to authenticate or consistently rejects the input without crashing; exact rule requires confirmation."
            ),
        },
    ],
    "assumptions": [
        "Invalid credentials (incorrect passwords and unregistered emails) are assumed to be rejected without granting account access, though exact failure handling is unspecified.",
        "Both email and password are required inputs and empty submissions are disallowed.",
        "Basic email syntax validation is assumed unless explicitly omitted by the product.",
        "No password length or complexity policy, error message wording, post-login destination, or account state rules are confirmed by the requirement.",
    ],
    "clarification_questions": [
        "How should the system behave when an incorrect password or unregistered email is submitted, and what error handling applies?",
        "What exact email format rules (if any) and minimum/maximum field lengths apply to email and password?",
        "What exact error behavior or messaging should occur for empty fields or malformed email (generic vs. specific)?",
        "Where should the user land or be directed after successful authentication?",
        "Should email comparison be case-insensitive and should leading/trailing whitespace be trimmed?",
        "Are any account state rules (such as locked, disabled, unverified) or rate-limiting policies applicable during login?",
    ],
    "coverage_notes": [
        "Only the positive login flow (TC001) is directly supported as 'explicit'; negative, boundary, and edge scenarios are marked 'assumption' because failure and validation rules are unspecified.",
        "Covers positive, negative, boundary, and edge categories without inventing password policies, error text, destinations, account states, or credentials.",
        "Generated items are test specifications only and have not been executed.",
    ],
}


def _normalize_messages(messages: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    """Validate and normalize chat messages into plain dictionaries."""
    if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence):
        raise ProviderConfigurationError("messages must be a sequence of message mappings.")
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

    @abstractmethod
    def generate(self, messages: Sequence[Mapping[str, str]]) -> str:
        """Generate a raw text response for the given chat messages."""


class MockLLMProvider(LLMProvider):
    """Offline mock LLM provider returning configurable responses without network calls."""

    def __init__(
        self,
        response: str | None = None,
        *,
        responses: Sequence[str] | None = None,
        response_fn: Callable[[list[dict[str, str]]], str] | None = None,
        error: Exception | None = None,
    ) -> None:
        if response is not None and responses is not None:
            raise ProviderConfigurationError(
                "Specify either 'response' or 'responses', not both."
            )
        self._single_response = response
        self._responses = list(responses) if responses is not None else None
        self._response_fn = response_fn
        self._error = error
        self.calls: list[list[dict[str, str]]] = []

    def generate(self, messages: Sequence[Mapping[str, str]]) -> str:
        """Return a configured mock response and record the incoming messages."""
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
    """HTTP client for Ollama's non-streaming /api/chat endpoint using stdlib only."""

    def __init__(
        self,
        model: str = DEFAULT_OLLAMA_MODEL,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ProviderConfigurationError("Ollama model name must be a non-empty string.")
        if not isinstance(base_url, str) or not base_url.strip():
            raise ProviderConfigurationError("Ollama base_url must be a non-empty string.")

        parsed = urllib.parse.urlparse(base_url.strip())
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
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

        self.model = model.strip()
        self.base_url = base_url.strip().rstrip("/")
        self.timeout_seconds = float(timeout_seconds)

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
            "model": self.model,
            "messages": normalized,
            "stream": False,
            "format": "json",
        }

    def generate(self, messages: Sequence[Mapping[str, str]]) -> str:
        """Send chat messages to Ollama /api/chat and return message content."""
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

        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                raw_bytes = response.read()
        except urllib.error.HTTPError as exc:
            error_body = ""
            try:
                error_body = exc.read().decode("utf-8", errors="replace").strip()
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

        if "error" in data and data["error"]:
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


@dataclass(frozen=True)
class ProviderConfig:
    """Resolved LLM provider configuration."""

    provider: str = DEFAULT_PROVIDER
    model: str = DEFAULT_OLLAMA_MODEL
    ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS

    @classmethod
    def from_env(
        cls,
        *,
        provider: str | None = None,
        model: str | None = None,
        ollama_base_url: str | None = None,
        timeout_seconds: float | None = None,
    ) -> ProviderConfig:
        """Load configuration from environment variables with optional overrides."""
        resolved_provider = (
            provider
            if provider is not None
            else os.environ.get(ENV_PROVIDER, DEFAULT_PROVIDER)
        )
        if not isinstance(resolved_provider, str) or not resolved_provider.strip():
            raise ProviderConfigurationError(
                f"{ENV_PROVIDER} must be a non-empty string."
            )
        normalized_provider = resolved_provider.strip().lower()
        if normalized_provider not in {"mock", "ollama"}:
            raise ProviderConfigurationError(
                f"Unsupported LLM provider '{resolved_provider}'. "
                "Supported providers: mock, ollama."
            )

        resolved_model = (
            model
            if model is not None
            else os.environ.get(ENV_MODEL, DEFAULT_OLLAMA_MODEL)
        )
        if not isinstance(resolved_model, str) or not resolved_model.strip():
            raise ProviderConfigurationError(f"{ENV_MODEL} must be a non-empty string.")

        resolved_base_url = (
            ollama_base_url
            if ollama_base_url is not None
            else os.environ.get(ENV_OLLAMA_BASE_URL, DEFAULT_OLLAMA_BASE_URL)
        )
        if not isinstance(resolved_base_url, str) or not resolved_base_url.strip():
            raise ProviderConfigurationError(
                f"{ENV_OLLAMA_BASE_URL} must be a non-empty string."
            )

        if timeout_seconds is not None:
            resolved_timeout = timeout_seconds
        else:
            raw_timeout = os.environ.get(
                ENV_TIMEOUT_SECONDS, str(DEFAULT_TIMEOUT_SECONDS)
            )
            try:
                resolved_timeout = float(raw_timeout)
            except ValueError as exc:
                raise ProviderConfigurationError(
                    f"{ENV_TIMEOUT_SECONDS} must be a positive number, got '{raw_timeout}'."
                ) from exc

        if (
            isinstance(resolved_timeout, bool)
            or not math.isfinite(resolved_timeout)
            or resolved_timeout <= 0
        ):
            raise ProviderConfigurationError(
                f"{ENV_TIMEOUT_SECONDS} must be a finite number greater than 0."
            )

        return cls(
            provider=normalized_provider,
            model=resolved_model.strip(),
            ollama_base_url=resolved_base_url.strip(),
            timeout_seconds=float(resolved_timeout),
        )


def create_provider(config: ProviderConfig | None = None) -> LLMProvider:
    """Instantiate an LLMProvider from a ProviderConfig or environment variables."""
    resolved = config if config is not None else ProviderConfig.from_env()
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
