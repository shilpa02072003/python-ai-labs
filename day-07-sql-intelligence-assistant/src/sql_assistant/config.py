"""Environment-based runtime configuration for the SQL Intelligence Assistant."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlparse

from .exceptions import ConfigurationError

DEFAULT_PROVIDER = "mock"
DEFAULT_OLLAMA_MODEL = "qwen2.5-coder:7b"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_TIMEOUT_SECONDS = 60.0

ALLOWED_PROVIDERS: tuple[str, ...] = ("mock", "ollama")
_ALLOWED_PROVIDER_SET: frozenset[str] = frozenset(ALLOWED_PROVIDERS)

ENV_PROVIDER = "SQL_ASSISTANT_LLM_PROVIDER"
ENV_MODEL = "SQL_ASSISTANT_LLM_MODEL"
ENV_OLLAMA_BASE_URL = "SQL_ASSISTANT_OLLAMA_BASE_URL"
ENV_TIMEOUT_SECONDS = "SQL_ASSISTANT_TIMEOUT_SECONDS"


def _validate_non_empty_str(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"{field_name} must be a non-empty string.")
    return value.strip()


def _validate_positive_finite_timeout(value: object, field_name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ConfigurationError(
            f"{field_name} must be a finite number greater than 0."
        )
    return float(value)


def _parse_timeout(raw: object, field_name: str) -> float:
    if not isinstance(raw, str):
        raise ConfigurationError(
            f"{field_name} must be a string, got {type(raw).__name__}."
        )
    stripped = raw.strip()
    if not stripped:
        raise ConfigurationError(f"{field_name} must not be empty or whitespace.")
    try:
        parsed = float(stripped)
    except ValueError as exc:
        raise ConfigurationError(
            f"{field_name} must be a positive number, got {raw!r}."
        ) from exc
    return _validate_positive_finite_timeout(parsed, field_name)


@dataclass(frozen=True, slots=True)
class SQLAssistantConfig:
    """Validated runtime configuration for the SQL Intelligence Assistant."""

    provider: str = DEFAULT_PROVIDER
    model: str = DEFAULT_OLLAMA_MODEL
    ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        normalized_provider = _validate_non_empty_str(self.provider, ENV_PROVIDER).lower()
        if normalized_provider not in _ALLOWED_PROVIDER_SET:
            allowed = ", ".join(ALLOWED_PROVIDERS)
            raise ConfigurationError(
                f"Unsupported LLM provider '{self.provider}'. "
                f"Supported providers: {allowed}."
            )
        object.__setattr__(self, "provider", normalized_provider)

        cleaned_model = _validate_non_empty_str(self.model, ENV_MODEL)
        object.__setattr__(self, "model", cleaned_model)

        cleaned_url = _validate_non_empty_str(
            self.ollama_base_url, ENV_OLLAMA_BASE_URL
        ).rstrip("/")
        if any(ch.isspace() for ch in cleaned_url):
            raise ConfigurationError(
                f"Invalid {ENV_OLLAMA_BASE_URL} '{self.ollama_base_url}': "
                "URL must not contain whitespace."
            )
        parsed_url = urlparse(cleaned_url)
        if parsed_url.scheme.lower() not in {"http", "https"} or not parsed_url.netloc:
            raise ConfigurationError(
                f"Invalid {ENV_OLLAMA_BASE_URL} '{self.ollama_base_url}'. "
                "Expected an http:// or https:// URL."
            )
        object.__setattr__(self, "ollama_base_url", cleaned_url)

        validated_timeout = _validate_positive_finite_timeout(
            self.timeout_seconds, ENV_TIMEOUT_SECONDS
        )
        object.__setattr__(self, "timeout_seconds", validated_timeout)

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        provider: str | None = None,
        model: str | None = None,
        ollama_base_url: str | None = None,
        timeout_seconds: float | None = None,
    ) -> SQLAssistantConfig:
        """Build and validate configuration from environment variables and optional overrides."""
        source = os.environ if env is None else env

        resolved_provider = (
            provider
            if provider is not None
            else source.get(ENV_PROVIDER, DEFAULT_PROVIDER)
        )
        resolved_model = (
            model
            if model is not None
            else source.get(ENV_MODEL, DEFAULT_OLLAMA_MODEL)
        )
        resolved_base_url = (
            ollama_base_url
            if ollama_base_url is not None
            else source.get(ENV_OLLAMA_BASE_URL, DEFAULT_OLLAMA_BASE_URL)
        )
        if timeout_seconds is not None:
            resolved_timeout = timeout_seconds
        elif ENV_TIMEOUT_SECONDS not in source:
            resolved_timeout = DEFAULT_TIMEOUT_SECONDS
        else:
            resolved_timeout = _parse_timeout(
                source[ENV_TIMEOUT_SECONDS],
                ENV_TIMEOUT_SECONDS,
            )

        return cls(
            provider=resolved_provider,
            model=resolved_model,
            ollama_base_url=resolved_base_url,
            timeout_seconds=resolved_timeout,
        )
