"""Custom exceptions for the Python Test Case Generator."""

from __future__ import annotations


class TestGeneratorError(Exception):
    """Base exception for all test generator errors."""


class InvalidRequirementError(TestGeneratorError):
    """Raised when the input software requirement or user story is invalid."""


class ProviderError(TestGeneratorError):
    """Base exception for LLM provider failures."""


class ProviderConfigurationError(ProviderError):
    """Raised when provider configuration or environment settings are invalid."""


class ProviderConnectionError(ProviderError):
    """Raised when connecting to an LLM provider fails."""


class ProviderTimeoutError(ProviderError):
    """Raised when an LLM provider request times out."""


class ProviderHTTPError(ProviderError):
    """Raised when an LLM provider returns a non-success HTTP status code."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        response_body: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.response_body = response_body


class ProviderResponseError(ProviderError):
    """Raised when an LLM provider returns a malformed or unusable response envelope."""


class ResponseParseError(TestGeneratorError):
    """Raised when the LLM output text cannot be parsed as valid JSON."""


class ValidationError(TestGeneratorError):
    """Raised when parsed test generation data fails schema or domain validation."""
