"""Custom exceptions for the AI-Powered SQL Intelligence Assistant."""

from __future__ import annotations


class SQLAssistantError(Exception):
    """Base exception for all SQL Intelligence Assistant errors."""


class ConfigurationError(SQLAssistantError):
    """Raised when runtime or environment configuration values are invalid."""


class InvalidSQLError(SQLAssistantError):
    """Raised when input SQL is empty, syntactically invalid, or references unknown objects."""


class UnsafeSQLError(SQLAssistantError):
    """Raised when SQL violates read-only or schema initialization safety rules."""


class SQLiteInspectionError(SQLAssistantError):
    """Raised when opening a SQLite database or inspecting EXPLAIN QUERY PLAN fails."""


class ProviderError(SQLAssistantError):
    """Base exception for LLM provider failures."""


class ProviderConfigurationError(ProviderError):
    """Raised when provider-specific configuration is invalid."""


class ProviderConnectionError(ProviderError):
    """Raised when connecting to the local LLM provider fails."""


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


class ResponseParseError(SQLAssistantError):
    """Raised when raw LLM output text cannot be parsed as valid JSON."""


class ValidationError(SQLAssistantError):
    """Raised when deterministic or AI-derived data fails model or safety validation."""
