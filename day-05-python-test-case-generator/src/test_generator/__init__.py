"""Python Test Case Generator package."""

from __future__ import annotations

from .exceptions import (
    InvalidRequirementError,
    ProviderConfigurationError,
    ProviderConnectionError,
    ProviderError,
    ProviderHTTPError,
    ProviderResponseError,
    ProviderTimeoutError,
    ResponseParseError,
    TestGeneratorError,
    ValidationError,
)
from .generator import TestCaseGenerator
from .models import (
    ALLOWED_REQUIREMENT_SUPPORT,
    ALLOWED_TEST_TYPES,
    TestCase,
    TestGenerationResult,
)
from .parser import parse_test_generation_response
from .prompts import SYSTEM_PROMPT, build_messages, build_user_prompt
from .providers import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_PROVIDER,
    DEFAULT_TIMEOUT_SECONDS,
    LLMProvider,
    MockLLMProvider,
    OllamaProvider,
    ProviderConfig,
    create_provider,
)

__all__ = [
    "ALLOWED_REQUIREMENT_SUPPORT",
    "ALLOWED_TEST_TYPES",
    "DEFAULT_OLLAMA_BASE_URL",
    "DEFAULT_OLLAMA_MODEL",
    "DEFAULT_PROVIDER",
    "DEFAULT_TIMEOUT_SECONDS",
    "InvalidRequirementError",
    "LLMProvider",
    "MockLLMProvider",
    "OllamaProvider",
    "ProviderConfig",
    "ProviderConfigurationError",
    "ProviderConnectionError",
    "ProviderError",
    "ProviderHTTPError",
    "ProviderResponseError",
    "ProviderTimeoutError",
    "ResponseParseError",
    "SYSTEM_PROMPT",
    "TestCase",
    "TestCaseGenerator",
    "TestGenerationResult",
    "TestGeneratorError",
    "ValidationError",
    "build_messages",
    "build_user_prompt",
    "create_provider",
    "parse_test_generation_response",
]
