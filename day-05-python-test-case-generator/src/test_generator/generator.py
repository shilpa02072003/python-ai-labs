"""Orchestrator for converting natural-language requirements into test cases."""

from __future__ import annotations

from .exceptions import InvalidRequirementError, ProviderResponseError
from .models import TestGenerationResult
from .parser import parse_test_generation_response
from .prompts import build_messages
from .providers import LLMProvider


class TestCaseGenerator:
    """Coordinates requirement validation, prompt creation, LLM invocation, and parsing."""

    def __init__(self, provider: LLMProvider) -> None:
        if provider is None or not hasattr(provider, "generate"):
            raise TypeError("provider must implement a generate(messages) method.")
        self.provider = provider

    def generate(self, requirement: str) -> TestGenerationResult:
        """Generate and validate structured test cases for a requirement."""
        if not isinstance(requirement, str) or not requirement.strip():
            raise InvalidRequirementError(
                "Requirement must be a non-empty natural-language string."
            )

        messages = build_messages(requirement)
        raw_response = self.provider.generate(messages)
        if not isinstance(raw_response, str):
            raise ProviderResponseError(
                f"Provider returned {type(raw_response).__name__} instead of str."
            )

        return parse_test_generation_response(raw_response)
