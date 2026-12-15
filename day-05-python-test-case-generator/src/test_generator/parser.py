"""JSON parser and schema validator for LLM test generation responses."""

from __future__ import annotations

import json
from typing import Any

from .exceptions import ResponseParseError, ValidationError
from .models import TestCase, TestGenerationResult

_REQUIRED_RESULT_FIELDS: tuple[str, ...] = (
    "requirement_summary",
    "test_scenarios",
    "test_cases",
    "assumptions",
    "clarification_questions",
    "coverage_notes",
)

_REQUIRED_TEST_CASE_FIELDS: tuple[str, ...] = (
    "test_case_id",
    "title",
    "test_type",
    "requirement_support",
    "preconditions",
    "steps",
    "test_data",
    "expected_result",
)


def _reject_non_standard_json_constant(constant: str) -> Any:
    """Reject non-standard JSON constants such as NaN and Infinity."""
    raise ResponseParseError(f"Invalid JSON constant '{constant}' in LLM response.")


def _require_keys(
    mapping: dict[str, Any],
    required_keys: tuple[str, ...],
    context: str,
) -> None:
    """Ensure all required keys are present in a JSON object."""
    missing = [key for key in required_keys if key not in mapping]
    if missing:
        missing_str = ", ".join(missing)
        raise ValidationError(f"Missing required field(s) in {context}: {missing_str}.")


def _parse_test_case(raw_case: Any, index: int) -> TestCase:
    """Validate and convert a raw JSON dictionary into a TestCase dataclass."""
    context = f"test_cases[{index}]"
    if not isinstance(raw_case, dict):
        raise ValidationError(
            f"Entry '{context}' must be a JSON object, got {type(raw_case).__name__}."
        )
    _require_keys(raw_case, _REQUIRED_TEST_CASE_FIELDS, context)

    try:
        return TestCase(
            test_case_id=raw_case["test_case_id"],
            title=raw_case["title"],
            test_type=raw_case["test_type"],
            requirement_support=raw_case["requirement_support"],
            preconditions=raw_case["preconditions"],
            steps=raw_case["steps"],
            test_data=raw_case["test_data"],
            expected_result=raw_case["expected_result"],
        )
    except ValidationError as exc:
        raise ValidationError(f"Invalid {context}: {exc}") from exc


def parse_test_generation_response(raw_response: str) -> TestGenerationResult:
    """Parse and strictly validate raw LLM JSON output into TestGenerationResult."""
    if not isinstance(raw_response, str):
        raise ResponseParseError(
            f"LLM response must be a string, got {type(raw_response).__name__}."
        )
    if not raw_response.strip():
        raise ResponseParseError("LLM response is empty.")

    try:
        decoded = json.loads(
            raw_response,
            parse_constant=_reject_non_standard_json_constant,
        )
    except ResponseParseError:
        raise
    except json.JSONDecodeError as exc:
        raise ResponseParseError(
            f"Malformed JSON in LLM response (line {exc.lineno}, column {exc.colno}): "
            f"{exc.msg}"
        ) from exc

    if not isinstance(decoded, dict):
        raise ValidationError(
            f"Top-level JSON response must be an object, got {type(decoded).__name__}."
        )

    _require_keys(decoded, _REQUIRED_RESULT_FIELDS, "top-level response")

    raw_cases = decoded["test_cases"]
    if not isinstance(raw_cases, list):
        raise ValidationError(
            f"Field 'test_cases' must be a list, got {type(raw_cases).__name__}."
        )
    if len(raw_cases) == 0:
        raise ValidationError("Field 'test_cases' must contain at least one test case.")

    parsed_cases = [
        _parse_test_case(raw_case, index) for index, raw_case in enumerate(raw_cases)
    ]

    return TestGenerationResult(
        requirement_summary=decoded["requirement_summary"],
        test_scenarios=decoded["test_scenarios"],
        test_cases=parsed_cases,
        assumptions=decoded["assumptions"],
        clarification_questions=decoded["clarification_questions"],
        coverage_notes=decoded["coverage_notes"],
    )
