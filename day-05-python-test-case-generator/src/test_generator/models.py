"""Typed dataclasses with validation for structured test case generation."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from .exceptions import ValidationError

ALLOWED_TEST_TYPES: tuple[str, ...] = ("positive", "negative", "boundary", "edge")
_ALLOWED_TEST_TYPE_SET: frozenset[str] = frozenset(ALLOWED_TEST_TYPES)

ALLOWED_REQUIREMENT_SUPPORT: tuple[str, ...] = ("explicit", "assumption")
_ALLOWED_REQUIREMENT_SUPPORT_SET: frozenset[str] = frozenset(
    ALLOWED_REQUIREMENT_SUPPORT
)


def _require_non_empty_str(value: Any, field_name: str) -> str:
    """Validate that a value is a non-empty, non-whitespace string."""
    if not isinstance(value, str):
        raise ValidationError(
            f"Field '{field_name}' must be a string, got {type(value).__name__}."
        )
    if not value.strip():
        raise ValidationError(f"Field '{field_name}' must not be empty or whitespace.")
    return value


def _require_str_list(
    value: Any,
    field_name: str,
    *,
    allow_empty: bool = True,
) -> list[str]:
    """Validate that a value is a list of non-empty strings."""
    if not isinstance(value, list):
        raise ValidationError(
            f"Field '{field_name}' must be a list of strings, got {type(value).__name__}."
        )
    if not allow_empty and len(value) == 0:
        raise ValidationError(f"Field '{field_name}' must not be empty.")
    for index, item in enumerate(value):
        if not isinstance(item, str):
            raise ValidationError(
                f"Field '{field_name}[{index}]' must be a string, "
                f"got {type(item).__name__}."
            )
        if not item.strip():
            raise ValidationError(
                f"Field '{field_name}[{index}]' must not be empty or whitespace."
            )
    return list(value)


def _require_json_dict(value: Any, field_name: str) -> dict[str, Any]:
    """Validate that a value is a JSON-serializable dictionary with string keys."""
    if not isinstance(value, dict):
        raise ValidationError(
            f"Field '{field_name}' must be a dictionary, got {type(value).__name__}."
        )
    for key in value:
        if not isinstance(key, str):
            raise ValidationError(
                f"All keys in '{field_name}' must be strings, "
                f"got {type(key).__name__}."
            )
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValidationError(
            f"Field '{field_name}' must contain JSON-serializable values: {exc}"
        ) from exc
    return dict(value)


@dataclass
class TestCase:
    """Structured specification for a single software test case."""

    test_case_id: str
    title: str
    test_type: str
    requirement_support: str
    preconditions: list[str]
    steps: list[str]
    test_data: dict[str, Any]
    expected_result: str

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate all TestCase fields and constraints."""
        _require_non_empty_str(self.test_case_id, "test_case_id")
        _require_non_empty_str(self.title, "title")
        _require_non_empty_str(self.test_type, "test_type")
        if self.test_type not in _ALLOWED_TEST_TYPE_SET:
            allowed = ", ".join(ALLOWED_TEST_TYPES)
            raise ValidationError(
                f"Invalid test_type '{self.test_type}' for test case "
                f"'{self.test_case_id}'. Allowed values: {allowed}."
            )
        _require_non_empty_str(self.requirement_support, "requirement_support")
        if self.requirement_support not in _ALLOWED_REQUIREMENT_SUPPORT_SET:
            allowed_support = ", ".join(ALLOWED_REQUIREMENT_SUPPORT)
            raise ValidationError(
                f"Invalid requirement_support '{self.requirement_support}' for test case "
                f"'{self.test_case_id}'. Allowed values: {allowed_support}."
            )
        self.preconditions = _require_str_list(
            self.preconditions, "preconditions", allow_empty=True
        )
        self.steps = _require_str_list(self.steps, "steps", allow_empty=False)
        self.test_data = _require_json_dict(self.test_data, "test_data")
        _require_non_empty_str(self.expected_result, "expected_result")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation of this test case."""
        return {
            "test_case_id": self.test_case_id,
            "title": self.title,
            "test_type": self.test_type,
            "requirement_support": self.requirement_support,
            "preconditions": list(self.preconditions),
            "steps": list(self.steps),
            "test_data": dict(self.test_data),
            "expected_result": self.expected_result,
        }


@dataclass
class TestGenerationResult:
    """Complete validated output produced for a software requirement."""

    requirement_summary: str
    test_scenarios: list[str]
    test_cases: list[TestCase]
    assumptions: list[str] = field(default_factory=list)
    clarification_questions: list[str] = field(default_factory=list)
    coverage_notes: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate top-level fields, nested test cases, and ID uniqueness."""
        _require_non_empty_str(self.requirement_summary, "requirement_summary")
        self.test_scenarios = _require_str_list(
            self.test_scenarios, "test_scenarios", allow_empty=False
        )

        if not isinstance(self.test_cases, list):
            raise ValidationError(
                f"Field 'test_cases' must be a list, got {type(self.test_cases).__name__}."
            )
        if len(self.test_cases) == 0:
            raise ValidationError("Field 'test_cases' must contain at least one test case.")

        seen_ids: set[str] = set()
        validated_cases: list[TestCase] = []
        for index, case in enumerate(self.test_cases):
            if not isinstance(case, TestCase):
                raise ValidationError(
                    f"Field 'test_cases[{index}]' must be a TestCase instance, "
                    f"got {type(case).__name__}."
                )
            case.validate()
            normalized_id = case.test_case_id.strip()
            if normalized_id in seen_ids:
                raise ValidationError(
                    f"Duplicate test_case_id '{normalized_id}' found in test_cases."
                )
            seen_ids.add(normalized_id)
            validated_cases.append(case)
        self.test_cases = validated_cases

        self.assumptions = _require_str_list(
            self.assumptions, "assumptions", allow_empty=True
        )
        if any(case.requirement_support == "assumption" for case in self.test_cases):
            if len(self.assumptions) == 0:
                raise ValidationError(
                    "Field 'assumptions' must not be empty when any test case has "
                    "requirement_support='assumption'."
                )
        self.clarification_questions = _require_str_list(
            self.clarification_questions, "clarification_questions", allow_empty=True
        )
        self.coverage_notes = _require_str_list(
            self.coverage_notes, "coverage_notes", allow_empty=True
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation of the full result."""
        return {
            "requirement_summary": self.requirement_summary,
            "test_scenarios": list(self.test_scenarios),
            "test_cases": [case.to_dict() for case in self.test_cases],
            "assumptions": list(self.assumptions),
            "clarification_questions": list(self.clarification_questions),
            "coverage_notes": list(self.coverage_notes),
        }
