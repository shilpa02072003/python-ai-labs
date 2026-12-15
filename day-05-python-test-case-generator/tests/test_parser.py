"""Tests for JSON response parsing and strict schema validation."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from test_generator.exceptions import ResponseParseError, ValidationError
from test_generator.parser import parse_test_generation_response


def _valid_payload() -> dict[str, object]:
    return {
        "requirement_summary": "User logs in with email and password.",
        "test_scenarios": [
            "Positive: Valid credentials",
            "Negative: Incorrect password",
            "Boundary: Single-character input",
            "Edge: Email with whitespace",
        ],
        "test_cases": [
            {
                "test_case_id": "TC001",
                "title": "Valid login",
                "test_type": "positive",
                "requirement_support": "explicit",
                "preconditions": ["Account exists for <registered_email>"],
                "steps": [
                    "Enter <registered_email>",
                    "Enter <valid_password>",
                    "Submit",
                ],
                "test_data": {
                    "email": "<registered_email>",
                    "password": "<valid_password>",
                },
                "expected_result": "User accesses account.",
            },
            {
                "test_case_id": "TC002",
                "title": "Incorrect password",
                "test_type": "negative",
                "requirement_support": "explicit",
                "preconditions": ["Account exists for <registered_email>"],
                "steps": [
                    "Enter <registered_email>",
                    "Enter <incorrect_password>",
                    "Submit",
                ],
                "test_data": {
                    "email": "<registered_email>",
                    "password": "<incorrect_password>",
                },
                "expected_result": "Authentication fails and access is denied.",
            },
        ],
        "assumptions": ["Both fields are required."],
        "clarification_questions": ["Are there password length constraints?"],
        "coverage_notes": ["Specifications only; not executed."],
    }


def test_parse_valid_json_returns_result() -> None:
    raw = json.dumps(_valid_payload())
    result = parse_test_generation_response(raw)

    assert result.requirement_summary == "User logs in with email and password."
    assert len(result.test_cases) == 2
    assert result.test_cases[0].test_case_id == "TC001"
    assert result.test_cases[1].test_type == "negative"
    assert result.clarification_questions == ["Are there password length constraints?"]


@pytest.mark.parametrize(
    "bad_raw",
    [
        "",
        "   \n\t ",
        "{not valid json",
        "```json\n" + json.dumps(_valid_payload()) + "\n```",
        json.dumps(_valid_payload()) + "\nExtra trailing text",
        '{"requirement_summary": NaN}',
    ],
)
def test_parse_malformed_json_raises_response_parse_error(bad_raw: str) -> None:
    with pytest.raises(ResponseParseError):
        parse_test_generation_response(bad_raw)


def test_parse_non_string_raises_response_parse_error() -> None:
    with pytest.raises(ResponseParseError):
        parse_test_generation_response(None)  # type: ignore[arg-type]


def test_parse_non_object_root_raises_validation_error() -> None:
    with pytest.raises(ValidationError, match="object"):
        parse_test_generation_response('["not", "an", "object"]')


@pytest.mark.parametrize(
    "missing_key",
    [
        "requirement_summary",
        "test_scenarios",
        "test_cases",
        "assumptions",
        "clarification_questions",
        "coverage_notes",
    ],
)
def test_parse_missing_top_level_field_raises_validation_error(missing_key: str) -> None:
    payload = _valid_payload()
    del payload[missing_key]

    with pytest.raises(ValidationError, match=missing_key):
        parse_test_generation_response(json.dumps(payload))


@pytest.mark.parametrize(
    "field_name,bad_value",
    [
        ("requirement_summary", 123),
        ("requirement_summary", "   "),
        ("test_scenarios", "Scenario 1"),
        ("test_cases", {"TC001": {}}),
        ("assumptions", "Assumption 1"),
        ("clarification_questions", [1, 2]),
        ("coverage_notes", None),
    ],
)
def test_parse_invalid_top_level_field_types_raise_validation_error(
    field_name: str, bad_value: object
) -> None:
    payload = _valid_payload()
    payload[field_name] = bad_value

    with pytest.raises(ValidationError):
        parse_test_generation_response(json.dumps(payload))


def test_parse_empty_test_cases_list_raises_validation_error() -> None:
    payload = _valid_payload()
    payload["test_cases"] = []

    with pytest.raises(ValidationError, match="at least one test case"):
        parse_test_generation_response(json.dumps(payload))


def test_parse_duplicate_test_case_ids_raise_validation_error() -> None:
    payload = _valid_payload()
    cases = copy.deepcopy(payload["test_cases"])
    assert isinstance(cases, list)
    cases[1]["test_case_id"] = "TC001"
    payload["test_cases"] = cases

    with pytest.raises(ValidationError, match="Duplicate test_case_id"):
        parse_test_generation_response(json.dumps(payload))


def test_parse_invalid_test_type_raises_validation_error() -> None:
    payload = _valid_payload()
    cases = copy.deepcopy(payload["test_cases"])
    assert isinstance(cases, list)
    cases[0]["test_type"] = "regression"
    payload["test_cases"] = cases

    with pytest.raises(ValidationError, match="test_type"):
        parse_test_generation_response(json.dumps(payload))


def test_parse_invalid_or_missing_requirement_support_raises_validation_error() -> None:
    payload = _valid_payload()
    cases = copy.deepcopy(payload["test_cases"])
    assert isinstance(cases, list)
    del cases[0]["requirement_support"]
    payload["test_cases"] = cases

    with pytest.raises(ValidationError, match="requirement_support"):
        parse_test_generation_response(json.dumps(payload))

    payload2 = _valid_payload()
    cases2 = copy.deepcopy(payload2["test_cases"])
    assert isinstance(cases2, list)
    cases2[0]["requirement_support"] = "speculative"
    payload2["test_cases"] = cases2

    with pytest.raises(ValidationError, match="requirement_support"):
        parse_test_generation_response(json.dumps(payload2))


def test_parse_assumption_case_with_empty_assumptions_raises_validation_error() -> None:
    payload = _valid_payload()
    cases = copy.deepcopy(payload["test_cases"])
    assert isinstance(cases, list)
    cases[1]["requirement_support"] = "assumption"
    payload["test_cases"] = cases
    payload["assumptions"] = []

    with pytest.raises(ValidationError, match="assumptions"):
        parse_test_generation_response(json.dumps(payload))


@pytest.mark.parametrize(
    "mutator",
    [
        lambda cases: cases.__setitem__(0, "not-a-dict"),
        lambda cases: cases[0].pop("steps"),
        lambda cases: cases[0].__setitem__("steps", []),
        lambda cases: cases[0].__setitem__("preconditions", "none"),
        lambda cases: cases[0].__setitem__("test_data", ["bad"]),
        lambda cases: cases[0].__setitem__("title", ""),
    ],
)
def test_parse_invalid_nested_test_case_raises_validation_error(mutator: object) -> None:
    payload = _valid_payload()
    cases = copy.deepcopy(payload["test_cases"])
    assert isinstance(cases, list)
    mutator(cases)  # type: ignore[operator]
    payload["test_cases"] = cases

    with pytest.raises(ValidationError):
        parse_test_generation_response(json.dumps(payload))
