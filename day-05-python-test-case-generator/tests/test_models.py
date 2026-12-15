"""Tests for TestCase and TestGenerationResult dataclasses."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from test_generator.exceptions import ValidationError
from test_generator.models import (
    ALLOWED_REQUIREMENT_SUPPORT,
    ALLOWED_TEST_TYPES,
    TestCase as CaseModel,
    TestGenerationResult as GenerationResultModel,
)


def _make_test_case(**overrides: object) -> CaseModel:
    payload: dict[str, object] = {
        "test_case_id": "TC001",
        "title": "Valid login succeeds",
        "test_type": "positive",
        "requirement_support": "explicit",
        "preconditions": ["An account exists for <registered_email>."],
        "steps": [
            "Enter <registered_email>.",
            "Enter <valid_password>.",
            "Submit login.",
        ],
        "test_data": {
            "email": "<registered_email>",
            "password": "<valid_password>",
        },
        "expected_result": "User is authenticated.",
    }
    payload.update(overrides)
    return CaseModel(**payload)  # type: ignore[arg-type]


@pytest.mark.parametrize("test_type", ALLOWED_TEST_TYPES)
def test_valid_test_case_accepts_all_allowed_types(test_type: str) -> None:
    case = _make_test_case(test_type=test_type)
    assert case.test_type == test_type
    as_dict = case.to_dict()
    assert as_dict["test_case_id"] == "TC001"
    assert as_dict["test_type"] == test_type
    assert as_dict["requirement_support"] == "explicit"
    assert as_dict["test_data"] == {
        "email": "<registered_email>",
        "password": "<valid_password>",
    }


@pytest.mark.parametrize("support", ALLOWED_REQUIREMENT_SUPPORT)
def test_valid_test_case_accepts_all_allowed_requirement_support_values(
    support: str,
) -> None:
    case = _make_test_case(requirement_support=support)
    assert case.requirement_support == support
    assert case.to_dict()["requirement_support"] == support


@pytest.mark.parametrize("bad_type", ["security", "Positive", "POSITIVE", "", "   ", 123])
def test_invalid_test_type_raises_validation_error(bad_type: object) -> None:
    with pytest.raises(ValidationError, match="test_type"):
        _make_test_case(test_type=bad_type)


@pytest.mark.parametrize(
    "bad_support",
    ["inferred", "Explicit", "ASSUMPTION", "", "   ", None, 123],
)
def test_invalid_requirement_support_raises_validation_error(
    bad_support: object,
) -> None:
    with pytest.raises(ValidationError, match="requirement_support"):
        _make_test_case(requirement_support=bad_support)


@pytest.mark.parametrize(
    "field_name,bad_value",
    [
        ("test_case_id", ""),
        ("test_case_id", "   "),
        ("test_case_id", None),
        ("title", ""),
        ("title", 42),
        ("expected_result", ""),
        ("expected_result", None),
    ],
)
def test_missing_or_empty_required_test_case_fields_raise(
    field_name: str, bad_value: object
) -> None:
    with pytest.raises(ValidationError):
        _make_test_case(**{field_name: bad_value})


@pytest.mark.parametrize(
    "field_name,bad_value",
    [
        ("preconditions", "not-a-list"),
        ("preconditions", [123]),
        ("preconditions", [""]),
        ("steps", "not-a-list"),
        ("steps", []),
        ("steps", ["Step 1", "   "]),
        ("steps", [None]),
        ("test_data", ["not", "a", "dict"]),
        ("test_data", "invalid"),
        ("test_data", {1: "non-string-key"}),
        ("test_data", {"bad": {1, 2, 3}}),
        ("test_data", {"nan": float("nan")}),
    ],
)
def test_invalid_nested_test_case_data_raises(
    field_name: str, bad_value: object
) -> None:
    with pytest.raises(ValidationError):
        _make_test_case(**{field_name: bad_value})


def test_test_generation_result_to_dict_is_json_serializable() -> None:
    tc1 = _make_test_case(test_case_id="TC001", test_type="positive")
    tc2 = _make_test_case(
        test_case_id="TC002",
        title="Incorrect password rejected",
        test_type="negative",
        preconditions=[],
        test_data={"email": "user@example.com", "password": "wrong"},
        expected_result="Login fails with error message.",
    )
    result = GenerationResultModel(
        requirement_summary="Users log in with email and password.",
        test_scenarios=["Valid credentials", "Incorrect password"],
        test_cases=[tc1, tc2],
        assumptions=["Email and password are required."],
        clarification_questions=["Are password length limits defined?"],
        coverage_notes=["Covers positive and negative flows."],
    )

    serialized = result.to_dict()
    encoded = json.dumps(serialized)
    decoded = json.loads(encoded)

    assert decoded["requirement_summary"] == "Users log in with email and password."
    assert len(decoded["test_cases"]) == 2
    assert decoded["test_cases"][0]["test_case_id"] == "TC001"
    assert decoded["test_cases"][1]["preconditions"] == []


def test_test_generation_result_rejects_duplicate_ids_and_empty_collections() -> None:
    tc1 = _make_test_case(test_case_id="TC001")
    tc2 = _make_test_case(test_case_id="TC001")

    with pytest.raises(ValidationError, match="Duplicate test_case_id"):
        GenerationResultModel(
            requirement_summary="Login requirement",
            test_scenarios=["Scenario 1"],
            test_cases=[tc1, tc2],
        )

    with pytest.raises(ValidationError, match="test_cases"):
        GenerationResultModel(
            requirement_summary="Login requirement",
            test_scenarios=["Scenario 1"],
            test_cases=[],
        )

    with pytest.raises(ValidationError, match="test_scenarios"):
        GenerationResultModel(
            requirement_summary="Login requirement",
            test_scenarios=[],
            test_cases=[tc1],
        )

    with pytest.raises(ValidationError, match="TestCase"):
        GenerationResultModel(
            requirement_summary="Login requirement",
            test_scenarios=["Scenario 1"],
            test_cases=[{"test_case_id": "TC001"}],  # type: ignore[list-item]
        )


def test_assumption_test_case_requires_non_empty_assumptions() -> None:
    assumption_case = _make_test_case(
        test_case_id="TC002",
        test_type="negative",
        requirement_support="assumption",
    )

    with pytest.raises(ValidationError, match="assumptions"):
        GenerationResultModel(
            requirement_summary="Login requirement",
            test_scenarios=["Scenario 1"],
            test_cases=[assumption_case],
            assumptions=[],
        )
