"""Tests for TestCaseGenerator orchestration and CLI behavior."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT))

from app.main import run_cli
from test_generator.exceptions import (
    InvalidRequirementError,
    ProviderConnectionError,
    ProviderResponseError,
    ResponseParseError,
    ValidationError,
)
from test_generator.generator import TestCaseGenerator as Generator
from test_generator.providers import LLMProvider, MockLLMProvider

LOGIN_USER_STORY = (
    "As a user, I want to log in using my email and password "
    "so that I can access my account."
)


def test_generator_success_with_default_mock_provider_for_login_story() -> None:
    provider = MockLLMProvider()
    generator = Generator(provider)

    result = generator.generate(LOGIN_USER_STORY)

    assert len(provider.calls) == 1
    messages = provider.calls[0]
    assert messages[0]["role"] == "system"
    for category in ("positive", "negative", "boundary", "edge"):
        assert category in messages[0]["content"]
    assert messages[1]["role"] == "user"
    assert LOGIN_USER_STORY in messages[1]["content"]

    categories = {tc.test_type for tc in result.test_cases}
    assert categories == {"positive", "negative", "boundary", "edge"}
    support_values = {tc.requirement_support for tc in result.test_cases}
    assert support_values == {"explicit", "assumption"}
    assert len(result.assumptions) >= 1
    assert len(result.clarification_questions) >= 1


def test_system_prompt_prohibits_inventing_unspecified_business_rules() -> None:
    from test_generator.prompts import SYSTEM_PROMPT

    lower_prompt = SYSTEM_PROMPT.lower()
    assert "password policies" in lower_prompt
    assert "exact error messages" in lower_prompt
    assert "field-level" in lower_prompt
    assert "ui submission" in lower_prompt
    assert "redirect destinations" in lower_prompt
    assert "account verification" in lower_prompt
    assert "specific user credentials" in lower_prompt
    assert "do not force all four categories" in lower_prompt
    assert "do not invent numeric limits" in lower_prompt
    assert 'keep "test_scenarios" strictly consistent with "test_cases"' in lower_prompt
    assert "do not include irrelevant preconditions" in lower_prompt
    assert "every meaningful behavior, precondition, step, and expected result" in lower_prompt
    assert "reasonable qa test idea from a requirement-backed expected result" in lower_prompt
    assert "incorrect-password, unregistered-email, or other negative failure outcomes" in lower_prompt
    assert "<registered_email>" in SYSTEM_PROMPT
    assert "<valid_password>" in SYSTEM_PROMPT
    assert '"requirement_support"' in SYSTEM_PROMPT
    assert '"explicit"' in SYSTEM_PROMPT
    assert '"assumption"' in SYSTEM_PROMPT


def test_login_story_regression_avoids_invented_rules_and_fabricated_credentials() -> None:
    provider = MockLLMProvider()
    generator = Generator(provider)

    result = generator.generate(LOGIN_USER_STORY)
    cases_and_scenarios_serialized = json.dumps(
        {
            "requirement_summary": result.requirement_summary,
            "test_scenarios": result.test_scenarios,
            "test_cases": [tc.to_dict() for tc in result.test_cases],
        }
    ).lower()

    # No invented password policy numbers/rules, exact error strings, redirect destinations,
    # account states, or fabricated real-looking credentials in scenarios or test cases.
    for forbidden_invention in (
        "9 characters",
        "8 characters",
        "invalid password",
        "home page",
        "homepage",
        "dashboard",
        "verified",
        "verification",
        "locked out",
        "account is locked",
        "suspended",
        "example.com",
        "user@",
        "validpasswordsample",
    ):
        assert forbidden_invention not in cases_and_scenarios_serialized

    explicit_cases = [tc for tc in result.test_cases if tc.requirement_support == "explicit"]
    assumption_cases = [
        tc for tc in result.test_cases if tc.requirement_support == "assumption"
    ]
    assert len(explicit_cases) == 1
    assert explicit_cases[0].test_type == "positive"
    assert len(assumption_cases) >= 1

    # Invalid-password, unregistered-email, and other negative cases must not be
    # labeled explicit when the requirement does not specify failure behavior.
    negative_cases = [tc for tc in result.test_cases if tc.test_type == "negative"]
    assert len(negative_cases) >= 2
    assert all(tc.requirement_support == "assumption" for tc in negative_cases)
    assert any("invalid credentials" in a.lower() for a in result.assumptions)

    # Explicit test cases must not claim unsupported verification, redirects,
    # field-level error placement, or UI submission/validation behavior.
    for tc in explicit_cases:
        explicit_text = json.dumps(tc.to_dict()).lower()
        for unsupported_explicit_claim in (
            "verified",
            "verification",
            "redirect",
            "dashboard",
            "home page",
            "field-level",
            "inline error",
            "under the",
            "submit button",
            "button disabled",
            "form submission blocked",
            "required field",
            "required-field",
        ):
            assert unsupported_explicit_claim not in explicit_text

    # Empty-input test cases must not be labeled explicit and must have no
    # irrelevant preconditions (such as registered accounts or open UI page state).
    empty_input_cases = [
        tc
        for tc in result.test_cases
        if tc.test_data.get("email") == "" and tc.test_data.get("password") == ""
    ]
    assert empty_input_cases
    for tc in empty_input_cases:
        assert tc.requirement_support == "assumption"
        for pre in tc.preconditions:
            lower_pre = pre.lower()
            assert "account exists" not in lower_pre
            assert "interface is open" not in lower_pre
            assert "page is open" not in lower_pre

    # Every category named in test_scenarios must correspond to an actual test case.
    actual_types = {tc.test_type for tc in result.test_cases}
    scenarios_text = " ".join(result.test_scenarios).lower()
    for category in ("positive", "negative", "boundary", "edge"):
        if category in scenarios_text:
            assert category in actual_types

    # Neutral placeholders are used in test_data for non-empty credential inputs
    non_empty_emails = [
        tc.test_data["email"]
        for tc in result.test_cases
        if isinstance(tc.test_data.get("email"), str) and tc.test_data["email"]
    ]
    assert non_empty_emails
    assert all(
        email.startswith("<") and email.endswith(">") for email in non_empty_emails
    )

    # Assumption-dependent test cases clearly identify their assumption and avoid
    # claiming confirmed behavior.
    for tc in assumption_cases:
        assert any(p.startswith("Assumption:") for p in tc.preconditions)
        lower_expected = tc.expected_result.lower()
        assert (
            "assumption" in lower_expected
            or "unconfirmed" in lower_expected
            or "requires confirmation" in lower_expected
        )

    # Clarification questions address the missing rules explicitly
    questions_joined = " ".join(result.clarification_questions).lower()
    for topic in ("length", "error", "case", "locked"):
        assert topic in questions_joined
    assert any(
        word in questions_joined for word in ("redirect", "destination", "land", "directed")
    )


def test_parser_still_allows_explicit_dashboard_verified_and_required_when_grounded() -> None:
    explicit_requirement = (
        "Only verified users with required email and password fields can log in "
        "and are redirected to the dashboard."
    )
    payload = {
        "requirement_summary": explicit_requirement,
        "test_scenarios": ["Positive (explicit): Verified user redirects to dashboard."],
        "test_cases": [
            {
                "test_case_id": "TC001",
                "title": "Verified user logs in and is redirected to dashboard",
                "test_type": "positive",
                "requirement_support": "explicit",
                "preconditions": [
                    "Account for <registered_email> is verified and has <valid_password>."
                ],
                "steps": [
                    "Provide <registered_email> and <valid_password>.",
                    "Submit login credentials.",
                ],
                "test_data": {
                    "email": "<registered_email>",
                    "password": "<valid_password>",
                },
                "expected_result": "User is authenticated and redirected to the dashboard.",
            }
        ],
        "assumptions": [],
        "clarification_questions": [],
        "coverage_notes": [
            "Covers explicit positive path only; no ungrounded boundary rules invented."
        ],
    }

    generator = Generator(MockLLMProvider(response=json.dumps(payload)))
    result = generator.generate(explicit_requirement)

    assert len(result.test_cases) == 1
    assert result.test_cases[0].requirement_support == "explicit"
    assert "dashboard" in result.test_cases[0].expected_result.lower()


def test_explicit_negative_behavior_remains_valid_when_requirement_specifies_it() -> None:
    explicit_negative_requirement = (
        "Users can log in with email and password. Incorrect passwords must reject login "
        "with an authentication error, and unregistered emails must be rejected."
    )
    payload = {
        "requirement_summary": explicit_negative_requirement,
        "test_scenarios": [
            "Positive (explicit): Valid login succeeds.",
            "Negative (explicit): Incorrect password rejected with authentication error.",
            "Negative (explicit): Unregistered email rejected.",
        ],
        "test_cases": [
            {
                "test_case_id": "TC001",
                "title": "Valid login succeeds",
                "test_type": "positive",
                "requirement_support": "explicit",
                "preconditions": [
                    "Account exists for <registered_email> with <valid_password>."
                ],
                "steps": [
                    "Provide <registered_email> and <valid_password>.",
                    "Submit login credentials.",
                ],
                "test_data": {
                    "email": "<registered_email>",
                    "password": "<valid_password>",
                },
                "expected_result": "User is authenticated and granted account access.",
            },
            {
                "test_case_id": "TC002",
                "title": "Incorrect password rejected with authentication error",
                "test_type": "negative",
                "requirement_support": "explicit",
                "preconditions": ["Account exists for <registered_email>."],
                "steps": [
                    "Provide <registered_email> and <incorrect_password>.",
                    "Submit login credentials.",
                ],
                "test_data": {
                    "email": "<registered_email>",
                    "password": "<incorrect_password>",
                },
                "expected_result": "Login is rejected with an authentication error.",
            },
            {
                "test_case_id": "TC003",
                "title": "Unregistered email rejected",
                "test_type": "negative",
                "requirement_support": "explicit",
                "preconditions": ["No account is registered for <unregistered_email>."],
                "steps": [
                    "Provide <unregistered_email> and <any_non_empty_password>.",
                    "Submit login credentials.",
                ],
                "test_data": {
                    "email": "<unregistered_email>",
                    "password": "<any_non_empty_password>",
                },
                "expected_result": "Login is rejected without granting access.",
            },
        ],
        "assumptions": [],
        "clarification_questions": [],
        "coverage_notes": ["Covers explicitly specified positive and negative paths."],
    }

    generator = Generator(MockLLMProvider(response=json.dumps(payload)))
    result = generator.generate(explicit_negative_requirement)

    assert len(result.test_cases) == 3
    assert all(tc.requirement_support == "explicit" for tc in result.test_cases)
    assert [tc.test_type for tc in result.test_cases] == [
        "positive",
        "negative",
        "negative",
    ]


@pytest.mark.parametrize("bad_requirement", ["", "   \n\t ", None, 123])
def test_generator_rejects_empty_or_invalid_requirement(
    bad_requirement: object,
) -> None:
    provider = MockLLMProvider()
    generator = Generator(provider)

    with pytest.raises(InvalidRequirementError):
        generator.generate(bad_requirement)  # type: ignore[arg-type]

    assert provider.calls == []


def test_generator_rejects_invalid_llm_output() -> None:
    bad_json_provider = MockLLMProvider(response="not json")
    generator = Generator(bad_json_provider)
    with pytest.raises(ResponseParseError):
        generator.generate(LOGIN_USER_STORY)

    bad_schema_provider = MockLLMProvider(response='{"requirement_summary": "x"}')
    generator_schema = Generator(bad_schema_provider)
    with pytest.raises(ValidationError):
        generator_schema.generate(LOGIN_USER_STORY)


def test_generator_propagates_provider_failures() -> None:
    failing_provider = MockLLMProvider(
        error=ProviderConnectionError("Ollama unreachable")
    )
    generator = Generator(failing_provider)

    with pytest.raises(ProviderConnectionError, match="Ollama unreachable"):
        generator.generate(LOGIN_USER_STORY)


def test_generator_rejects_non_string_provider_return() -> None:
    class BadReturnProvider(LLMProvider):
        def generate(self, messages: object) -> str:
            return {"unexpected": "dict"}  # type: ignore[return-value]

    generator = Generator(BadReturnProvider())
    with pytest.raises(ProviderResponseError):
        generator.generate(LOGIN_USER_STORY)


def test_cli_accepts_requirement_argument_and_outputs_valid_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEST_GENERATOR_LLM_PROVIDER", "mock")
    stdout = io.StringIO()
    stderr = io.StringIO()

    exit_code = run_cli([LOGIN_USER_STORY], stdout=stdout, stderr=stderr)

    assert exit_code == 0
    assert stderr.getvalue() == ""
    parsed = json.loads(stdout.getvalue())
    assert len(parsed["test_cases"]) >= 4
    assert {tc["test_type"] for tc in parsed["test_cases"]} == {
        "positive",
        "negative",
        "boundary",
        "edge",
    }


def test_cli_reads_requirement_from_file_and_writes_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEST_GENERATOR_LLM_PROVIDER", "mock")
    req_file = tmp_path / "story.txt"
    req_file.write_text(LOGIN_USER_STORY, encoding="utf-8")
    out_file = tmp_path / "out" / "cases.json"

    stdout = io.StringIO()
    stderr = io.StringIO()
    exit_code = run_cli(
        ["--file", str(req_file), "--output", str(out_file)],
        stdout=stdout,
        stderr=stderr,
    )

    assert exit_code == 0
    assert out_file.exists()
    assert json.loads(out_file.read_text(encoding="utf-8")) == json.loads(
        stdout.getvalue()
    )


def test_cli_error_cases_return_nonzero_exit_code(tmp_path: Path) -> None:
    stdout = io.StringIO()
    stderr = io.StringIO()

    # Missing both requirement and --file
    assert run_cli([], stdout=stdout, stderr=stderr) == 2
    assert "required" in stderr.getvalue().lower()

    # Missing file
    stderr = io.StringIO()
    assert (
        run_cli(["--file", str(tmp_path / "missing.txt")], stdout=stdout, stderr=stderr)
        == 1
    )
    assert "not found" in stderr.getvalue().lower()

    # Both requirement and --file
    stderr = io.StringIO()
    assert (
        run_cli(["some req", "--file", "file.txt"], stdout=stdout, stderr=stderr) == 2
    )
