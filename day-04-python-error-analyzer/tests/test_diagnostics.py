"""Tests for the rule-based diagnostic knowledge base."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from error_analyzer import analyze_traceback
from error_analyzer.classifier import SUPPORTED_EXCEPTIONS, UNKNOWN_CATEGORY
from error_analyzer.diagnostics import diagnose
from error_analyzer.models import ParsedTraceback


def test_diagnose_sample_none_subscriptable_scenario() -> None:
    tb = (
        "Traceback (most recent call last):\n"
        '  File "app.py", line 10, in <module>\n'
        '    print(user["name"])\n'
        "TypeError: 'NoneType' object is not subscriptable\n"
    )
    result = analyze_traceback(tb)

    assert result.exception_type == "TypeError"
    assert result.exception_category == "TypeError"
    assert result.filename == "app.py"
    assert result.line_number == 10
    assert result.source_line == 'print(user["name"])'
    assert "None" in result.likely_cause
    assert "None" in result.suggested_fix
    assert result.confidence == "high"
    assert result.analysis_status == "complete"


@pytest.mark.parametrize(
    ("exception_type", "message", "expected_cause_fragment"),
    [
        (
            "TypeError",
            "unsupported operand type(s) for +: 'int' and 'str'",
            "incompatible operand types",
        ),
        (
            "ValueError",
            "invalid literal for int() with base 10: 'abc'",
            "parse a string into a number",
        ),
        ("NameError", "name 'user_id' is not defined", "user_id"),
        (
            "AttributeError",
            "'NoneType' object has no attribute 'strip'",
            "None value",
        ),
        ("IndexError", "list index out of range", "out of range" if False else "bounds" if False else "position"),
        ("KeyError", "'token'", "'token'"),
        ("ZeroDivisionError", "division by zero", "divisor is 0"),
        (
            "FileNotFoundError",
            "[Errno 2] No such file or directory: 'data/config.json'",
            "data/config.json",
        ),
        ("ModuleNotFoundError", "No module named 'requests'", "requests"),
        (
            "ImportError",
            "cannot import name 'Client' from 'mypkg'",
            "Client",
        ),
        ("SyntaxError", "expected ':'", "colon"),
    ],
)
def test_known_diagnostic_rules_for_supported_exceptions(
    exception_type: str, message: str, expected_cause_fragment: str
) -> None:
    parsed = ParsedTraceback(
        exception_type=exception_type,
        exception_message=message,
        filename="sample.py",
        line_number=12,
        source_line="x = run()",
        final_exception_line=f"{exception_type}: {message}",
        frame_count=1,
    )
    result = diagnose(parsed, exception_type)

    assert result.exception_category in SUPPORTED_EXCEPTIONS
    assert result.analysis_status == "complete"
    assert result.confidence == "high"
    assert expected_cause_fragment in result.likely_cause
    assert result.explanation
    assert result.suggested_fix


def test_diagnose_missing_location_communicates_partial_evidence() -> None:
    parsed = ParsedTraceback(
        exception_type="NameError",
        exception_message="name 'config' is not defined",
        filename=None,
        line_number=None,
        source_line=None,
        final_exception_line="NameError: name 'config' is not defined",
        frame_count=0,
    )
    result = diagnose(parsed, "NameError")

    assert result.analysis_status == "partial"
    assert result.confidence == "medium"
    assert result.filename is None
    assert result.line_number is None
    assert any("missing" in note.lower() for note in result.evidence_notes)


def test_diagnose_known_exception_without_message_flags_insufficient_evidence() -> None:
    parsed = ParsedTraceback(
        exception_type="ValueError",
        exception_message=None,
        filename="app.py",
        line_number=5,
        source_line="validate()",
        final_exception_line="ValueError",
        frame_count=1,
    )
    result = diagnose(parsed, "ValueError")

    assert result.analysis_status == "insufficient_evidence"
    assert result.confidence == "low"
    assert "insufficient" in result.likely_cause.lower()


def test_diagnose_unknown_exception_reports_low_confidence() -> None:
    tb = (
        "Traceback (most recent call last):\n"
        '  File "api.py", line 22, in call_endpoint\n'
        "    raise CustomRateLimitError('too many requests')\n"
        "CustomRateLimitError: too many requests\n"
    )
    result = analyze_traceback(tb)

    assert result.exception_type == "CustomRateLimitError"
    assert result.exception_category == UNKNOWN_CATEGORY
    assert result.analysis_status == "partial"
    assert result.confidence == "low"
    assert "not covered" in result.explanation.lower()


@pytest.mark.parametrize("raw_input", ["", "   \n", "not a python traceback"])
def test_diagnose_empty_and_malformed_input(raw_input: str) -> None:
    result = analyze_traceback(raw_input)

    assert result.exception_type is None
    assert result.exception_category == UNKNOWN_CATEGORY
    assert result.analysis_status == "insufficient_evidence"
    assert result.confidence == "low"
    assert result.filename is None
    assert result.line_number is None
