"""Tests for Python exception classification."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from error_analyzer.classifier import (
    SUPPORTED_EXCEPTIONS,
    UNKNOWN_CATEGORY,
    classify_exception,
)


@pytest.mark.parametrize("exception_name", SUPPORTED_EXCEPTIONS)
def test_classify_all_supported_exceptions(exception_name: str) -> None:
    assert classify_exception(exception_name) == exception_name


def test_classify_qualified_builtin_name() -> None:
    assert classify_exception("builtins.ValueError") == "ValueError"
    assert classify_exception("builtins.TypeError") == "TypeError"


@pytest.mark.parametrize(
    "unknown_name",
    [
        "CustomDomainError",
        "RuntimeError",
        "RecursionError",
        "json.decoder.JSONDecodeError",
        None,
        "",
        "   ",
    ],
)
def test_classify_unknown_and_missing_exceptions(unknown_name: str | None) -> None:
    assert classify_exception(unknown_name) == UNKNOWN_CATEGORY
