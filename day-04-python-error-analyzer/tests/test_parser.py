"""Tests for Python traceback parsing."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from error_analyzer.parser import parse_traceback


def test_parse_standard_sample_traceback() -> None:
    tb = (
        "Traceback (most recent call last):\n"
        '  File "app.py", line 10, in <module>\n'
        '    print(user["name"])\n'
        "TypeError: 'NoneType' object is not subscriptable\n"
    )
    parsed = parse_traceback(tb)

    assert parsed.exception_type == "TypeError"
    assert parsed.exception_message == "'NoneType' object is not subscriptable"
    assert parsed.filename == "app.py"
    assert parsed.line_number == 10
    assert parsed.function_name == "<module>"
    assert parsed.source_line == 'print(user["name"])'
    assert parsed.final_exception_line == "TypeError: 'NoneType' object is not subscriptable"
    assert parsed.is_chained is False
    assert parsed.frame_count == 1


def test_parse_multi_frame_extracts_final_frame() -> None:
    tb = (
        "Traceback (most recent call last):\n"
        '  File "main.py", line 5, in run\n'
        "    process(items)\n"
        '  File "utils/helpers.py", line 42, in process\n'
        "    return items[3]\n"
        "IndexError: list index out of range\n"
    )
    parsed = parse_traceback(tb)

    assert parsed.exception_type == "IndexError"
    assert parsed.exception_message == "list index out of range"
    assert parsed.filename == "utils/helpers.py"
    assert parsed.line_number == 42
    assert parsed.function_name == "process"
    assert parsed.source_line == "return items[3]"
    assert parsed.frame_count == 2


def test_parse_syntax_error_with_caret_line() -> None:
    tb = (
        '  File "script.py", line 3\n'
        "    if x = 5:\n"
        "       ^\n"
        "SyntaxError: invalid syntax\n"
    )
    parsed = parse_traceback(tb)

    assert parsed.exception_type == "SyntaxError"
    assert parsed.exception_message == "invalid syntax"
    assert parsed.filename == "script.py"
    assert parsed.line_number == 3
    assert parsed.function_name is None
    assert parsed.source_line == "if x = 5:"


def test_parse_python311_tilde_caret_markers_are_ignored() -> None:
    tb = (
        "Traceback (most recent call last):\n"
        '  File "calc.py", line 14, in compute\n'
        "    total = a / b\n"
        "            ~~^~~\n"
        "ZeroDivisionError: division by zero\n"
    )
    parsed = parse_traceback(tb)

    assert parsed.exception_type == "ZeroDivisionError"
    assert parsed.exception_message == "division by zero"
    assert parsed.filename == "calc.py"
    assert parsed.line_number == 14
    assert parsed.source_line == "total = a / b"


def test_parse_chained_traceback_uses_final_exception() -> None:
    tb = (
        "Traceback (most recent call last):\n"
        '  File "db.py", line 12, in fetch\n'
        '    return cache["key"]\n'
        "KeyError: 'key'\n\n"
        "During handling of the above exception, another exception occurred:\n\n"
        "Traceback (most recent call last):\n"
        '  File "service.py", line 27, in load_user\n'
        "    raise ValueError('missing user record')\n"
        "ValueError: missing user record\n"
    )
    parsed = parse_traceback(tb)

    assert parsed.is_chained is True
    assert parsed.exception_type == "ValueError"
    assert parsed.exception_message == "missing user record"
    assert parsed.filename == "service.py"
    assert parsed.line_number == 27
    assert parsed.source_line == "raise ValueError('missing user record')"


def test_parse_missing_filename_and_line_number() -> None:
    tb = "ValueError: invalid literal for int() with base 10: 'abc'"
    parsed = parse_traceback(tb)

    assert parsed.exception_type == "ValueError"
    assert parsed.exception_message == "invalid literal for int() with base 10: 'abc'"
    assert parsed.filename is None
    assert parsed.line_number is None
    assert parsed.source_line is None
    assert parsed.frame_count == 0


def test_parse_frame_without_source_line_does_not_invent_source() -> None:
    tb = (
        "Traceback (most recent call last):\n"
        '  File "<frozen importlib._bootstrap>", line 1027, in _find_and_load\n'
        "ModuleNotFoundError: No module named 'missing_pkg'\n"
    )
    parsed = parse_traceback(tb)

    assert parsed.exception_type == "ModuleNotFoundError"
    assert parsed.exception_message == "No module named 'missing_pkg'"
    assert parsed.filename == "<frozen importlib._bootstrap>"
    assert parsed.line_number == 1027
    assert parsed.source_line is None


def test_parse_bare_exception_without_message() -> None:
    tb = (
        "Traceback (most recent call last):\n"
        '  File "worker.py", line 8, in run\n'
        "    raise KeyError\n"
        "KeyError\n"
    )
    parsed = parse_traceback(tb)

    assert parsed.exception_type == "KeyError"
    assert parsed.exception_message is None
    assert parsed.filename == "worker.py"
    assert parsed.line_number == 8


@pytest.mark.parametrize(
    "raw_input",
    [
        "",
        "   \n\t\n  ",
        "Just some plain log text without an error",
        "key: value pair in prose",
        "Traceback (most recent call last):",
    ],
)
def test_parse_empty_and_malformed_inputs(raw_input: str) -> None:
    parsed = parse_traceback(raw_input)

    assert parsed.exception_type is None
    assert parsed.filename is None
    assert parsed.line_number is None


def test_parse_non_string_raises_type_error() -> None:
    with pytest.raises(TypeError):
        parse_traceback(None)  # type: ignore[arg-type]
