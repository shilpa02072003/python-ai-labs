"""Tests for terminal formatting, JSON serialization, and CLI behavior."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from error_analyzer import (
    analyze_traceback,
    format_json_report,
    format_terminal_report,
)
from error_analyzer.cli import run_cli

_SAMPLE_TB = (
    "Traceback (most recent call last):\n"
    '  File "app.py", line 10, in <module>\n'
    '    print(user["name"])\n'
    "TypeError: 'NoneType' object is not subscriptable\n"
)


def test_to_dict_and_json_serialization() -> None:
    result = analyze_traceback(_SAMPLE_TB)
    as_dict = result.to_dict()
    json_str = format_json_report(result)
    decoded = json.loads(json_str)

    assert decoded == as_dict
    assert decoded["exception_type"] == "TypeError"
    assert decoded["exception_category"] == "TypeError"
    assert decoded["filename"] == "app.py"
    assert decoded["line_number"] == 10
    assert decoded["source_line"] == 'print(user["name"])'
    assert decoded["confidence"] == "high"
    assert decoded["analysis_status"] == "complete"
    assert isinstance(decoded["evidence_notes"], list)


def test_terminal_report_formatting_contains_expected_sections() -> None:
    result = analyze_traceback(_SAMPLE_TB)
    report = format_terminal_report(result)

    assert "Python Error Analysis Report" in report
    assert "Exception       : TypeError" in report
    assert "File            : app.py" in report
    assert "Line            : 10" in report
    assert 'Source Line     : print(user["name"])' in report
    assert "Explanation:" in report
    assert "Likely Cause:" in report
    assert "Suggested Fix:" in report


def test_terminal_report_handles_missing_location_cleanly() -> None:
    result = analyze_traceback("ZeroDivisionError: division by zero")
    report = format_terminal_report(result)

    assert "File            : Not available" in report
    assert "Line            : Not available" in report
    assert "Source Line     : Not available" in report


def test_cli_reads_file_and_outputs_json(tmp_path: Path) -> None:
    tb_file = tmp_path / "sample.txt"
    tb_file.write_text(_SAMPLE_TB, encoding="utf-8")

    stdout = io.StringIO()
    stderr = io.StringIO()
    code = run_cli([str(tb_file), "--json"], stdout=stdout, stderr=stderr)

    assert code == 0
    assert stderr.getvalue() == ""
    payload = json.loads(stdout.getvalue())
    assert payload["exception_type"] == "TypeError"
    assert payload["line_number"] == 10


def test_cli_handles_missing_file_gracefully(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.txt"
    stdout = io.StringIO()
    stderr = io.StringIO()

    code = run_cli([str(missing)], stdout=stdout, stderr=stderr)

    assert code == 1
    assert stdout.getvalue() == ""
    assert "not found" in stderr.getvalue().lower()


def test_cli_handles_empty_input_gracefully(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("   \n", encoding="utf-8")

    stdout = io.StringIO()
    stderr = io.StringIO()
    code = run_cli([str(empty_file)], stdout=stdout, stderr=stderr)

    assert code == 1
    assert "empty" in stderr.getvalue().lower()
