"""Unit tests for the Day 2 Python Code Quality Analyzer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.analyzer import analyze_file, analyze_source, main
from src.report import build_report, format_report_text, write_report
from src.rules import (
    check_duplicate_names,
    check_function_length,
    check_missing_docstrings,
    check_too_many_parameters,
    check_unused_imports,
    check_unused_parameters,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_q001_unused_imports_and_aliases() -> None:
    code = """
import json
import os.path
import numpy as np
from pathlib import Path
from typing import Any

def f(x: Any) -> str:
    return os.path.join(str(Path(".")), str(x))
"""
    issues = analyze_source(code, rules=[check_unused_imports]).issues
    messages = [issue.message for issue in issues]
    assert all(issue.rule_id == "Q001" for issue in issues)
    assert any("'json'" in msg for msg in messages)
    assert any("'np'" in msg for msg in messages)
    assert not any("'os'" in msg for msg in messages)
    assert not any("'Path'" in msg for msg in messages)
    assert not any("'Any'" in msg for msg in messages)


def test_q001_reassignment_does_not_count_as_usage_and_skips_future_and_star() -> None:
    code = """
from __future__ import annotations
from math import *
import sys

sys = 42
"""
    issues = analyze_source(code, rules=[check_unused_imports]).issues
    assert len(issues) == 1
    assert issues[0].rule_id == "Q001"
    assert "'sys'" in issues[0].message


def test_q002_unused_parameters_respects_conventions_and_shadowing() -> None:
    code = """
class Service:
    def run(self, item: int, _ignored: str, dead_param: float) -> int:
        def helper(item: int) -> int:
            return item + 1
        return helper(10)

    def abstract_stub(self, missing_impl: int) -> None:
        raise NotImplementedError("Subclasses implement this")
"""
    issues = analyze_source(code, rules=[check_unused_parameters]).issues
    flagged = [issue.message for issue in issues]
    assert len(flagged) == 2
    assert any("'item'" in msg for msg in flagged)
    assert any("'dead_param'" in msg for msg in flagged)
    assert not any("'self'" in msg for msg in flagged)
    assert not any("'_ignored'" in msg for msg in flagged)
    assert not any("'missing_impl'" in msg for msg in flagged)


def test_q003_missing_docstrings() -> None:
    code = """
def has_doc():
    \"\"\"Documented.\"\"\"
    return 1

def blank_doc():
    \"\"\"   \"\"\"
    return 2

async def missing_async():
    return 3
"""
    issues = analyze_source(code, rules=[check_missing_docstrings]).issues
    assert len(issues) == 2
    assert all(issue.rule_id == "Q003" for issue in issues)
    assert {issue.line for issue in issues} == {6, 10}


def test_q004_too_many_parameters() -> None:
    code = """
def ok(a, b, *, c=1):
    return a + b + c

def too_many(a, b, c, *args):
    return a + b + c + len(args)
"""
    issues = analyze_source(code, rules=[check_too_many_parameters]).issues
    assert len(issues) == 1
    assert issues[0].rule_id == "Q004"
    assert "too_many" in issues[0].message


def test_q005_function_length() -> None:
    twenty_lines = "\n".join(["def exact_twenty():", '    """Ok."""'] + ["    x = 1"] * 18)
    twenty_one_lines = "\n".join(["def twenty_one():", '    """Too long."""'] + ["    x = 1"] * 19)

    assert analyze_source(twenty_lines, rules=[check_function_length]).issues == []
    issues = analyze_source(twenty_one_lines, rules=[check_function_length]).issues
    assert len(issues) == 1
    assert issues[0].rule_id == "Q005"
    assert "21 lines" in issues[0].message


def test_q006_duplicate_names_within_same_scope_only() -> None:
    code = """
from typing import overload

class Alpha:
    def run(self) -> int:
        return 1

    @property
    def value(self) -> int:
        return 1

    @value.setter
    def value(self, v: int) -> None:
        self._v = v

class Beta:
    def run(self) -> int:
        return 2

@overload
def parse(x: int) -> int: ...

@overload
def parse(x: str) -> str: ...

def parse(x):
    return x

def dup():
    pass

def dup():
    pass

class Alpha:
    pass
"""
    issues = analyze_source(code, rules=[check_duplicate_names]).issues
    assert len(issues) == 2
    assert all(issue.rule_id == "Q006" for issue in issues)
    assert any("dup" in issue.message for issue in issues)
    assert any("Alpha" in issue.message for issue in issues)


def test_analyze_file_does_not_execute_code(tmp_path: Path) -> None:
    evil_file = tmp_path / "do_not_run.py"
    evil_file.write_text('raise RuntimeError("Should never execute!")\n', encoding="utf-8")

    result = analyze_file(evil_file)
    assert result.filename == str(evil_file)
    assert result.issues == []


def test_missing_file_and_syntax_error_handling(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    missing = tmp_path / "missing.py"
    with pytest.raises(FileNotFoundError):
        analyze_file(missing)
    assert main([str(missing)]) == 1
    assert "File not found" in capsys.readouterr().err

    broken = tmp_path / "broken.py"
    broken.write_text("def oops(:\n    pass\n", encoding="utf-8")
    with pytest.raises(SyntaxError):
        analyze_file(broken)
    assert main([str(broken)]) == 1
    assert "SyntaxError" in capsys.readouterr().err


def test_report_generation_and_samples(tmp_path: Path) -> None:
    good_result = analyze_file(PROJECT_ROOT / "sample" / "good_code.py")
    assert good_result.issues == []

    poor_result = analyze_file(PROJECT_ROOT / "sample" / "poor_code.py")
    rule_ids = {issue.rule_id for issue in poor_result.issues}
    assert rule_ids == {"Q001", "Q002", "Q003", "Q004", "Q005", "Q006"}

    report = build_report(poor_result.filename, poor_result.issues)
    assert report["filename"] == poor_result.filename
    assert report["total_issues"] == len(poor_result.issues)
    assert all(
        {"rule_id", "severity", "line", "message", "suggestion"} <= set(item.keys())
        for item in report["issues"]
    )

    out_file = tmp_path / "nested" / "report.json"
    write_report(report, out_file)
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded == report


def test_format_report_text_and_cli_formats(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    empty_report = build_report("clean.py", [])
    empty_text = format_report_text(empty_report)
    assert "Total issues: 0 (no issues found)" in empty_text

    poor_path = PROJECT_ROOT / "sample" / "poor_code.py"
    out_file = tmp_path / "poor_report.json"

    assert main([str(poor_path), "--output", str(out_file)]) == 0
    text_out = capsys.readouterr().out
    assert "Code Quality Report:" in text_out
    assert "[WARNING] Q001" in text_out
    assert "Fix:" in text_out

    assert main([str(poor_path), "--output", str(out_file), "--format", "json"]) == 0
    json_out = capsys.readouterr().out
    parsed = json.loads(json_out)
    assert parsed["total_issues"] == 8
