"""Orchestrator and CLI for the AST-based Python Code Quality Analyzer."""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Sequence

from src.report import (
    build_report,
    format_report_json,
    format_report_text,
    write_report,
)
from src.rules import ALL_RULES, Issue, RuleFunc


@dataclass(frozen=True)
class AnalysisResult:
    """Container for analysis findings on a single Python source file."""

    filename: str
    issues: list[Issue]


def analyze_source(
    source: str,
    filename: str = "<string>",
    rules: Sequence[RuleFunc] = ALL_RULES,
) -> AnalysisResult:
    """Parse Python source into an AST and run all quality rules safely."""
    tree = ast.parse(source, filename=filename)
    issues: list[Issue] = []
    for rule in rules:
        issues.extend(rule(tree))
    issues.sort(key=lambda issue: (issue.line, issue.rule_id))
    return AnalysisResult(filename=filename, issues=issues)


def analyze_file(
    file_path: Path,
    rules: Sequence[RuleFunc] = ALL_RULES,
) -> AnalysisResult:
    """Read a Python file from disk and analyze it without executing it."""
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    if not file_path.is_file():
        raise FileNotFoundError(f"Path is not a file: {file_path}")

    source = file_path.read_text(encoding="utf-8")
    return analyze_source(source, filename=str(file_path), rules=rules)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze a Python file for static code-quality issues using AST."
    )
    parser.add_argument(
        "target",
        type=Path,
        help="Path to the Python (.py) file to analyze.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional output path for the JSON report (defaults to output/<stem>_report.json).",
    )
    parser.add_argument(
        "-f",
        "--format",
        choices=("text", "json"),
        default="text",
        help="Console output format (the saved file in output/ is always JSON).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning a process exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    target: Path = args.target

    try:
        result = analyze_file(target)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except SyntaxError as exc:
        line_info = f" at line {exc.lineno}" if exc.lineno is not None else ""
        print(f"SyntaxError in '{target}'{line_info}: {exc.msg}", file=sys.stderr)
        return 1
    except (OSError, UnicodeDecodeError) as exc:
        print(f"Error reading '{target}': {exc}", file=sys.stderr)
        return 1

    report = build_report(result.filename, result.issues)
    output_path = args.output or (Path("output") / f"{target.stem}_report.json")
    written_path = write_report(report, output_path)

    rendered = (
        format_report_json(report)
        if args.format == "json"
        else format_report_text(report)
    )
    print(rendered)
    print(f"\nJSON report saved to: {written_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
