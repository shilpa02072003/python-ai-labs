"""JSON report builder and writer for the Python Code Quality Analyzer."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any, Sequence

from src.rules import Issue


def build_report(filename: str, issues: Sequence[Issue]) -> dict[str, Any]:
    """Build the structured JSON-serializable report dictionary."""
    sorted_issues = sorted(issues, key=lambda issue: (issue.line, issue.rule_id))
    return {
        "filename": filename,
        "total_issues": len(sorted_issues),
        "issues": [issue.to_dict() for issue in sorted_issues],
    }


def format_report_json(report: dict[str, Any], *, indent: int = 2) -> str:
    """Serialize a report dictionary as formatted JSON."""
    return json.dumps(report, indent=indent)


def format_report_text(report: dict[str, Any]) -> str:
    """Format a report dictionary as a concise, human-readable summary."""
    filename = report["filename"]
    total = report["total_issues"]
    issues: list[dict[str, Any]] = report["issues"]

    lines = [f"Code Quality Report: {filename}"]
    if total == 0:
        lines.append("Total issues: 0 (no issues found)")
        return "\n".join(lines)

    counts = Counter(str(issue["severity"]) for issue in issues)
    breakdown = ", ".join(
        f"{counts[sev]} {sev}" for sev in ("error", "warning", "info") if counts[sev]
    )
    lines.append(f"Total issues: {total} ({breakdown})")
    lines.append("-" * 64)

    for issue in issues:
        sev = str(issue["severity"]).upper()
        lines.append(
            f"Line {issue['line']:>3}  [{sev:<7}] {issue['rule_id']}  {issue['message']}"
        )
        lines.append(f"          Fix: {issue['suggestion']}")

    return "\n".join(lines)


def write_report(report: dict[str, Any], output_path: Path) -> Path:
    """Write a report dictionary to disk as UTF-8 JSON, creating parent folders."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(format_report_json(report) + "\n", encoding="utf-8")
    return output_path
