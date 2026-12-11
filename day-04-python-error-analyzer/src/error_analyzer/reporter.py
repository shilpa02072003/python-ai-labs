"""Formatting utilities for presenting diagnostic analysis results."""

from __future__ import annotations

import json

from .models import AnalysisResult


def _display_value(value: str | int | None) -> str:
    if value is None:
        return "Not available"
    return str(value)


def format_terminal_report(result: AnalysisResult) -> str:
    """Format an ``AnalysisResult`` into a human-readable terminal report."""
    lines: list[str] = [
        "Python Error Analysis Report",
        "============================",
        f"Status          : {result.analysis_status}",
        f"Exception       : {_display_value(result.exception_type)}",
        f"Category        : {result.exception_category}",
        f"Message         : {_display_value(result.exception_message)}",
        f"File            : {_display_value(result.filename)}",
        f"Line            : {_display_value(result.line_number)}",
    ]

    if result.function_name is not None:
        lines.append(f"Function        : {result.function_name}")

    lines.append(f"Source Line     : {_display_value(result.source_line)}")
    lines.append(f"Confidence      : {result.confidence}")

    if result.is_chained:
        lines.append("Chained Error   : Yes (showing final exception)")

    lines.extend(
        [
            "",
            "Explanation:",
            f"  {result.explanation}",
            "",
            "Likely Cause:",
            f"  {result.likely_cause}",
            "",
            "Suggested Fix:",
            f"  {result.suggested_fix}",
        ]
    )

    if result.evidence_notes:
        lines.append("")
        lines.append("Notes:")
        for note in result.evidence_notes:
            lines.append(f"  - {note}")

    return "\n".join(lines)


def format_json_report(result: AnalysisResult, indent: int = 2) -> str:
    """Serialize an ``AnalysisResult`` into formatted JSON text."""
    return json.dumps(result.to_dict(), indent=indent)
