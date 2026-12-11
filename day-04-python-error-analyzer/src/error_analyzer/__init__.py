"""Python Error Analyser package."""

from __future__ import annotations

from .classifier import SUPPORTED_EXCEPTIONS, UNKNOWN_CATEGORY, classify_exception
from .diagnostics import diagnose
from .models import AnalysisResult, ParsedTraceback
from .parser import parse_traceback
from .reporter import format_json_report, format_terminal_report


def analyze_traceback(raw_text: str) -> AnalysisResult:
    """Parse, classify, and diagnose a Python traceback string."""
    parsed = parse_traceback(raw_text)
    category = classify_exception(parsed.exception_type)
    return diagnose(parsed, category)


__all__ = [
    "AnalysisResult",
    "ParsedTraceback",
    "SUPPORTED_EXCEPTIONS",
    "UNKNOWN_CATEGORY",
    "analyze_traceback",
    "classify_exception",
    "diagnose",
    "format_json_report",
    "format_terminal_report",
    "parse_traceback",
]
