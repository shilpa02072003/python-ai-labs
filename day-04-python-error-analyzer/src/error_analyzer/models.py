"""Typed data models for parsed tracebacks and diagnostic analysis results."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ParsedTraceback:
    """Structured representation of information extracted from a Python traceback."""

    exception_type: str | None = None
    exception_message: str | None = None
    filename: str | None = None
    line_number: int | None = None
    function_name: str | None = None
    source_line: str | None = None
    final_exception_line: str | None = None
    is_chained: bool = False
    frame_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Convert the parsed traceback into a JSON-serializable dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class AnalysisResult:
    """Complete deterministic error analysis result."""

    exception_type: str | None
    exception_category: str
    exception_message: str | None
    filename: str | None
    line_number: int | None
    source_line: str | None
    explanation: str
    likely_cause: str
    suggested_fix: str
    confidence: str
    analysis_status: str
    final_exception_line: str | None = None
    function_name: str | None = None
    is_chained: bool = False
    evidence_notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return a clean dictionary representation suitable for JSON serialization."""
        data = asdict(self)
        data["evidence_notes"] = list(self.evidence_notes)
        return data
