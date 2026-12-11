"""Deterministic Python traceback parser.

Extracts structured error details from standard, partial, or chained Python
tracebacks without executing any user-supplied code.
"""

from __future__ import annotations

import re

from .models import ParsedTraceback

_CHAIN_MARKERS = frozenset(
    {
        "During handling of the above exception, another exception occurred:",
        "The above exception was the direct cause of the following exception:",
    }
)

_TRACEBACK_HEADER = "Traceback (most recent call last):"

_FRAME_RE = re.compile(
    r'^\s*File\s+"([^"]+)",\s+line\s+(\d+)(?:,\s+in\s+(.+))?\s*$'
)
_CARET_LINE_RE = re.compile(r"^\s*[~^]+\s*$")
_EXCEPTION_WITH_MSG_RE = re.compile(
    r"^([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)\s*:\s*(.*)$"
)
_BARE_EXCEPTION_RE = re.compile(
    r"^([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)$"
)

_KNOWN_EXCEPTION_NAMES = frozenset(
    {
        "StopIteration",
        "StopAsyncIteration",
        "SystemExit",
        "KeyboardInterrupt",
        "GeneratorExit",
    }
)
_EXCEPTION_SUFFIXES = ("Error", "Exception", "Warning", "Interrupt", "Exit")


def _looks_like_exception_name(name: str) -> bool:
    short_name = name.rsplit(".", 1)[-1]
    return short_name in _KNOWN_EXCEPTION_NAMES or short_name.endswith(
        _EXCEPTION_SUFFIXES
    )


def _split_chained_sections(lines: list[str]) -> tuple[list[list[str]], bool]:
    """Split traceback lines into sections at Python exception-chaining boundaries."""
    sections: list[list[str]] = []
    current: list[str] = []
    saw_chain_marker = False

    for line in lines:
        if line.strip() in _CHAIN_MARKERS:
            saw_chain_marker = True
            if any(item.strip() for item in current):
                sections.append(current)
            current = []
        else:
            current.append(line)

    if any(item.strip() for item in current):
        sections.append(current)

    is_chained = saw_chain_marker or len(sections) > 1
    return sections, is_chained


def _parse_exception_line(
    line: str, *, has_traceback_context: bool
) -> tuple[str | None, str | None, str | None]:
    """Attempt to parse an exception header line into (type, message, raw_line)."""
    stripped = line.strip()
    if not stripped or stripped == _TRACEBACK_HEADER:
        return None, None, None
    if _FRAME_RE.match(line) or _CARET_LINE_RE.match(line):
        return None, None, None

    msg_match = _EXCEPTION_WITH_MSG_RE.match(stripped)
    if msg_match:
        exc_type, raw_msg = msg_match.group(1), msg_match.group(2).strip()
        if has_traceback_context or _looks_like_exception_name(exc_type):
            return exc_type, (raw_msg if raw_msg else None), stripped
        return None, None, None

    bare_match = _BARE_EXCEPTION_RE.match(stripped)
    if bare_match:
        exc_type = bare_match.group(1)
        if _looks_like_exception_name(exc_type) or has_traceback_context:
            return exc_type, None, stripped

    return None, None, None


def parse_traceback(raw_text: str) -> ParsedTraceback:
    """Parse a Python traceback string into a structured ``ParsedTraceback``.

    Handles empty, incomplete, malformed, and chained tracebacks safely without
    inventing missing fields or executing any input code.
    """
    if not isinstance(raw_text, str):
        raise TypeError("Traceback input must be a string.")

    if not raw_text.strip():
        return ParsedTraceback()

    lines = raw_text.splitlines()
    sections, is_chained = _split_chained_sections(lines)
    if not sections:
        return ParsedTraceback()

    primary_lines = sections[-1]
    has_header = any(line.strip() == _TRACEBACK_HEADER for line in primary_lines)

    frames: list[tuple[int, int, str, int, str | None]] = []
    for idx, line in enumerate(primary_lines):
        frame_match = _FRAME_RE.match(line)
        if frame_match:
            frame_indent = len(line) - len(line.lstrip())
            filename = frame_match.group(1)
            line_number = int(frame_match.group(2))
            func_raw = frame_match.group(3)
            function_name = func_raw.strip() if func_raw else None
            frames.append((idx, frame_indent, filename, line_number, function_name))

    has_context = has_header or bool(frames)

    filename: str | None = None
    line_number: int | None = None
    function_name: str | None = None
    source_line: str | None = None
    search_start_idx = 0

    if frames:
        last_idx, last_indent, filename, line_number, function_name = frames[-1]
        search_start_idx = last_idx + 1

        # Check the line immediately after the last frame for indented source code.
        if search_start_idx < len(primary_lines):
            candidate = primary_lines[search_start_idx]
            candidate_indent = len(candidate) - len(candidate.lstrip())
            if (
                candidate.strip()
                and candidate_indent > last_indent
                and not _CARET_LINE_RE.match(candidate)
                and not _FRAME_RE.match(candidate)
            ):
                source_line = candidate.strip()
                search_start_idx += 1

        # Skip Python 3.11+ caret/tilde diagnostic marker lines right below source.
        while search_start_idx < len(primary_lines) and (
            not primary_lines[search_start_idx].strip()
            or _CARET_LINE_RE.match(primary_lines[search_start_idx])
        ):
            search_start_idx += 1

    exception_type: str | None = None
    exception_message: str | None = None
    final_exception_line: str | None = None

    if frames:
        candidate_lines = primary_lines[search_start_idx:]
        for offset, line in enumerate(candidate_lines):
            exc_type, exc_msg, raw_exc = _parse_exception_line(
                line, has_traceback_context=has_context
            )
            if exc_type is not None:
                exception_type = exc_type
                exception_message = exc_msg
                # Collect any trailing multiline message lines before EOF.
                extra_parts = [
                    extra.strip()
                    for extra in candidate_lines[offset + 1 :]
                    if extra.strip() and not _CARET_LINE_RE.match(extra)
                ]
                if extra_parts:
                    combined_msg = " ".join(
                        part for part in [exc_msg, *extra_parts] if part
                    )
                    exception_message = combined_msg or None
                    final_exception_line = f"{exc_type}: {combined_msg}"
                else:
                    final_exception_line = raw_exc
                break
    else:
        for line in reversed(primary_lines):
            exc_type, exc_msg, raw_exc = _parse_exception_line(
                line, has_traceback_context=has_context
            )
            if exc_type is not None:
                exception_type = exc_type
                exception_message = exc_msg
                final_exception_line = raw_exc
                break

    return ParsedTraceback(
        exception_type=exception_type,
        exception_message=exception_message,
        filename=filename,
        line_number=line_number,
        function_name=function_name,
        source_line=source_line,
        final_exception_line=final_exception_line,
        is_chained=is_chained,
        frame_count=len(frames),
    )
