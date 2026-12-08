"""Response format detection, recursive JSON inspection, and field validation."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any, Sequence

from .api_client import APIResponse

TEXT_MEDIA_TYPES: frozenset[str] = frozenset(
    {
        "application/xml",
        "application/xhtml+xml",
        "application/javascript",
        "application/x-www-form-urlencoded",
    }
)


@dataclass(frozen=True)
class JSONStructureAnalysis:
    """Recursive structural breakdown of a parsed JSON payload."""

    root_type: str
    max_depth: int
    unique_paths: int
    field_names: list[str]
    nested_objects: list[str]
    arrays: list[str]
    type_counts: dict[str, int]
    fields: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class FieldValidationResult:
    """Result of checking expected field names or dot-paths against a JSON payload."""

    expected: list[str]
    present: list[str]
    missing: list[str]
    all_present: bool
    reason: str | None = None


@dataclass(frozen=True)
class AnalysisResult:
    """Complete analysis output for a single API response."""

    detected_format: str
    is_valid_json: bool | None
    json_error: str | None
    json_structure: JSONStructureAnalysis | None
    text_summary: dict[str, Any] | None
    other_summary: dict[str, Any] | None
    field_validation: FieldValidationResult | None


@dataclass
class _TraversalState:
    """Mutable accumulator used during recursive JSON traversal."""

    max_depth: int = 0
    field_names: set[str] = field(default_factory=set)
    nested_objects: set[str] = field(default_factory=set)
    arrays: set[str] = field(default_factory=set)
    type_counts: dict[str, int] = field(default_factory=dict)
    fields: dict[str, dict[str, Any]] = field(default_factory=dict)


def detect_response_format(content_type: str, body_text: str = "") -> str:
    """Classify an HTTP response into 'json', 'text', or 'other'.

    Uses the Content-Type media type first and falls back to inspecting the
    payload only when Content-Type is absent.
    """
    media_type = content_type.split(";", 1)[0].strip().lower()

    if media_type in {"application/json", "text/json"} or media_type.endswith("+json"):
        return "json"

    if media_type.startswith("text/") or media_type in TEXT_MEDIA_TYPES:
        return "text"

    if not media_type:
        stripped = body_text.strip()
        if stripped.startswith(("{", "[")):
            try:
                json.loads(stripped)
                return "json"
            except json.JSONDecodeError:
                return "text"
        if stripped:
            return "text"

    return "other"


def infer_json_type(value: Any) -> str:
    """Return the JSON-oriented type name for a Python value.

    Checks bool before int because bool is a subclass of int in Python.
    """
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "string"
    if isinstance(value, dict):
        return "object"
    if isinstance(value, list):
        return "array"
    return type(value).__name__


def _record_field_observation(
    state: _TraversalState,
    path: str,
    node_type: str,
    depth: int,
    array_length: int | None = None,
) -> None:
    """Record type, depth, and optional array length for a field path."""
    entry = state.fields.get(path)
    if entry is None:
        entry = {
            "types": [node_type],
            "depth": depth,
            "occurrences": 1,
        }
        if array_length is not None:
            entry["array_lengths"] = [array_length]
        state.fields[path] = entry
        return

    entry["occurrences"] += 1
    if node_type not in entry["types"]:
        entry["types"].append(node_type)
    if array_length is not None:
        lengths = entry.setdefault("array_lengths", [])
        lengths.append(array_length)


def _walk_json(node: Any, path: str, depth: int, state: _TraversalState) -> None:
    """Recursively traverse a decoded JSON value to map fields, objects, and arrays."""
    node_type = infer_json_type(node)
    state.max_depth = max(state.max_depth, depth)
    state.type_counts[node_type] = state.type_counts.get(node_type, 0) + 1

    if path:
        array_length = len(node) if isinstance(node, list) else None
        _record_field_observation(state, path, node_type, depth, array_length)

    if isinstance(node, dict):
        if path:
            state.nested_objects.add(path)
        for key, child in node.items():
            key_str = str(key)
            state.field_names.add(key_str)
            child_path = f"{path}.{key_str}" if path else key_str
            _walk_json(child, child_path, depth + 1, state)
    elif isinstance(node, list):
        array_label = path if path else "<root>"
        state.arrays.add(array_label)
        element_path = f"{path}[]" if path else "[]"
        for item in node:
            _walk_json(item, element_path, depth + 1, state)


def analyze_json_structure(data: Any) -> JSONStructureAnalysis:
    """Analyze a decoded JSON Python structure recursively."""
    state = _TraversalState()
    _walk_json(data, path="", depth=0, state=state)

    return JSONStructureAnalysis(
        root_type=infer_json_type(data),
        max_depth=state.max_depth,
        unique_paths=len(state.fields),
        field_names=sorted(state.field_names),
        nested_objects=sorted(state.nested_objects),
        arrays=sorted(state.arrays),
        type_counts=dict(sorted(state.type_counts.items())),
        fields=dict(sorted(state.fields.items())),
    )


def validate_expected_fields(
    analysis: JSONStructureAnalysis | None,
    expected_fields: Sequence[str],
    is_valid_json: bool,
) -> FieldValidationResult:
    """Validate whether expected field names or dot-paths exist in the JSON structure."""
    cleaned_expected: list[str] = []
    seen: set[str] = set()
    for item in expected_fields:
        candidate = item.strip()
        if candidate and candidate not in seen:
            seen.add(candidate)
            cleaned_expected.append(candidate)

    if not is_valid_json or analysis is None:
        return FieldValidationResult(
            expected=cleaned_expected,
            present=[],
            missing=list(cleaned_expected),
            all_present=False,
            reason="Expected-field validation requires a valid JSON response.",
        )

    present: list[str] = []
    missing: list[str] = []
    field_name_set = set(analysis.field_names)

    for target in cleaned_expected:
        if "." in target or "[]" in target:
            found = target in analysis.fields
        else:
            found = target in field_name_set or target in analysis.fields

        if found:
            present.append(target)
        else:
            missing.append(target)

    return FieldValidationResult(
        expected=cleaned_expected,
        present=present,
        missing=missing,
        all_present=len(missing) == 0,
    )


def _summarize_text_payload(body_text: str) -> dict[str, Any]:
    """Build passive summary metrics for non-JSON text payloads."""
    lines = body_text.splitlines() if body_text else []
    preview_limit = 200
    preview = body_text[:preview_limit]
    if len(body_text) > preview_limit:
        preview += "..."

    return {
        "char_count": len(body_text),
        "line_count": len(lines),
        "preview": preview,
    }


def analyze_response(
    api_response: APIResponse,
    expected_fields: Sequence[str] | None = None,
) -> AnalysisResult:
    """Detect the response format, analyze payload structure, and validate fields."""
    detected_format = detect_response_format(
        api_response.content_type,
        api_response.body_text,
    )

    is_valid_json: bool | None = None
    json_error: str | None = None
    json_structure: JSONStructureAnalysis | None = None
    text_summary: dict[str, Any] | None = None
    other_summary: dict[str, Any] | None = None

    if detected_format == "json":
        try:
            parsed = json.loads(api_response.body_text)
        except json.JSONDecodeError as exc:
            is_valid_json = False
            json_error = (
                f"Invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}"
            )
        else:
            is_valid_json = True
            json_structure = analyze_json_structure(parsed)
    elif detected_format == "text":
        text_summary = _summarize_text_payload(api_response.body_text)
    else:
        other_summary = {
            "content_type": api_response.content_type or "unknown",
            "content_length_bytes": api_response.content_length_bytes,
        }

    validation_result: FieldValidationResult | None = None
    if expected_fields:
        cleaned = [f.strip() for f in expected_fields if f and f.strip()]
        if cleaned:
            validation_result = validate_expected_fields(
                json_structure,
                cleaned,
                bool(is_valid_json),
            )

    return AnalysisResult(
        detected_format=detected_format,
        is_valid_json=is_valid_json,
        json_error=json_error,
        json_structure=json_structure,
        text_summary=text_summary,
        other_summary=other_summary,
        field_validation=validation_result,
    )
