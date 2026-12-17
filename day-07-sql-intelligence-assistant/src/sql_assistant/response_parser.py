"""Strict JSON parser and validator for advisory LLM SQL explanations."""

from __future__ import annotations

import json
from typing import Any

from .exceptions import ResponseParseError, ValidationError
from .models import AIExplanation, OptimizationSuggestion

MAX_RESPONSE_BYTES = 262_144  # 256 KiB ceiling on raw LLM JSON payload

_REQUIRED_EXPLANATION_KEYS: frozenset[str] = frozenset(
    {
        "summary",
        "query_plan_explanation",
        "finding_explanations",
        "optimizations",
        "caveats",
    }
)

_REQUIRED_OPTIMIZATION_KEYS: frozenset[str] = frozenset(
    {
        "title",
        "rationale",
        "suggested_sql",
        "suggested_indexes",
        "expected_impact",
    }
)


def _reject_non_standard_json_constant(constant: str) -> Any:
    """Reject non-standard JSON constants such as NaN and Infinity."""
    raise ResponseParseError(
        f"Invalid JSON constant '{constant}' in LLM response."
    )


def _validate_exact_keys(
    mapping: dict[str, Any],
    expected_keys: frozenset[str],
    context: str,
) -> None:
    """Require exact schema keys, rejecting both missing and unexpected fields."""
    actual_keys = set(mapping.keys())
    missing = sorted(expected_keys - actual_keys)
    if missing:
        raise ValidationError(
            f"Missing required field(s) in {context}: {', '.join(missing)}."
        )
    unexpected = sorted(actual_keys - expected_keys)
    if unexpected:
        raise ValidationError(
            f"Unexpected field(s) in {context}: {', '.join(unexpected)}."
        )


def _parse_str_tuple(raw: Any, field_name: str) -> tuple[str, ...]:
    if not isinstance(raw, list):
        raise ValidationError(
            f"Field '{field_name}' must be a JSON array of strings, "
            f"got {type(raw).__name__}."
        )
    items: list[str] = []
    for index, elem in enumerate(raw):
        if not isinstance(elem, str) or not elem.strip():
            raise ValidationError(
                f"Field '{field_name}[{index}]' must be a non-empty string."
            )
        items.append(elem)
    return tuple(items)


def _parse_optimization(raw: Any, index: int) -> OptimizationSuggestion:
    context = f"optimizations[{index}]"
    if not isinstance(raw, dict):
        raise ValidationError(
            f"Entry '{context}' must be a JSON object, got {type(raw).__name__}."
        )
    _validate_exact_keys(raw, _REQUIRED_OPTIMIZATION_KEYS, context)

    suggested_indexes = _parse_str_tuple(
        raw["suggested_indexes"], f"{context}.suggested_indexes"
    )
    try:
        return OptimizationSuggestion(
            title=raw["title"],
            rationale=raw["rationale"],
            suggested_sql=raw["suggested_sql"],
            suggested_indexes=suggested_indexes,
            expected_impact=raw["expected_impact"],
            advisory_only=True,
        )
    except ValidationError as exc:
        raise ValidationError(f"Invalid {context}: {exc}") from exc


def parse_ai_explanation(
    raw_response: str,
    *,
    model_name: str,
    max_bytes: int = MAX_RESPONSE_BYTES,
) -> AIExplanation:
    """Parse and strictly validate raw LLM JSON output into AIExplanation.

    Rejects Markdown fences, malformed JSON, oversized payloads, missing or
    unexpected keys (including attempts to inject safety/execution metadata),
    and wrong types. System code exclusively controls ``model`` and
    ``ai_sql_executed=False``.
    """
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValidationError("model_name must be a non-empty string.")
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
        raise ValidationError("max_bytes must be a positive integer.")

    if not isinstance(raw_response, str):
        raise ResponseParseError(
            f"LLM response must be a string, got {type(raw_response).__name__}."
        )
    if not raw_response.strip():
        raise ResponseParseError("LLM response is empty.")

    encoded_size = len(raw_response.encode("utf-8"))
    if encoded_size > max_bytes:
        raise ResponseParseError(
            f"LLM response size ({encoded_size} bytes) exceeds maximum allowed "
            f"limit ({max_bytes} bytes)."
        )

    try:
        decoded = json.loads(
            raw_response,
            parse_constant=_reject_non_standard_json_constant,
        )
    except ResponseParseError:
        raise
    except json.JSONDecodeError as exc:
        raise ResponseParseError(
            f"Malformed JSON in LLM response (line {exc.lineno}, column {exc.colno}): "
            f"{exc.msg}"
        ) from exc

    if not isinstance(decoded, dict):
        raise ValidationError(
            f"Top-level JSON response must be an object, got {type(decoded).__name__}."
        )

    _validate_exact_keys(decoded, _REQUIRED_EXPLANATION_KEYS, "top-level response")

    finding_explanations = _parse_str_tuple(
        decoded["finding_explanations"], "finding_explanations"
    )
    caveats = _parse_str_tuple(decoded["caveats"], "caveats")

    raw_opts = decoded["optimizations"]
    if not isinstance(raw_opts, list):
        raise ValidationError(
            f"Field 'optimizations' must be a JSON array, got {type(raw_opts).__name__}."
        )
    optimizations = tuple(
        _parse_optimization(item, index) for index, item in enumerate(raw_opts)
    )

    return AIExplanation(
        summary=decoded["summary"],
        query_plan_explanation=decoded["query_plan_explanation"],
        model=model_name.strip(),
        finding_explanations=finding_explanations,
        optimizations=optimizations,
        caveats=caveats,
        ai_sql_executed=False,
    )
