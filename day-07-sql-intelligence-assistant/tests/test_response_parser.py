"""Offline unit tests for strict JSON response parsing and safety metadata protection."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

import pytest

from sql_assistant import (
    DEFAULT_MOCK_RESPONSE_PAYLOAD,
    AIExplanation,
    DeterministicAnalysis,
    ExplainPlanNode,
    OptimizationSuggestion,
    PerformanceFinding,
    ResponseParseError,
    SQLHeuristics,
    SQLIntelligenceResult,
    ValidationError,
    parse_ai_explanation,
)


def _valid_payload() -> dict[str, Any]:
    return {
        "summary": "The query performs a full scan on orders and sorts via temporary B-tree.",
        "query_plan_explanation": "Node 2 scans orders; node 5 sorts intermediate rows.",
        "finding_explanations": [
            "SQL001 reflects SCAN orders reported in node 2.",
            "SQL002 reflects USE TEMP B-TREE FOR ORDER BY reported in node 5.",
        ],
        "optimizations": [
            {
                "title": "Consider an index on orders(created_at)",
                "rationale": "If queries filter or sort selectively by created_at on large tables, an index may reduce scanned rows.",
                "suggested_sql": "SELECT id, total FROM orders ORDER BY created_at LIMIT 50",
                "suggested_indexes": [
                    "CREATE INDEX idx_orders_created_at ON orders(created_at);"
                ],
                "expected_impact": "medium",
            }
        ],
        "caveats": [
            "EXPLAIN QUERY PLAN does not show row counts or runtime timings.",
            "Suggested SQL and indexes are advisory and were not executed.",
        ],
    }


def test_parse_valid_ai_explanation_and_default_mock_payload() -> None:
    parsed = parse_ai_explanation(
        json.dumps(_valid_payload()),
        model_name="qwen2.5-coder:7b",
    )
    assert isinstance(parsed, AIExplanation)
    assert parsed.model == "qwen2.5-coder:7b"
    assert parsed.ai_sql_executed is False
    assert len(parsed.optimizations) == 1
    opt = parsed.optimizations[0]
    assert isinstance(opt, OptimizationSuggestion)
    assert opt.advisory_only is True
    assert opt.suggested_sql == "SELECT id, total FROM orders ORDER BY created_at LIMIT 50"
    assert opt.suggested_indexes == (
        "CREATE INDEX idx_orders_created_at ON orders(created_at);",
    )

    mock_parsed = parse_ai_explanation(
        json.dumps(DEFAULT_MOCK_RESPONSE_PAYLOAD),
        model_name="mock-llm",
    )
    assert mock_parsed.ai_sql_executed is False
    assert mock_parsed.model == "mock-llm"


@pytest.mark.parametrize(
    "bad_raw",
    [
        "",
        "   \n\t ",
        "not json at all",
        '```json\n{"summary": "x"}\n```',
        '{"summary": "x", "num": NaN}',
        '{"summary": "x", "num": Infinity}',
        '{"summary": "x", "num": -Infinity}',
    ],
)
def test_parse_rejects_empty_malformed_fenced_and_nonstandard_json(
    bad_raw: str,
) -> None:
    with pytest.raises(ResponseParseError):
        parse_ai_explanation(bad_raw, model_name="qwen2.5-coder:7b")


def test_parse_rejects_non_string_and_oversized_responses() -> None:
    with pytest.raises(ResponseParseError):
        parse_ai_explanation({"summary": "x"}, model_name="qwen2.5-coder:7b")  # type: ignore[arg-type]

    payload = json.dumps(_valid_payload())
    with pytest.raises(ResponseParseError, match="maximum allowed limit"):
        parse_ai_explanation(payload, model_name="qwen2.5-coder:7b", max_bytes=32)


@pytest.mark.parametrize("bad_top_level", ["[]", '"string"', "123", "null"])
def test_parse_rejects_non_object_top_level_json(bad_top_level: str) -> None:
    with pytest.raises(ValidationError):
        parse_ai_explanation(bad_top_level, model_name="qwen2.5-coder:7b")


def test_parse_rejects_missing_required_fields_and_invalid_types() -> None:
    for missing_key in (
        "summary",
        "query_plan_explanation",
        "finding_explanations",
        "optimizations",
        "caveats",
    ):
        payload = _valid_payload()
        del payload[missing_key]
        with pytest.raises(ValidationError, match="Missing required"):
            parse_ai_explanation(json.dumps(payload), model_name="qwen2.5-coder:7b")

    bad_type_payload = _valid_payload()
    bad_type_payload["finding_explanations"] = "not-a-list"
    with pytest.raises(ValidationError):
        parse_ai_explanation(json.dumps(bad_type_payload), model_name="qwen2.5-coder:7b")

    bad_opt_payload = _valid_payload()
    bad_opt_payload["optimizations"] = [{"title": "Only title"}]
    with pytest.raises(ValidationError, match="Missing required"):
        parse_ai_explanation(json.dumps(bad_opt_payload), model_name="qwen2.5-coder:7b")

    bad_impact_payload = _valid_payload()
    bad_impact_payload["optimizations"][0]["expected_impact"] = "guaranteed"
    with pytest.raises(ValidationError):
        parse_ai_explanation(json.dumps(bad_impact_payload), model_name="qwen2.5-coder:7b")


@pytest.mark.parametrize(
    "injected_key_and_value",
    [
        ("extra_field", "unexpected"),
        ("ai_sql_executed", True),
        ("is_safe_read_only", False),
        ("syntax_valid", False),
        ("execution_mode", "EXECUTED"),
        ("deterministic", {"findings": []}),
        ("findings", []),
        ("model", "spoofed-model"),
    ],
)
def test_parse_rejects_unexpected_fields_and_safety_override_attempts(
    injected_key_and_value: tuple[str, Any],
) -> None:
    key, value = injected_key_and_value
    payload = _valid_payload()
    payload[key] = value
    with pytest.raises(ValidationError, match="Unexpected field"):
        parse_ai_explanation(json.dumps(payload), model_name="qwen2.5-coder:7b")


@pytest.mark.parametrize(
    ("opt_key", "opt_value"),
    [
        ("advisory_only", False),
        ("extra_opt_key", 123),
    ],
)
def test_parse_rejects_unexpected_optimization_fields_and_advisory_override(
    opt_key: str,
    opt_value: Any,
) -> None:
    payload = _valid_payload()
    payload["optimizations"][0][opt_key] = opt_value
    with pytest.raises(ValidationError, match="Unexpected field"):
        parse_ai_explanation(json.dumps(payload), model_name="qwen2.5-coder:7b")


def test_deterministic_findings_preserved_and_ai_sql_never_executed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Even if LLM proposes destructive SQL or index DDL, parsing must never touch sqlite3.
    def forbid_sqlite(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("sqlite3.connect must never be called by LLM parser")

    monkeypatch.setattr(sqlite3, "connect", forbid_sqlite)

    payload = _valid_payload()
    payload["optimizations"][0]["suggested_sql"] = "DROP TABLE orders;"
    payload["optimizations"][0]["suggested_indexes"] = [
        "CREATE INDEX idx_orders_id ON orders(id);"
    ]
    ai_explanation = parse_ai_explanation(
        json.dumps(payload),
        model_name="qwen2.5-coder:7b",
    )

    heuristics = SQLHeuristics(
        leading_keyword="SELECT",
        effective_statement_type="SELECT",
        candidate_tables=("orders",),
        cte_names=(),
        join_count=0,
        has_select_star=False,
        has_where=False,
        has_group_by=False,
        has_having=False,
        has_order_by=True,
        has_limit=False,
        has_distinct=False,
        has_subquery=False,
        has_correlated_subquery_clue=False,
        has_leading_wildcard_like=False,
        function_wrapped_where_columns=(),
        heuristic_limitations=("Heuristic only.",),
    )
    finding = PerformanceFinding(
        rule_id="SQL001",
        severity="warning",
        category="scan",
        title="Potential full table scan observed",
        detail="Full scan on orders.",
        recommendation="Review predicates.",
        evidence="EXPLAIN QUERY PLAN node 2 (parent=0): SCAN orders",
        limitations="Row counts unknown.",
    )
    deterministic = DeterministicAnalysis(
        normalized_sql="SELECT id, total FROM orders ORDER BY total",
        syntax_valid=True,
        is_safe_read_only=True,
        heuristics=heuristics,
        explain_plan=(
            ExplainPlanNode(
                node_id=2,
                parent_id=0,
                detail="SCAN orders",
                operation_type="SCAN",
                table_name="orders",
            ),
        ),
        findings=(finding,),
    )
    result = SQLIntelligenceResult(
        query="SELECT id, total FROM orders ORDER BY total",
        deterministic=deterministic,
        ai_explanation=ai_explanation,
    )

    assert result.deterministic.findings == (finding,)
    assert result.deterministic.is_safe_read_only is True
    assert result.ai_explanation.ai_sql_executed is False
    assert result.ai_explanation.optimizations[0].advisory_only is True
