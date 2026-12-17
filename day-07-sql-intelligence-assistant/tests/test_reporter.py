"""Offline unit tests for terminal and JSON report formatting."""

from __future__ import annotations

import json

import pytest

from sql_assistant import (
    AIExplanation,
    DeterministicAnalysis,
    ExplainPlanNode,
    OptimizationSuggestion,
    PerformanceFinding,
    SQLHeuristics,
    SQLIntelligenceResult,
    ValidationError,
    format_json_report,
    format_terminal_report,
)


def _sample_heuristics() -> SQLHeuristics:
    return SQLHeuristics(
        leading_keyword="SELECT",
        effective_statement_type="SELECT",
        candidate_tables=("orders",),
        cte_names=(),
        join_count=0,
        has_select_star=True,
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
        heuristic_limitations=("Static heuristics only; not a full SQL AST.",),
    )


def _sample_deterministic(*, with_findings: bool = True) -> DeterministicAnalysis:
    findings = (
        (
            PerformanceFinding(
                rule_id="SQL001",
                severity="warning",
                category="scan",
                title="Potential full table scan observed",
                detail="SQLite plans a full scan of table or alias 'orders'.",
                recommendation="Review filter predicates.",
                evidence="EXPLAIN QUERY PLAN node 2 (parent=0): SCAN orders",
                limitations="EXPLAIN QUERY PLAN does not report row counts.",
            ),
        )
        if with_findings
        else ()
    )
    return DeterministicAnalysis(
        normalized_sql="SELECT * FROM orders ORDER BY id",
        syntax_valid=True,
        is_safe_read_only=True,
        heuristics=_sample_heuristics(),
        explain_plan=(
            ExplainPlanNode(
                node_id=2,
                parent_id=0,
                detail="SCAN orders",
                operation_type="SCAN",
                table_name="orders",
            ),
        ),
        findings=findings,
    )


def _sample_ai() -> AIExplanation:
    return AIExplanation(
        summary="The query performs a full scan on orders.",
        query_plan_explanation="Node 2 executes SCAN orders.",
        model="mock-llm",
        finding_explanations=("SQL001 indicates a full scan on orders.",),
        optimizations=(
            OptimizationSuggestion(
                title="Consider narrow projection",
                rationale="Selecting explicit columns avoids unused data transfer.",
                suggested_sql="SELECT id, total FROM orders ORDER BY id",
                suggested_indexes=("CREATE INDEX idx_orders_id ON orders(id);",),
                expected_impact="low",
            ),
        ),
        caveats=("Row counts and execution durations are unknown.",),
    )


def test_format_terminal_and_json_reports_for_ai_success() -> None:
    result = SQLIntelligenceResult(
        query="  SELECT * FROM orders ORDER BY id;  ",
        deterministic=_sample_deterministic(with_findings=True),
        ai_explanation=_sample_ai(),
        ai_status="success",
        ai_error=None,
    )

    terminal = format_terminal_report(result)
    assert "Execution Mode  : EXPLAIN_QUERY_PLAN_ONLY" in terminal
    assert "Original SQL:" in terminal
    assert "SELECT * FROM orders ORDER BY id;" in terminal
    assert "[SQL001] (WARNING | scan)" in terminal
    assert "EXPLAIN QUERY PLAN node 2 (parent=0): SCAN orders" in terminal
    assert "EXPLAIN QUERY PLAN does not report row counts." in terminal
    assert "AI Status       : success" in terminal
    assert "AI SQL Executed : False (advisory only; never executed)" in terminal
    assert "[ADVISORY ONLY - NOT EXECUTED]" in terminal
    assert "CREATE INDEX idx_orders_id ON orders(id);" in terminal

    json_text = format_json_report(result)
    parsed = json.loads(json_text)
    assert parsed == result.to_dict()
    assert parsed["ai_status"] == "success"
    assert parsed["ai_explanation"]["ai_sql_executed"] is False


def test_format_reports_handle_ai_failed_and_skipped_and_empty_findings() -> None:
    det_empty = _sample_deterministic(with_findings=False)

    failed_res = SQLIntelligenceResult(
        query="SELECT * FROM orders",
        deterministic=det_empty,
        ai_explanation=None,
        ai_status="failed",
        ai_error="ProviderConnectionError: Ollama unreachable",
    )
    failed_terminal = format_terminal_report(failed_res)
    assert "No deterministic findings reported." in failed_terminal
    assert "AI Status       : failed" in failed_terminal
    assert "ProviderConnectionError: Ollama unreachable" in failed_terminal
    assert "Advisory Optimizations" not in failed_terminal
    assert json.loads(format_json_report(failed_res))["ai_explanation"] is None

    skipped_res = SQLIntelligenceResult(
        query="SELECT * FROM orders",
        deterministic=det_empty,
        ai_explanation=None,
        ai_status="skipped",
        ai_error=None,
    )
    skipped_terminal = format_terminal_report(skipped_res)
    assert "AI Status       : skipped" in skipped_terminal
    assert "--no-ai" in skipped_terminal
    assert json.loads(format_json_report(skipped_res))["ai_status"] == "skipped"


def test_reporter_validates_inputs() -> None:
    with pytest.raises(ValidationError):
        format_terminal_report("not-a-result")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        format_json_report("not-a-result")  # type: ignore[arg-type]

    res = SQLIntelligenceResult(
        query="SELECT 1",
        deterministic=_sample_deterministic(with_findings=False),
        ai_status="skipped",
    )
    with pytest.raises(ValidationError):
        format_json_report(res, indent=-1)
    with pytest.raises(ValidationError):
        format_json_report(res, indent=True)  # type: ignore[arg-type]
