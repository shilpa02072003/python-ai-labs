"""Terminal and JSON formatting utilities for SQLIntelligenceResult."""

from __future__ import annotations

import json

from .exceptions import ValidationError
from .models import SQLIntelligenceResult


def format_json_report(result: SQLIntelligenceResult, *, indent: int = 2) -> str:
    """Serialize SQLIntelligenceResult into deterministic, JSON-compliant text."""
    if not isinstance(result, SQLIntelligenceResult):
        raise ValidationError(
            "result must be a SQLIntelligenceResult instance, "
            f"got {type(result).__name__}."
        )
    if isinstance(indent, bool) or not isinstance(indent, int) or indent < 0:
        raise ValidationError("indent must be a non-negative integer.")
    return json.dumps(result.to_dict(), indent=indent, allow_nan=False)


def format_terminal_report(result: SQLIntelligenceResult) -> str:
    """Format SQLIntelligenceResult into a clear, readable terminal report."""
    if not isinstance(result, SQLIntelligenceResult):
        raise ValidationError(
            "result must be a SQLIntelligenceResult instance, "
            f"got {type(result).__name__}."
        )

    det = result.deterministic
    heur = det.heuristics

    lines: list[str] = [
        "====================================================================",
        "SQL Intelligence Assistant Report",
        "====================================================================",
        f"Execution Mode  : {det.execution_mode}",
        f"Syntax Valid    : {det.syntax_valid}",
        f"Read-Only Safe  : {det.is_safe_read_only}",
        "",
        "Original SQL:",
        f"  {result.query.strip()}",
        "",
        "Normalized SQL:",
        f"  {det.normalized_sql}",
        "",
        "SQL Heuristics (Static):",
        "--------------------------------------------------------------------",
        f"  Leading Keyword   : {heur.leading_keyword}",
        f"  Candidate Tables  : {', '.join(heur.candidate_tables) if heur.candidate_tables else '(none)'}",
        f"  CTE Names         : {', '.join(heur.cte_names) if heur.cte_names else '(none)'}",
        f"  Join Count        : {heur.join_count}",
        (
            "  Clauses           : "
            f"SELECT*={heur.has_select_star}, WHERE={heur.has_where}, "
            f"GROUP_BY={heur.has_group_by}, HAVING={heur.has_having}, "
            f"ORDER_BY={heur.has_order_by}, LIMIT={heur.has_limit}, "
            f"DISTINCT={heur.has_distinct}"
        ),
        (
            "  Predicate Clues   : "
            f"subquery={heur.has_subquery}, "
            f"correlated_clue={heur.has_correlated_subquery_clue}, "
            f"leading_wildcard_like={heur.has_leading_wildcard_like}, "
            f"wrapped_where_cols={', '.join(heur.function_wrapped_where_columns) if heur.function_wrapped_where_columns else '(none)'}"
        ),
        "  Heuristic Limits  :",
    ]
    for limit in heur.heuristic_limitations:
        lines.append(f"    - {limit}")

    lines.extend(
        [
            "",
            "SQLite EXPLAIN QUERY PLAN:",
            "--------------------------------------------------------------------",
        ]
    )
    if det.explain_plan:
        for node in det.explain_plan:
            meta_parts: list[str] = [f"op={node.operation_type}"]
            if node.table_name is not None:
                meta_parts.append(f"table={node.table_name}")
            if node.index_name is not None:
                meta_parts.append(f"index={node.index_name}")
            if node.is_covering_index:
                meta_parts.append("covering=True")
            meta = ", ".join(meta_parts)
            lines.append(
                f"  - [{node.node_id} -> parent={node.parent_id}] ({meta}) {node.detail}"
            )
    else:
        lines.append("  (no query plan nodes)")

    lines.extend(
        [
            "",
            f"Deterministic Findings ({len(det.findings)}):",
            "--------------------------------------------------------------------",
        ]
    )
    if det.findings:
        for finding in det.findings:
            lines.extend(
                [
                    f"  [{finding.rule_id}] ({finding.severity.upper()} | {finding.category}) {finding.title}",
                    f"    Detail         : {finding.detail}",
                    f"    Evidence       : {finding.evidence}",
                    f"    Recommendation : {finding.recommendation}",
                    f"    Limitations    : {finding.limitations}",
                ]
            )
    else:
        lines.append("  No deterministic findings reported.")

    lines.extend(
        [
            "",
            "Advisory AI Explanation:",
            "--------------------------------------------------------------------",
            f"  AI Status       : {result.ai_status}",
        ]
    )

    if result.ai_status == "success" and result.ai_explanation is not None:
        ai = result.ai_explanation
        lines.extend(
            [
                f"  Model           : {ai.model}",
                f"  AI SQL Executed : {ai.ai_sql_executed} (advisory only; never executed)",
                "",
                "  Summary:",
                f"    {ai.summary}",
                "",
                "  Query Plan Explanation:",
                f"    {ai.query_plan_explanation}",
            ]
        )
        if ai.finding_explanations:
            lines.append("")
            lines.append("  Finding Explanations:")
            for item in ai.finding_explanations:
                lines.append(f"    - {item}")

        lines.append("")
        lines.append(f"  Advisory Optimizations ({len(ai.optimizations)}):")
        if ai.optimizations:
            for opt in ai.optimizations:
                lines.extend(
                    [
                        f"    * [ADVISORY ONLY - NOT EXECUTED] {opt.title} (impact={opt.expected_impact})",
                        f"      Rationale        : {opt.rationale}",
                        f"      Suggested SQL    : {opt.suggested_sql if opt.suggested_sql is not None else '(none)'}",
                        (
                            "      Suggested Indexes: "
                            f"{'; '.join(opt.suggested_indexes) if opt.suggested_indexes else '(none)'}"
                        ),
                    ]
                )
        else:
            lines.append("    (none)")

        if ai.caveats:
            lines.append("")
            lines.append("  Caveats:")
            for caveat in ai.caveats:
                lines.append(f"    - {caveat}")
    elif result.ai_status == "failed":
        lines.extend(
            [
                f"  AI Error        : {result.ai_error}",
                "  Note            : Deterministic analysis above remains valid; AI explanation failed.",
            ]
        )
    else:
        lines.append(
            "  Note            : AI explanation skipped (--no-ai / include_ai=False)."
        )

    lines.append("====================================================================")
    return "\n".join(lines)
