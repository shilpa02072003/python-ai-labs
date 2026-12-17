"""Typed, immutable data models separating deterministic analysis from advisory AI output."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from .exceptions import ValidationError

TokenKind = Literal["WORD", "STRING", "QUOTED_IDENT", "COMMENT", "NUMBER", "SYMBOL"]
PlanOperationType = Literal[
    "SCAN",
    "SEARCH",
    "USE_TEMP_B_TREE",
    "COROUTINE",
    "COMPOUND",
    "OTHER",
]
RuleID = Literal[
    "SQL001",
    "SQL002",
    "SQL003",
    "SQL004",
    "SQL005",
    "SQL006",
    "SQL007",
    "SQL008",
]
FindingSeverity = Literal["info", "warning", "high"]
FindingCategory = Literal[
    "scan",
    "projection",
    "sorting",
    "predicate",
    "indexing",
    "subquery",
    "join",
    "compound",
]
ExpectedImpact = Literal["low", "medium", "high"]
AIStatus = Literal["success", "failed", "skipped"]

ALLOWED_TOKEN_KINDS: tuple[str, ...] = (
    "WORD",
    "STRING",
    "QUOTED_IDENT",
    "COMMENT",
    "NUMBER",
    "SYMBOL",
)
_ALLOWED_TOKEN_KIND_SET: frozenset[str] = frozenset(ALLOWED_TOKEN_KINDS)

ALLOWED_PLAN_OPERATIONS: tuple[str, ...] = (
    "SCAN",
    "SEARCH",
    "USE_TEMP_B_TREE",
    "COROUTINE",
    "COMPOUND",
    "OTHER",
)
_ALLOWED_PLAN_OPERATION_SET: frozenset[str] = frozenset(ALLOWED_PLAN_OPERATIONS)

ALLOWED_RULE_IDS: tuple[str, ...] = (
    "SQL001",
    "SQL002",
    "SQL003",
    "SQL004",
    "SQL005",
    "SQL006",
    "SQL007",
    "SQL008",
)
_ALLOWED_RULE_ID_SET: frozenset[str] = frozenset(ALLOWED_RULE_IDS)

ALLOWED_SEVERITIES: tuple[str, ...] = ("info", "warning", "high")
_ALLOWED_SEVERITY_SET: frozenset[str] = frozenset(ALLOWED_SEVERITIES)

ALLOWED_CATEGORIES: tuple[str, ...] = (
    "scan",
    "projection",
    "sorting",
    "predicate",
    "indexing",
    "subquery",
    "join",
    "compound",
)
_ALLOWED_CATEGORY_SET: frozenset[str] = frozenset(ALLOWED_CATEGORIES)

ALLOWED_IMPACTS: tuple[str, ...] = ("low", "medium", "high")
_ALLOWED_IMPACT_SET: frozenset[str] = frozenset(ALLOWED_IMPACTS)

ALLOWED_AI_STATUSES: tuple[str, ...] = ("success", "failed", "skipped")
_ALLOWED_AI_STATUS_SET: frozenset[str] = frozenset(ALLOWED_AI_STATUSES)

ALLOWED_LEADING_KEYWORDS: tuple[str, ...] = ("SELECT", "WITH", "EXPLAIN")
_ALLOWED_LEADING_KEYWORD_SET: frozenset[str] = frozenset(ALLOWED_LEADING_KEYWORDS)

EXECUTION_MODE_EXPLAIN_ONLY: Literal["EXPLAIN_QUERY_PLAN_ONLY"] = "EXPLAIN_QUERY_PLAN_ONLY"


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValidationError(
            f"Field '{field_name}' must be a string, got {type(value).__name__}."
        )
    if not value.strip():
        raise ValidationError(f"Field '{field_name}' must not be empty or whitespace.")
    return value


def _require_optional_non_empty_str(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    return _require_non_empty_str(value, field_name)


def _require_bool(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValidationError(
            f"Field '{field_name}' must be a bool, got {type(value).__name__}."
        )
    return value


def _require_non_negative_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError(
            f"Field '{field_name}' must be an int, got {type(value).__name__}."
        )
    if value < 0:
        raise ValidationError(
            f"Field '{field_name}' must be non-negative, got {value}."
        )
    return value


def _require_str_tuple(
    value: Any,
    field_name: str,
    *,
    allow_empty: bool = True,
) -> tuple[str, ...]:
    if not isinstance(value, tuple):
        raise ValidationError(
            f"Field '{field_name}' must be a tuple of strings, got {type(value).__name__}."
        )
    if not allow_empty and len(value) == 0:
        raise ValidationError(f"Field '{field_name}' must not be empty.")
    for index, item in enumerate(value):
        _require_non_empty_str(item, f"{field_name}[{index}]")
    return value


def _require_typed_tuple(
    value: Any,
    expected_type: type[Any],
    field_name: str,
) -> tuple[Any, ...]:
    if not isinstance(value, tuple):
        raise ValidationError(
            f"Field '{field_name}' must be a tuple, got {type(value).__name__}."
        )
    for index, item in enumerate(value):
        if not isinstance(item, expected_type):
            raise ValidationError(
                f"Field '{field_name}[{index}]' must be a {expected_type.__name__}, "
                f"got {type(item).__name__}."
            )
    return value


def _require_enum_str(
    value: Any,
    allowed: frozenset[str],
    field_name: str,
) -> str:
    text = _require_non_empty_str(value, field_name)
    if text not in allowed:
        allowed_display = ", ".join(sorted(allowed))
        raise ValidationError(
            f"Invalid value '{text}' for '{field_name}'. Allowed: {allowed_display}."
        )
    return text


@dataclass(frozen=True, slots=True)
class SQLToken:
    """Single lexical token produced by the lightweight SQL tokenizer."""

    kind: TokenKind
    value: str
    position: int

    def __post_init__(self) -> None:
        _require_enum_str(self.kind, _ALLOWED_TOKEN_KIND_SET, "kind")
        _require_non_empty_str(self.value, "value")
        _require_non_negative_int(self.position, "position")

    def to_dict(self) -> dict[str, Any]:
        """Serialize token into a JSON-compatible dictionary."""
        return {
            "kind": self.kind,
            "value": self.value,
            "position": self.position,
        }


@dataclass(frozen=True, slots=True)
class SQLHeuristics:
    """Static structural heuristics extracted from SQL tokens (not a full SQL AST)."""

    leading_keyword: str
    effective_statement_type: str
    candidate_tables: tuple[str, ...]
    cte_names: tuple[str, ...]
    join_count: int
    has_select_star: bool
    has_where: bool
    has_group_by: bool
    has_having: bool
    has_order_by: bool
    has_limit: bool
    has_distinct: bool
    has_subquery: bool
    has_correlated_subquery_clue: bool
    has_leading_wildcard_like: bool
    function_wrapped_where_columns: tuple[str, ...]
    heuristic_limitations: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_enum_str(
            self.leading_keyword, _ALLOWED_LEADING_KEYWORD_SET, "leading_keyword"
        )
        effective = _require_non_empty_str(
            self.effective_statement_type, "effective_statement_type"
        )
        if effective != "SELECT":
            raise ValidationError(
                f"Field 'effective_statement_type' must be 'SELECT', got '{effective}'."
            )
        _require_str_tuple(self.candidate_tables, "candidate_tables", allow_empty=True)
        _require_str_tuple(self.cte_names, "cte_names", allow_empty=True)
        _require_non_negative_int(self.join_count, "join_count")
        for flag_name in (
            "has_select_star",
            "has_where",
            "has_group_by",
            "has_having",
            "has_order_by",
            "has_limit",
            "has_distinct",
            "has_subquery",
            "has_correlated_subquery_clue",
            "has_leading_wildcard_like",
        ):
            _require_bool(getattr(self, flag_name), flag_name)
        _require_str_tuple(
            self.function_wrapped_where_columns,
            "function_wrapped_where_columns",
            allow_empty=True,
        )
        _require_str_tuple(
            self.heuristic_limitations,
            "heuristic_limitations",
            allow_empty=False,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize structural heuristics into a JSON-compatible dictionary."""
        return {
            "leading_keyword": self.leading_keyword,
            "effective_statement_type": self.effective_statement_type,
            "candidate_tables": list(self.candidate_tables),
            "cte_names": list(self.cte_names),
            "join_count": self.join_count,
            "has_select_star": self.has_select_star,
            "has_where": self.has_where,
            "has_group_by": self.has_group_by,
            "has_having": self.has_having,
            "has_order_by": self.has_order_by,
            "has_limit": self.has_limit,
            "has_distinct": self.has_distinct,
            "has_subquery": self.has_subquery,
            "has_correlated_subquery_clue": self.has_correlated_subquery_clue,
            "has_leading_wildcard_like": self.has_leading_wildcard_like,
            "function_wrapped_where_columns": list(
                self.function_wrapped_where_columns
            ),
            "heuristic_limitations": list(self.heuristic_limitations),
        }


@dataclass(frozen=True, slots=True)
class ExplainPlanNode:
    """Single node returned by SQLite EXPLAIN QUERY PLAN."""

    node_id: int
    parent_id: int
    detail: str
    operation_type: PlanOperationType
    table_name: str | None = None
    index_name: str | None = None
    is_covering_index: bool = False

    def __post_init__(self) -> None:
        _require_non_negative_int(self.node_id, "node_id")
        _require_non_negative_int(self.parent_id, "parent_id")
        _require_non_empty_str(self.detail, "detail")
        _require_enum_str(
            self.operation_type, _ALLOWED_PLAN_OPERATION_SET, "operation_type"
        )
        _require_optional_non_empty_str(self.table_name, "table_name")
        _require_optional_non_empty_str(self.index_name, "index_name")
        _require_bool(self.is_covering_index, "is_covering_index")

    def to_dict(self) -> dict[str, Any]:
        """Serialize EXPLAIN QUERY PLAN node into a JSON-compatible dictionary."""
        return {
            "node_id": self.node_id,
            "parent_id": self.parent_id,
            "detail": self.detail,
            "operation_type": self.operation_type,
            "table_name": self.table_name,
            "index_name": self.index_name,
            "is_covering_index": self.is_covering_index,
        }


@dataclass(frozen=True, slots=True)
class PerformanceFinding:
    """Deterministic performance observation with explicit evidence and limitations."""

    rule_id: RuleID
    severity: FindingSeverity
    category: FindingCategory
    title: str
    detail: str
    recommendation: str
    evidence: str
    limitations: str

    def __post_init__(self) -> None:
        _require_enum_str(self.rule_id, _ALLOWED_RULE_ID_SET, "rule_id")
        _require_enum_str(self.severity, _ALLOWED_SEVERITY_SET, "severity")
        _require_enum_str(self.category, _ALLOWED_CATEGORY_SET, "category")
        _require_non_empty_str(self.title, "title")
        _require_non_empty_str(self.detail, "detail")
        _require_non_empty_str(self.recommendation, "recommendation")
        _require_non_empty_str(self.evidence, "evidence")
        _require_non_empty_str(self.limitations, "limitations")

    def to_dict(self) -> dict[str, Any]:
        """Serialize deterministic finding into a JSON-compatible dictionary."""
        return {
            "rule_id": self.rule_id,
            "severity": self.severity,
            "category": self.category,
            "title": self.title,
            "detail": self.detail,
            "recommendation": self.recommendation,
            "evidence": self.evidence,
            "limitations": self.limitations,
        }


@dataclass(frozen=True, slots=True)
class DeterministicAnalysis:
    """Complete deterministic SQL analysis independent of any LLM output."""

    normalized_sql: str
    syntax_valid: bool
    is_safe_read_only: bool
    heuristics: SQLHeuristics
    explain_plan: tuple[ExplainPlanNode, ...] = ()
    findings: tuple[PerformanceFinding, ...] = ()
    execution_mode: Literal["EXPLAIN_QUERY_PLAN_ONLY"] = EXECUTION_MODE_EXPLAIN_ONLY

    def __post_init__(self) -> None:
        _require_non_empty_str(self.normalized_sql, "normalized_sql")
        _require_bool(self.syntax_valid, "syntax_valid")
        _require_bool(self.is_safe_read_only, "is_safe_read_only")
        if not isinstance(self.heuristics, SQLHeuristics):
            raise ValidationError(
                "Field 'heuristics' must be a SQLHeuristics instance, "
                f"got {type(self.heuristics).__name__}."
            )
        _require_typed_tuple(self.explain_plan, ExplainPlanNode, "explain_plan")
        _require_typed_tuple(self.findings, PerformanceFinding, "findings")
        if self.execution_mode != EXECUTION_MODE_EXPLAIN_ONLY:
            raise ValidationError(
                f"Field 'execution_mode' must be '{EXECUTION_MODE_EXPLAIN_ONLY}', "
                f"got {self.execution_mode!r}."
            )
        if (not self.syntax_valid or not self.is_safe_read_only) and self.explain_plan:
            raise ValidationError(
                "Field 'explain_plan' must be empty when 'syntax_valid' or "
                "'is_safe_read_only' is False."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize deterministic analysis into a JSON-compatible dictionary."""
        return {
            "normalized_sql": self.normalized_sql,
            "syntax_valid": self.syntax_valid,
            "is_safe_read_only": self.is_safe_read_only,
            "execution_mode": self.execution_mode,
            "heuristics": self.heuristics.to_dict(),
            "explain_plan": [node.to_dict() for node in self.explain_plan],
            "findings": [finding.to_dict() for finding in self.findings],
        }


@dataclass(frozen=True, slots=True)
class OptimizationSuggestion:
    """Advisory AI optimization suggestion that is never automatically executed."""

    title: str
    rationale: str
    suggested_sql: str | None = None
    suggested_indexes: tuple[str, ...] = ()
    expected_impact: ExpectedImpact = "medium"
    advisory_only: Literal[True] = True

    def __post_init__(self) -> None:
        _require_non_empty_str(self.title, "title")
        _require_non_empty_str(self.rationale, "rationale")
        _require_optional_non_empty_str(self.suggested_sql, "suggested_sql")
        _require_str_tuple(
            self.suggested_indexes, "suggested_indexes", allow_empty=True
        )
        _require_enum_str(self.expected_impact, _ALLOWED_IMPACT_SET, "expected_impact")
        advisory = _require_bool(self.advisory_only, "advisory_only")
        if advisory is not True:
            raise ValidationError(
                "System invariant violated: 'advisory_only' must always be True."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize advisory optimization suggestion into a JSON-compatible dictionary."""
        return {
            "title": self.title,
            "rationale": self.rationale,
            "suggested_sql": self.suggested_sql,
            "suggested_indexes": list(self.suggested_indexes),
            "expected_impact": self.expected_impact,
            "advisory_only": self.advisory_only,
        }


@dataclass(frozen=True, slots=True)
class AIExplanation:
    """Structured advisory explanation produced from LLM output."""

    summary: str
    query_plan_explanation: str
    model: str
    finding_explanations: tuple[str, ...] = ()
    optimizations: tuple[OptimizationSuggestion, ...] = ()
    caveats: tuple[str, ...] = ()
    ai_sql_executed: Literal[False] = False

    def __post_init__(self) -> None:
        _require_non_empty_str(self.summary, "summary")
        _require_non_empty_str(
            self.query_plan_explanation, "query_plan_explanation"
        )
        _require_str_tuple(
            self.finding_explanations, "finding_explanations", allow_empty=True
        )
        _require_typed_tuple(
            self.optimizations, OptimizationSuggestion, "optimizations"
        )
        _require_str_tuple(self.caveats, "caveats", allow_empty=True)
        _require_non_empty_str(self.model, "model")
        executed = _require_bool(self.ai_sql_executed, "ai_sql_executed")
        if executed is not False:
            raise ValidationError(
                "System invariant violated: 'ai_sql_executed' must always be False."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize advisory AI explanation into a JSON-compatible dictionary."""
        return {
            "summary": self.summary,
            "query_plan_explanation": self.query_plan_explanation,
            "finding_explanations": list(self.finding_explanations),
            "optimizations": [opt.to_dict() for opt in self.optimizations],
            "caveats": list(self.caveats),
            "model": self.model,
            "ai_sql_executed": self.ai_sql_executed,
        }


@dataclass(frozen=True, slots=True)
class SQLIntelligenceResult:
    """Top-level report combining deterministic SQL analysis with advisory AI output."""

    query: str
    deterministic: DeterministicAnalysis
    ai_explanation: AIExplanation | None = None
    ai_status: AIStatus = "success"
    ai_error: str | None = None

    def __post_init__(self) -> None:
        _require_non_empty_str(self.query, "query")
        if not isinstance(self.deterministic, DeterministicAnalysis):
            raise ValidationError(
                "Field 'deterministic' must be a DeterministicAnalysis instance, "
                f"got {type(self.deterministic).__name__}."
            )
        _require_enum_str(self.ai_status, _ALLOWED_AI_STATUS_SET, "ai_status")

        if self.ai_status == "success":
            if not isinstance(self.ai_explanation, AIExplanation):
                raise ValidationError(
                    "Field 'ai_explanation' must be an AIExplanation instance when "
                    f"ai_status='success', got {type(self.ai_explanation).__name__}."
                )
            if self.ai_error is not None:
                raise ValidationError(
                    "Field 'ai_error' must be None when ai_status='success'."
                )
        elif self.ai_status == "failed":
            if self.ai_explanation is not None:
                raise ValidationError(
                    "Field 'ai_explanation' must be None when ai_status='failed'."
                )
            _require_non_empty_str(self.ai_error, "ai_error")
        else:  # ai_status == "skipped"
            if self.ai_explanation is not None:
                raise ValidationError(
                    "Field 'ai_explanation' must be None when ai_status='skipped'."
                )
            if self.ai_error is not None:
                raise ValidationError(
                    "Field 'ai_error' must be None when ai_status='skipped'."
                )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the complete SQL intelligence report into a JSON-compatible dict."""
        return {
            "query": self.query,
            "deterministic": self.deterministic.to_dict(),
            "ai_status": self.ai_status,
            "ai_error": self.ai_error,
            "ai_explanation": (
                self.ai_explanation.to_dict()
                if self.ai_explanation is not None
                else None
            ),
        }
