"""Unit tests for Phase 1 exceptions, configuration, and data models."""

from __future__ import annotations

import json
import math
from dataclasses import FrozenInstanceError, replace

import pytest

from sql_assistant import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_PROVIDER,
    DEFAULT_TIMEOUT_SECONDS,
    EXECUTION_MODE_EXPLAIN_ONLY,
    AIExplanation,
    ConfigurationError,
    DeterministicAnalysis,
    ExplainPlanNode,
    InvalidSQLError,
    OptimizationSuggestion,
    PerformanceFinding,
    ProviderConfigurationError,
    ProviderConnectionError,
    ProviderError,
    ProviderHTTPError,
    ProviderResponseError,
    ProviderTimeoutError,
    ResponseParseError,
    SQLAssistantConfig,
    SQLAssistantError,
    SQLHeuristics,
    SQLIntelligenceResult,
    SQLToken,
    SQLiteInspectionError,
    UnsafeSQLError,
    ValidationError,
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
        has_order_by=False,
        has_limit=False,
        has_distinct=False,
        has_subquery=False,
        has_correlated_subquery_clue=False,
        has_leading_wildcard_like=False,
        function_wrapped_where_columns=(),
        heuristic_limitations=(
            "Lightweight lexical heuristics do not build a full SQL AST.",
        ),
    )


def _sample_plan_node() -> ExplainPlanNode:
    return ExplainPlanNode(
        node_id=2,
        parent_id=0,
        detail="SCAN orders",
        operation_type="SCAN",
        table_name="orders",
        index_name=None,
        is_covering_index=False,
    )


def _sample_finding() -> PerformanceFinding:
    return PerformanceFinding(
        rule_id="SQL001",
        severity="warning",
        category="scan",
        title="Full table scan observed in query plan",
        detail="SQLite reports a full scan on 'orders'.",
        recommendation="Consider an index if the table grows large and queries are selective.",
        evidence="EXPLAIN QUERY PLAN node 2: SCAN orders",
        limitations="EXPLAIN QUERY PLAN does not reflect row counts; small tables may favor scans.",
    )


def _sample_deterministic() -> DeterministicAnalysis:
    return DeterministicAnalysis(
        normalized_sql="SELECT * FROM orders",
        syntax_valid=True,
        is_safe_read_only=True,
        heuristics=_sample_heuristics(),
        explain_plan=(_sample_plan_node(),),
        findings=(_sample_finding(),),
    )


def _sample_suggestion() -> OptimizationSuggestion:
    return OptimizationSuggestion(
        title="Specify required columns",
        rationale="Replacing SELECT * reduces unnecessary column reads.",
        suggested_sql="SELECT id, total FROM orders",
        suggested_indexes=("CREATE INDEX idx_orders_created_at ON orders(created_at);",),
        expected_impact="low",
    )


def _sample_ai_explanation() -> AIExplanation:
    return AIExplanation(
        summary="The query scans the entire orders table and selects all columns.",
        query_plan_explanation="Node 2 executes SCAN orders without an index.",
        finding_explanations=("SQL001 indicates a full table scan on orders.",),
        optimizations=(_sample_suggestion(),),
        caveats=("Suggested SQL and indexes are advisory and have not been executed.",),
        model="qwen2.5-coder:7b",
    )


def test_exception_hierarchy_and_http_error_attributes() -> None:
    for exc_cls in (
        ConfigurationError,
        InvalidSQLError,
        UnsafeSQLError,
        SQLiteInspectionError,
        ProviderError,
        ProviderConfigurationError,
        ProviderConnectionError,
        ProviderTimeoutError,
        ProviderHTTPError,
        ProviderResponseError,
        ResponseParseError,
        ValidationError,
    ):
        assert issubclass(exc_cls, SQLAssistantError)

    for provider_exc_cls in (
        ProviderConfigurationError,
        ProviderConnectionError,
        ProviderTimeoutError,
        ProviderHTTPError,
        ProviderResponseError,
    ):
        assert issubclass(provider_exc_cls, ProviderError)

    err = ProviderHTTPError("Not found", status_code=404, response_body='{"error":"missing"}')
    assert isinstance(err, SQLAssistantError)
    assert err.status_code == 404
    assert err.response_body == '{"error":"missing"}'


def test_config_defaults_and_env_overrides() -> None:
    cfg = SQLAssistantConfig.from_env(env={})
    assert cfg.provider == DEFAULT_PROVIDER
    assert cfg.model == DEFAULT_OLLAMA_MODEL
    assert cfg.ollama_base_url == DEFAULT_OLLAMA_BASE_URL
    assert cfg.timeout_seconds == DEFAULT_TIMEOUT_SECONDS

    custom = SQLAssistantConfig.from_env(
        env={
            "SQL_ASSISTANT_LLM_PROVIDER": " OLLAMA ",
            "SQL_ASSISTANT_LLM_MODEL": " qwen2.5-coder:7b ",
            "SQL_ASSISTANT_OLLAMA_BASE_URL": "http://127.0.0.1:11434/",
            "SQL_ASSISTANT_TIMEOUT_SECONDS": "30",
        }
    )
    assert custom.provider == "ollama"
    assert custom.model == "qwen2.5-coder:7b"
    assert custom.ollama_base_url == "http://127.0.0.1:11434"
    assert custom.timeout_seconds == 30.0
    assert isinstance(custom.timeout_seconds, float)


def test_config_override_arguments_take_precedence() -> None:
    cfg = SQLAssistantConfig.from_env(
        env={"SQL_ASSISTANT_LLM_PROVIDER": "ollama"},
        provider="mock",
        timeout_seconds=12,
    )
    assert cfg.provider == "mock"
    assert cfg.timeout_seconds == 12.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"provider": "openai"},
        {"provider": "   "},
        {"model": ""},
        {"ollama_base_url": "ftp://localhost:11434"},
        {"ollama_base_url": "http://"},
        {"ollama_base_url": "http://local host:11434"},
        {"ollama_base_url": "http://localhost:11434 /api"},
        {"timeout_seconds": 0},
        {"timeout_seconds": -1.5},
        {"timeout_seconds": True},
        {"timeout_seconds": False},
        {"timeout_seconds": math.nan},
        {"timeout_seconds": math.inf},
        {"timeout_seconds": -math.inf},
    ],
)
def test_config_rejects_invalid_values(kwargs: dict[str, object]) -> None:
    with pytest.raises(ConfigurationError):
        SQLAssistantConfig(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_timeout",
    ["", "   ", "abc", "nan", "inf", "-inf", "1e309", "0", "-10"],
)
def test_config_from_env_rejects_invalid_timeout_strings(bad_timeout: str) -> None:
    with pytest.raises(ConfigurationError):
        SQLAssistantConfig.from_env(
            env={"SQL_ASSISTANT_TIMEOUT_SECONDS": bad_timeout}
        )


@pytest.mark.parametrize(
    "bad_env",
    [
        {"SQL_ASSISTANT_TIMEOUT_SECONDS": 30},
        {"SQL_ASSISTANT_TIMEOUT_SECONDS": True},
        {"SQL_ASSISTANT_TIMEOUT_SECONDS": None},
        {"SQL_ASSISTANT_LLM_PROVIDER": ""},
        {"SQL_ASSISTANT_LLM_PROVIDER": 123},
        {"SQL_ASSISTANT_LLM_MODEL": "   "},
        {"SQL_ASSISTANT_LLM_MODEL": None},
        {"SQL_ASSISTANT_OLLAMA_BASE_URL": "ftp://localhost:11434"},
        {"SQL_ASSISTANT_OLLAMA_BASE_URL": 42},
    ],
)
def test_config_from_env_rejects_non_string_and_invalid_env_values(
    bad_env: dict[str, object],
) -> None:
    with pytest.raises(ConfigurationError):
        SQLAssistantConfig.from_env(env=bad_env)  # type: ignore[arg-type]


def test_config_from_env_reads_os_environ_via_monkeypatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in (
        "SQL_ASSISTANT_LLM_PROVIDER",
        "SQL_ASSISTANT_LLM_MODEL",
        "SQL_ASSISTANT_OLLAMA_BASE_URL",
        "SQL_ASSISTANT_TIMEOUT_SECONDS",
    ):
        monkeypatch.delenv(var, raising=False)

    defaults = SQLAssistantConfig.from_env()
    assert defaults.provider == DEFAULT_PROVIDER
    assert defaults.model == DEFAULT_OLLAMA_MODEL
    assert defaults.ollama_base_url == DEFAULT_OLLAMA_BASE_URL
    assert defaults.timeout_seconds == DEFAULT_TIMEOUT_SECONDS

    monkeypatch.setenv("SQL_ASSISTANT_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("SQL_ASSISTANT_LLM_MODEL", "qwen2.5-coder:7b")
    monkeypatch.setenv("SQL_ASSISTANT_OLLAMA_BASE_URL", "http://127.0.0.1:11435/")
    monkeypatch.setenv("SQL_ASSISTANT_TIMEOUT_SECONDS", "45.5")

    configured = SQLAssistantConfig.from_env()
    assert configured.provider == "ollama"
    assert configured.model == "qwen2.5-coder:7b"
    assert configured.ollama_base_url == "http://127.0.0.1:11435"
    assert configured.timeout_seconds == 45.5


def test_models_are_frozen_and_slotted() -> None:
    heuristics = _sample_heuristics()
    node = _sample_plan_node()
    finding = _sample_finding()
    deterministic = _sample_deterministic()
    suggestion = _sample_suggestion()
    ai_explanation = _sample_ai_explanation()
    result = SQLIntelligenceResult(
        query="SELECT * FROM orders",
        deterministic=deterministic,
        ai_explanation=ai_explanation,
    )

    for instance in (
        SQLToken(kind="WORD", value="SELECT", position=0),
        heuristics,
        node,
        finding,
        deterministic,
        suggestion,
        ai_explanation,
        result,
    ):
        assert not hasattr(instance, "__dict__")

    with pytest.raises(FrozenInstanceError):
        node.detail = "changed"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        ai_explanation.ai_sql_executed = True  # type: ignore[misc]


def test_sql_token_validation() -> None:
    token = SQLToken(kind="WORD", value="SELECT", position=0)
    assert token.to_dict() == {"kind": "WORD", "value": "SELECT", "position": 0}

    with pytest.raises(ValidationError):
        SQLToken(kind="INVALID", value="SELECT", position=0)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        SQLToken(kind="WORD", value="", position=0)
    with pytest.raises(ValidationError):
        SQLToken(kind="WORD", value="   ", position=0)
    with pytest.raises(ValidationError):
        SQLToken(kind="WORD", value="SELECT", position=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        SQLToken(kind="WORD", value="SELECT", position=-1)


def test_sql_heuristics_rejects_bool_int_list_and_missing_limitations() -> None:
    base = _sample_heuristics()

    with pytest.raises(ValidationError):
        replace(base, join_count=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        replace(base, candidate_tables=["orders"])  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        replace(base, has_select_star=1)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        replace(base, heuristic_limitations=())
    with pytest.raises(ValidationError):
        replace(base, effective_statement_type="DELETE")
    with pytest.raises(ValidationError):
        replace(base, leading_keyword="DELETE")
    with pytest.raises(ValidationError):
        replace(base, join_count=-1)
    with pytest.raises(ValidationError):
        replace(base, candidate_tables=("   ",))
    with pytest.raises(ValidationError):
        replace(base, cte_names=("",))
    with pytest.raises(ValidationError):
        replace(base, heuristic_limitations=("   ",))


def test_explain_plan_node_rejects_bool_for_ids_and_invalid_operation() -> None:
    with pytest.raises(ValidationError):
        ExplainPlanNode(
            node_id=True,  # type: ignore[arg-type]
            parent_id=0,
            detail="SCAN orders",
            operation_type="SCAN",
        )
    with pytest.raises(ValidationError):
        ExplainPlanNode(
            node_id=1,
            parent_id=False,  # type: ignore[arg-type]
            detail="SCAN orders",
            operation_type="SCAN",
        )
    with pytest.raises(ValidationError):
        ExplainPlanNode(
            node_id=1,
            parent_id=0,
            detail="SCAN orders",
            operation_type="DROP",  # type: ignore[arg-type]
        )
    with pytest.raises(ValidationError):
        ExplainPlanNode(
            node_id=1,
            parent_id=0,
            detail="SCAN orders",
            operation_type="SCAN",
            table_name="   ",
        )
    with pytest.raises(ValidationError):
        ExplainPlanNode(
            node_id=-1,
            parent_id=0,
            detail="SCAN orders",
            operation_type="SCAN",
        )
    with pytest.raises(ValidationError):
        ExplainPlanNode(
            node_id=1,
            parent_id=-1,
            detail="SCAN orders",
            operation_type="SCAN",
        )
    with pytest.raises(ValidationError):
        ExplainPlanNode(
            node_id=1,
            parent_id=0,
            detail="   ",
            operation_type="SCAN",
        )
    with pytest.raises(ValidationError):
        ExplainPlanNode(
            node_id=1,
            parent_id=0,
            detail="SCAN orders",
            operation_type="SCAN",
            index_name="   ",
        )
    with pytest.raises(ValidationError):
        ExplainPlanNode(
            node_id=1,
            parent_id=0,
            detail="SCAN orders",
            operation_type="SCAN",
            is_covering_index=1,  # type: ignore[arg-type]
        )


def test_performance_finding_requires_evidence_and_limitations() -> None:
    base = _sample_finding()
    with pytest.raises(ValidationError):
        replace(base, evidence="   ")
    with pytest.raises(ValidationError):
        replace(base, limitations="")
    with pytest.raises(ValidationError):
        replace(base, rule_id="SQL999")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        replace(base, severity="critical")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        replace(base, category="unknown")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        replace(base, title="   ")
    with pytest.raises(ValidationError):
        replace(base, detail="")
    with pytest.raises(ValidationError):
        replace(base, recommendation="   ")


def test_deterministic_analysis_enforces_explain_only_mode_and_tuple_collections() -> None:
    det = _sample_deterministic()
    assert det.execution_mode == EXECUTION_MODE_EXPLAIN_ONLY

    # Unsafe and syntax-invalid states are valid when explain_plan is empty (with or without findings).
    unsafe_det = DeterministicAnalysis(
        normalized_sql="DROP TABLE orders",
        syntax_valid=False,
        is_safe_read_only=False,
        heuristics=_sample_heuristics(),
        explain_plan=(),
        findings=(),
    )
    assert unsafe_det.is_safe_read_only is False
    assert unsafe_det.syntax_valid is False

    invalid_syntax_with_findings = DeterministicAnalysis(
        normalized_sql="SELECT * FORM orders",
        syntax_valid=False,
        is_safe_read_only=True,
        heuristics=_sample_heuristics(),
        explain_plan=(),
        findings=(_sample_finding(),),
    )
    assert invalid_syntax_with_findings.syntax_valid is False
    assert len(invalid_syntax_with_findings.findings) == 1

    # explain_plan must be empty when syntax_valid is False or is_safe_read_only is False.
    with pytest.raises(ValidationError, match="explain_plan"):
        DeterministicAnalysis(
            normalized_sql="SELECT * FORM orders",
            syntax_valid=False,
            is_safe_read_only=True,
            heuristics=_sample_heuristics(),
            explain_plan=(_sample_plan_node(),),
        )
    with pytest.raises(ValidationError, match="explain_plan"):
        DeterministicAnalysis(
            normalized_sql="DELETE FROM orders",
            syntax_valid=True,
            is_safe_read_only=False,
            heuristics=_sample_heuristics(),
            explain_plan=(_sample_plan_node(),),
        )

    with pytest.raises(ValidationError):
        DeterministicAnalysis(
            normalized_sql="SELECT 1",
            syntax_valid=True,
            is_safe_read_only=True,
            heuristics=_sample_heuristics(),
            execution_mode="EXECUTED",  # type: ignore[arg-type]
        )
    with pytest.raises(ValidationError):
        DeterministicAnalysis(
            normalized_sql="SELECT 1",
            syntax_valid=True,
            is_safe_read_only=True,
            heuristics=_sample_heuristics(),
            explain_plan=[_sample_plan_node()],  # type: ignore[arg-type]
        )
    with pytest.raises(ValidationError):
        DeterministicAnalysis(
            normalized_sql="SELECT 1",
            syntax_valid=1,  # type: ignore[arg-type]
            is_safe_read_only=True,
            heuristics=_sample_heuristics(),
        )
    with pytest.raises(ValidationError):
        DeterministicAnalysis(
            normalized_sql="SELECT 1",
            syntax_valid=True,
            is_safe_read_only=1,  # type: ignore[arg-type]
            heuristics=_sample_heuristics(),
        )
    with pytest.raises(ValidationError):
        DeterministicAnalysis(
            normalized_sql="SELECT 1",
            syntax_valid=True,
            is_safe_read_only=True,
            heuristics="not-heuristics",  # type: ignore[arg-type]
        )
    with pytest.raises(ValidationError):
        DeterministicAnalysis(
            normalized_sql="SELECT 1",
            syntax_valid=True,
            is_safe_read_only=True,
            heuristics=_sample_heuristics(),
            explain_plan=("not-a-node",),  # type: ignore[arg-type]
        )
    with pytest.raises(ValidationError):
        DeterministicAnalysis(
            normalized_sql="SELECT 1",
            syntax_valid=True,
            is_safe_read_only=True,
            heuristics=_sample_heuristics(),
            findings=[_sample_finding()],  # type: ignore[arg-type]
        )
    with pytest.raises(ValidationError):
        DeterministicAnalysis(
            normalized_sql="SELECT 1",
            syntax_valid=True,
            is_safe_read_only=True,
            heuristics=_sample_heuristics(),
            findings=("not-a-finding",),  # type: ignore[arg-type]
        )


def test_ai_models_require_model_and_reject_invalid_fields() -> None:
    with pytest.raises(TypeError):
        AIExplanation(  # type: ignore[call-arg]
            summary="Summary",
            query_plan_explanation="Plan explanation",
        )
    with pytest.raises(ValidationError):
        AIExplanation(
            summary="Summary",
            query_plan_explanation="Plan explanation",
            model="   ",
        )
    with pytest.raises(ValidationError):
        AIExplanation(
            summary="Summary",
            query_plan_explanation="Plan explanation",
            model="qwen2.5-coder:7b",
            caveats=("",),
        )
    with pytest.raises(ValidationError):
        AIExplanation(
            summary="Summary",
            query_plan_explanation="Plan explanation",
            model="qwen2.5-coder:7b",
            optimizations=("not-a-suggestion",),  # type: ignore[arg-type]
        )

    with pytest.raises(ValidationError):
        OptimizationSuggestion(
            title="Add index",
            rationale="May help.",
            expected_impact="extreme",  # type: ignore[arg-type]
        )
    with pytest.raises(ValidationError):
        OptimizationSuggestion(
            title="Add index",
            rationale="May help.",
            suggested_indexes=("   ",),
        )
    with pytest.raises(ValidationError):
        OptimizationSuggestion(
            title="Add index",
            rationale="May help.",
            suggested_indexes=["CREATE INDEX idx ON t(a);"],  # type: ignore[arg-type]
        )

    with pytest.raises(ValidationError):
        SQLIntelligenceResult(
            query="   ",
            deterministic=_sample_deterministic(),
            ai_explanation=_sample_ai_explanation(),
        )
    with pytest.raises(ValidationError):
        SQLIntelligenceResult(
            query="SELECT 1",
            deterministic="not-deterministic",  # type: ignore[arg-type]
            ai_explanation=_sample_ai_explanation(),
        )
    with pytest.raises(ValidationError):
        SQLIntelligenceResult(
            query="SELECT 1",
            deterministic=_sample_deterministic(),
            ai_explanation="not-ai",  # type: ignore[arg-type]
        )


def test_system_controlled_ai_safety_invariants_cannot_be_violated() -> None:
    with pytest.raises(ValidationError, match="advisory_only"):
        OptimizationSuggestion(
            title="Add index",
            rationale="May speed up selective lookups.",
            advisory_only=False,  # type: ignore[arg-type]
        )
    with pytest.raises(ValidationError, match="advisory_only"):
        OptimizationSuggestion(
            title="Add index",
            rationale="May speed up selective lookups.",
            advisory_only=1,  # type: ignore[arg-type]
        )

    with pytest.raises(ValidationError, match="ai_sql_executed"):
        AIExplanation(
            summary="Summary",
            query_plan_explanation="Plan explanation",
            model="qwen2.5-coder:7b",
            ai_sql_executed=True,  # type: ignore[arg-type]
        )
    with pytest.raises(ValidationError, match="ai_sql_executed"):
        AIExplanation(
            summary="Summary",
            query_plan_explanation="Plan explanation",
            model="qwen2.5-coder:7b",
            ai_sql_executed=0,  # type: ignore[arg-type]
        )


def test_result_to_dict_separates_deterministic_and_advisory_ai_and_is_json_serializable() -> None:
    result = SQLIntelligenceResult(
        query="SELECT * FROM orders",
        deterministic=_sample_deterministic(),
        ai_explanation=_sample_ai_explanation(),
    )
    payload = result.to_dict()

    assert set(payload.keys()) == {
        "query",
        "deterministic",
        "ai_status",
        "ai_error",
        "ai_explanation",
    }
    assert payload["ai_status"] == "success"
    assert payload["ai_error"] is None
    assert payload["deterministic"]["execution_mode"] == "EXPLAIN_QUERY_PLAN_ONLY"
    assert payload["deterministic"]["syntax_valid"] is True
    assert payload["deterministic"]["is_safe_read_only"] is True
    assert isinstance(payload["deterministic"]["explain_plan"], list)
    assert isinstance(payload["deterministic"]["findings"], list)

    assert payload["ai_explanation"]["ai_sql_executed"] is False
    assert payload["ai_explanation"]["optimizations"][0]["advisory_only"] is True
    assert isinstance(payload["ai_explanation"]["optimizations"][0]["suggested_indexes"], list)

    serialized = json.dumps(payload, allow_nan=False)
    round_trip = json.loads(serialized)
    assert round_trip == payload


def test_result_ai_status_state_invariants_and_serialization() -> None:
    det = _sample_deterministic()
    ai = _sample_ai_explanation()

    skipped = SQLIntelligenceResult(
        query="SELECT * FROM orders",
        deterministic=det,
        ai_explanation=None,
        ai_status="skipped",
        ai_error=None,
    )
    assert skipped.to_dict()["ai_explanation"] is None
    assert skipped.to_dict()["ai_status"] == "skipped"
    assert skipped.to_dict()["ai_error"] is None

    failed = SQLIntelligenceResult(
        query="SELECT * FROM orders",
        deterministic=det,
        ai_explanation=None,
        ai_status="failed",
        ai_error="ProviderConnectionError: Ollama unreachable",
    )
    assert failed.to_dict()["ai_explanation"] is None
    assert failed.to_dict()["ai_status"] == "failed"
    assert failed.to_dict()["ai_error"] == "ProviderConnectionError: Ollama unreachable"

    # Invalid state combinations
    with pytest.raises(ValidationError):
        SQLIntelligenceResult(
            query="SELECT 1",
            deterministic=det,
            ai_explanation=None,
            ai_status="success",
        )
    with pytest.raises(ValidationError):
        SQLIntelligenceResult(
            query="SELECT 1",
            deterministic=det,
            ai_explanation=ai,
            ai_status="success",
            ai_error="unexpected",
        )
    with pytest.raises(ValidationError):
        SQLIntelligenceResult(
            query="SELECT 1",
            deterministic=det,
            ai_explanation=ai,
            ai_status="failed",
            ai_error="err",
        )
    with pytest.raises(ValidationError):
        SQLIntelligenceResult(
            query="SELECT 1",
            deterministic=det,
            ai_explanation=None,
            ai_status="failed",
            ai_error="   ",
        )
    with pytest.raises(ValidationError):
        SQLIntelligenceResult(
            query="SELECT 1",
            deterministic=det,
            ai_explanation=ai,
            ai_status="skipped",
        )
    with pytest.raises(ValidationError):
        SQLIntelligenceResult(
            query="SELECT 1",
            deterministic=det,
            ai_explanation=None,
            ai_status="skipped",
            ai_error="err",
        )
    with pytest.raises(ValidationError):
        SQLIntelligenceResult(
            query="SELECT 1",
            deterministic=det,
            ai_explanation=None,
            ai_status="unknown",  # type: ignore[arg-type]
        )
