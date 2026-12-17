"""Offline end-to-end integration tests for SQLIntelligenceAssistant."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from sql_assistant import (
    ConfigurationError,
    DeterministicAnalysis,
    InvalidSQLError,
    LLMProvider,
    MockLLMProvider,
    ProviderConfigurationError,
    ProviderConnectionError,
    ProviderResponseError,
    ResponseParseError,
    SQLAssistantConfig,
    SQLIntelligenceAssistant,
    SQLIntelligenceResult,
    SQLiteInspectionError,
    UnsafeSQLError,
    ValidationError,
)


def _create_sample_db(db_file: Path) -> None:
    conn = sqlite3.connect(str(db_file))
    try:
        conn.execute(
            "CREATE TABLE users (id INTEGER PRIMARY KEY, email TEXT NOT NULL);"
        )
        conn.execute("CREATE INDEX idx_users_email ON users(email);")
        conn.execute(
            "CREATE TABLE orders (id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, total REAL);"
        )
        conn.execute(
            "INSERT INTO users (id, email) VALUES (1, 'alice@example.com');"
        )
        conn.execute("INSERT INTO orders (id, user_id, total) VALUES (10, 1, 42.5);")
        conn.commit()
    finally:
        conn.close()


def test_full_pipeline_with_mock_provider_and_schema() -> None:
    schema = """
        CREATE TABLE orders (id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, total REAL);
    """
    provider = MockLLMProvider()
    assistant = SQLIntelligenceAssistant(provider)

    raw_sql = "  EXPLAIN SELECT * FROM orders ORDER BY total; -- demo  "
    result = assistant.analyze(raw_sql, schema_sql=schema)

    assert isinstance(result, SQLIntelligenceResult)
    # Raw query retained while normalized SQL is used internally
    assert result.query == raw_sql
    assert result.deterministic.normalized_sql == "SELECT * FROM orders ORDER BY total"
    assert result.deterministic.syntax_valid is True
    assert result.deterministic.is_safe_read_only is True
    assert result.deterministic.execution_mode == "EXPLAIN_QUERY_PLAN_ONLY"
    assert result.deterministic.heuristics.has_select_star is True
    assert result.deterministic.heuristics.has_order_by is True

    rule_ids = {f.rule_id for f in result.deterministic.findings}
    assert {"SQL001", "SQL002"}.issubset(rule_ids)

    assert result.ai_status == "success"
    assert result.ai_error is None
    assert result.ai_explanation is not None
    assert result.ai_explanation.model == "mock-llm"
    assert result.ai_explanation.ai_sql_executed is False

    # Verify normalized SQL, schema, plan, and findings were passed to provider
    assert len(provider.calls) == 1
    user_msg = provider.calls[0][1]["content"]
    assert "SELECT * FROM orders ORDER BY total" in user_msg
    assert "EXPLAIN QUERY PLAN node" in user_msg
    assert "SQL001" in user_msg


def test_analyze_with_existing_readonly_database(tmp_path: Path) -> None:
    db_file = tmp_path / "app data" / "store.sqlite"
    db_file.parent.mkdir(parents=True, exist_ok=True)
    _create_sample_db(db_file)

    assistant = SQLIntelligenceAssistant(MockLLMProvider())
    result = assistant.analyze(
        "SELECT id FROM users WHERE email = 'alice@example.com'",
        db_path=db_file,
    )

    assert result.ai_status == "success"
    assert any(
        node.operation_type == "SEARCH" and node.index_name == "idx_users_email"
        for node in result.deterministic.explain_plan
    )
    assert any(f.rule_id == "SQL004" for f in result.deterministic.findings)


def test_analyze_deterministic_works_without_calling_provider() -> None:
    provider = MockLLMProvider(error=AssertionError("Provider must not be called"))
    assistant = SQLIntelligenceAssistant(provider)

    det = assistant.analyze_deterministic(
        "SELECT * FROM orders",
        schema_sql="CREATE TABLE orders (id INTEGER PRIMARY KEY);",
    )
    assert isinstance(det, DeterministicAnalysis)
    assert det.findings[0].rule_id == "SQL001"
    assert provider.calls == []


def test_include_ai_false_skips_provider_and_preserves_deterministic() -> None:
    provider = MockLLMProvider()
    assistant = SQLIntelligenceAssistant(provider)

    result = assistant.analyze(
        "SELECT * FROM orders",
        schema_sql="CREATE TABLE orders (id INTEGER PRIMARY KEY);",
        include_ai=False,
    )
    assert provider.calls == []
    assert result.ai_status == "skipped"
    assert result.ai_explanation is None
    assert result.ai_error is None
    assert len(result.deterministic.findings) >= 1


def test_ai_connection_failure_preserves_deterministic_findings() -> None:
    provider = MockLLMProvider(
        error=ProviderConnectionError("Ollama unreachable at http://localhost:11434/api/chat")
    )
    assistant = SQLIntelligenceAssistant(provider)

    result = assistant.analyze(
        "SELECT * FROM orders",
        schema_sql="CREATE TABLE orders (id INTEGER PRIMARY KEY);",
    )
    assert result.ai_status == "failed"
    assert result.ai_explanation is None
    assert result.ai_error is not None
    assert "ProviderConnectionError" in result.ai_error
    assert "Ollama unreachable" in result.ai_error
    assert result.deterministic.syntax_valid is True
    assert any(f.rule_id == "SQL001" for f in result.deterministic.findings)


def test_ai_response_parse_and_safety_override_failures_preserve_deterministic() -> None:
    schema = "CREATE TABLE orders (id INTEGER PRIMARY KEY);"

    bad_json_assistant = SQLIntelligenceAssistant(MockLLMProvider(response="not json"))
    bad_json_res = bad_json_assistant.analyze("SELECT * FROM orders", schema_sql=schema)
    assert bad_json_res.ai_status == "failed"
    assert bad_json_res.ai_explanation is None
    assert bad_json_res.ai_error is not None
    assert "ResponseParseError" in bad_json_res.ai_error
    assert any(f.rule_id == "SQL001" for f in bad_json_res.deterministic.findings)

    override_payload = json.dumps(
        {
            "summary": "Spoof attempt",
            "query_plan_explanation": "Plan",
            "finding_explanations": [],
            "optimizations": [],
            "caveats": [],
            "ai_sql_executed": True,
        }
    )
    override_assistant = SQLIntelligenceAssistant(
        MockLLMProvider(response=override_payload)
    )
    override_res = override_assistant.analyze("SELECT * FROM orders", schema_sql=schema)
    assert override_res.ai_status == "failed"
    assert override_res.ai_explanation is None
    assert override_res.ai_error is not None
    assert "ValidationError" in override_res.ai_error
    assert any(f.rule_id == "SQL001" for f in override_res.deterministic.findings)


def test_raise_on_ai_error_propagates_expected_exceptions() -> None:
    schema = "CREATE TABLE orders (id INTEGER PRIMARY KEY);"

    conn_assistant = SQLIntelligenceAssistant(
        MockLLMProvider(error=ProviderConnectionError("offline"))
    )
    with pytest.raises(ProviderConnectionError, match="offline"):
        conn_assistant.analyze(
            "SELECT * FROM orders",
            schema_sql=schema,
            raise_on_ai_error=True,
        )

    parse_assistant = SQLIntelligenceAssistant(MockLLMProvider(response="bad-json"))
    with pytest.raises(ResponseParseError):
        parse_assistant.analyze(
            "SELECT * FROM orders",
            schema_sql=schema,
            raise_on_ai_error=True,
        )


def test_programming_error_from_provider_is_not_masked_as_ai_failure() -> None:
    class BuggyProvider(LLMProvider):
        @property
        def model_name(self) -> str:
            return "buggy"

        def generate(self, messages: Any) -> str:
            raise RuntimeError("unexpected internal bug")

    assistant = SQLIntelligenceAssistant(BuggyProvider())
    with pytest.raises(RuntimeError, match="unexpected internal bug"):
        assistant.analyze("SELECT 1")


def test_non_string_provider_return_handled_as_provider_response_error() -> None:
    class NonStringProvider(LLMProvider):
        @property
        def model_name(self) -> str:
            return "bad-return"

        def generate(self, messages: Any) -> str:
            return {"not": "a-str"}  # type: ignore[return-value]

    assistant = SQLIntelligenceAssistant(NonStringProvider())
    res = assistant.analyze("SELECT 1")
    assert res.ai_status == "failed"
    assert res.ai_error is not None
    assert "ProviderResponseError" in res.ai_error

    with pytest.raises(ProviderResponseError):
        assistant.analyze("SELECT 1", raise_on_ai_error=True)


@pytest.mark.parametrize(
    ("bad_sql", "expected_exc"),
    [
        ("", InvalidSQLError),
        ("   ", InvalidSQLError),
        ("SELECT 'unterminated", InvalidSQLError),
        ("DELETE FROM orders", UnsafeSQLError),
        ("SELECT 1; DROP TABLE orders;", UnsafeSQLError),
        ("WITH c AS (SELECT 1) DELETE FROM orders", UnsafeSQLError),
    ],
)
def test_unsafe_or_invalid_sql_rejected_before_provider_invocation(
    bad_sql: str,
    expected_exc: type[Exception],
) -> None:
    provider = MockLLMProvider()
    assistant = SQLIntelligenceAssistant(provider)

    with pytest.raises(expected_exc):
        assistant.analyze(
            bad_sql,
            schema_sql="CREATE TABLE orders (id INTEGER PRIMARY KEY);",
        )
    assert provider.calls == []


def test_original_select_and_ai_generated_destructive_sql_are_never_executed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_file = tmp_path / "exec_guard.db"
    _create_sample_db(db_file)

    udf_calls: list[Any] = []
    connect_count = 0
    real_connect = sqlite3.connect

    def boom_udf(val: Any) -> Any:
        udf_calls.append(val)
        raise RuntimeError("Original SELECT must never execute!")

    def guarded_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        nonlocal connect_count
        connect_count += 1
        conn = real_connect(*args, **kwargs)
        conn.create_function("boom", 1, boom_udf)
        return conn

    monkeypatch.setattr(sqlite3, "connect", guarded_connect)

    destructive_ai_payload = json.dumps(
        {
            "summary": "Explanation",
            "query_plan_explanation": "Plan uses SCAN.",
            "finding_explanations": ["SQL001 observed."],
            "optimizations": [
                {
                    "title": "Advisory rewrite and DDL",
                    "rationale": "Testing non-execution.",
                    "suggested_sql": "DROP TABLE orders; DELETE FROM users;",
                    "suggested_indexes": [
                        "CREATE INDEX idx_orders_user ON orders(user_id);",
                        "DROP TABLE users;",
                    ],
                    "expected_impact": "high",
                }
            ],
            "caveats": ["Advisory only."],
        }
    )
    assistant = SQLIntelligenceAssistant(MockLLMProvider(response=destructive_ai_payload))
    result = assistant.analyze("SELECT boom(id) FROM users", db_path=db_file)

    assert connect_count == 1
    assert udf_calls == []
    assert result.ai_status == "success"
    assert result.ai_explanation is not None
    assert result.ai_explanation.ai_sql_executed is False
    assert result.ai_explanation.optimizations[0].advisory_only is True

    # Confirm the existing database tables and rows remain completely untouched
    verify_conn = real_connect(str(db_file))
    try:
        user_count = verify_conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        order_count = verify_conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
        indexes = [
            row[0]
            for row in verify_conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index'"
            ).fetchall()
        ]
    finally:
        verify_conn.close()

    assert user_count == 1
    assert order_count == 1
    assert "idx_orders_user" not in indexes


def test_assistant_rejects_invalid_constructor_and_flag_arguments(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError):
        SQLIntelligenceAssistant(config="bad-config")  # type: ignore[arg-type]
    with pytest.raises(ProviderConfigurationError):
        SQLIntelligenceAssistant(provider=object())  # type: ignore[arg-type]

    assistant = SQLIntelligenceAssistant(
        MockLLMProvider(),
        config=SQLAssistantConfig(provider="mock"),
    )
    with pytest.raises(ConfigurationError):
        assistant.analyze("SELECT 1", include_ai="yes")  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError):
        assistant.analyze("SELECT 1", raise_on_ai_error=1)  # type: ignore[arg-type]
    with pytest.raises(SQLiteInspectionError, match="not both"):
        assistant.analyze(
            "SELECT 1",
            schema_sql="CREATE TABLE t (id INT);",
            db_path=tmp_path / "x.db",
        )
