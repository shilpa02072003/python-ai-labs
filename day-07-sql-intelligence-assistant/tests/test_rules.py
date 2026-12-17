"""Tests for the deterministic SQL query-plan rules engine (Phase 4A)."""

from __future__ import annotations

import pytest

from sql_assistant import (
    ExplainPlanNode,
    PerformanceFinding,
    ValidationError,
    analyze_query_plan,
    inspect_sqlite_query,
)


def _node(
    *,
    node_id: int = 1,
    parent_id: int = 0,
    detail: str,
    operation_type: str,
    table_name: str | None = None,
    index_name: str | None = None,
    is_covering_index: bool = False,
) -> ExplainPlanNode:
    return ExplainPlanNode(
        node_id=node_id,
        parent_id=parent_id,
        detail=detail,
        operation_type=operation_type,  # type: ignore[arg-type]
        table_name=table_name,
        index_name=index_name,
        is_covering_index=is_covering_index,
    )


def test_sql001_potential_full_table_scan_is_conservative_and_traceable() -> None:
    nodes = (
        _node(
            node_id=2,
            parent_id=0,
            detail="SCAN orders",
            operation_type="SCAN",
            table_name="orders",
        ),
    )
    findings = analyze_query_plan(nodes)
    assert len(findings) == 1
    finding = findings[0]
    assert isinstance(finding, PerformanceFinding)
    assert finding.rule_id == "SQL001"
    assert finding.severity in {"info", "warning"}
    assert finding.category == "scan"
    assert "node 2" in finding.evidence
    assert "SCAN orders" in finding.evidence
    assert "small tables" in finding.limitations.lower()
    assert "inefficient" not in finding.detail.lower()


def test_sql001_excludes_internal_sqlite_objects_and_pseudo_scans() -> None:
    nodes = (
        _node(
            node_id=1,
            parent_id=0,
            detail="SCAN sqlite_master",
            operation_type="SCAN",
            table_name="sqlite_master",
        ),
        _node(
            node_id=2,
            parent_id=0,
            detail="SCAN sqlite_stat1",
            operation_type="SCAN",
            table_name="sqlite_stat1",
        ),
        _node(
            node_id=3,
            parent_id=0,
            detail="SCAN CONSTANT ROW",
            operation_type="SCAN",
            table_name=None,
        ),
        _node(
            node_id=4,
            parent_id=0,
            detail="SCAN SUBQUERY 1",
            operation_type="SCAN",
            table_name=None,
        ),
        _node(
            node_id=5,
            parent_id=0,
            detail="SCAN users USING COVERING INDEX idx_users_email",
            operation_type="SCAN",
            table_name="users",
            index_name="idx_users_email",
            is_covering_index=True,
        ),
    )
    assert analyze_query_plan(nodes) == ()


def test_sql004_indexed_search_distinguishes_named_pk_and_automatic_indexes() -> None:
    named_node = _node(
        node_id=2,
        parent_id=0,
        detail="SEARCH users USING COVERING INDEX idx_users_email (email=?)",
        operation_type="SEARCH",
        table_name="users",
        index_name="idx_users_email",
        is_covering_index=True,
    )
    pk_node = _node(
        node_id=3,
        parent_id=0,
        detail="SEARCH users USING INTEGER PRIMARY KEY (rowid=?)",
        operation_type="SEARCH",
        table_name="users",
        index_name=None,
    )
    auto_node = _node(
        node_id=4,
        parent_id=0,
        detail="SEARCH orders USING AUTOMATIC COVERING INDEX (user_id=?)",
        operation_type="SEARCH",
        table_name="orders",
        index_name=None,
        is_covering_index=True,
    )

    named_findings = analyze_query_plan((named_node,))
    assert [f.rule_id for f in named_findings] == ["SQL004"]
    assert "idx_users_email" in named_findings[0].detail
    assert "covering" in named_findings[0].detail.lower()
    assert named_findings[0].severity == "info"
    assert "does not guarantee optimal" in named_findings[0].recommendation.lower()

    pk_findings = analyze_query_plan((pk_node,))
    assert [f.rule_id for f in pk_findings] == ["SQL004"]
    assert "primary key" in pk_findings[0].detail.lower()

    auto_findings = analyze_query_plan((auto_node,))
    assert [f.rule_id for f in auto_findings] == ["SQL003", "SQL004"]
    assert "automatic" in auto_findings[0].detail.lower()
    assert "automatic" in auto_findings[1].detail.lower()
    assert auto_findings[0].severity == "info"


@pytest.mark.parametrize(
    ("detail", "expected_term"),
    [
        ("USE TEMP B-TREE FOR ORDER BY", "ORDER BY"),
        ("USE TEMP B-TREE FOR GROUP BY", "GROUP BY"),
        ("USE TEMP B-TREE FOR DISTINCT", "DISTINCT"),
        ("USE TEMP B-TREE", "sorting or deduplication"),
    ],
)
def test_sql002_temp_b_tree_for_order_group_distinct_and_generic(
    detail: str,
    expected_term: str,
) -> None:
    node = _node(node_id=5, parent_id=0, detail=detail, operation_type="USE_TEMP_B_TREE")
    findings = analyze_query_plan((node,))
    assert len(findings) == 1
    finding = findings[0]
    assert finding.rule_id == "SQL002"
    assert finding.severity == "warning"
    assert finding.category == "sorting"
    assert expected_term in finding.title
    assert f"node 5" in finding.evidence
    assert detail in finding.evidence


def test_sql003_automatic_index_usage_is_observational() -> None:
    node = _node(
        node_id=6,
        parent_id=2,
        detail="SCAN items USING AUTOMATIC PARTIAL INDEX",
        operation_type="SCAN",
        table_name="items",
    )
    findings = analyze_query_plan((node,))
    assert [f.rule_id for f in findings] == ["SQL003"]
    finding = findings[0]
    assert finding.severity == "info"
    assert finding.category == "indexing"
    assert "node 6" in finding.evidence
    assert "does not prove" in finding.limitations.lower()


def test_sql005_compound_query_plan_characteristics() -> None:
    nodes = (
        _node(node_id=1, parent_id=0, detail="COMPOUND QUERY", operation_type="COMPOUND"),
        _node(node_id=2, parent_id=1, detail="LEFT-MOST SUBQUERY", operation_type="OTHER"),
        _node(
            node_id=5,
            parent_id=2,
            detail="SCAN users USING COVERING INDEX idx_users_email",
            operation_type="SCAN",
            table_name="users",
            index_name="idx_users_email",
            is_covering_index=True,
        ),
        _node(
            node_id=11,
            parent_id=1,
            detail="UNION USING TEMP B-TREE",
            operation_type="USE_TEMP_B_TREE",
        ),
        _node(
            node_id=13,
            parent_id=11,
            detail="SCAN orders",
            operation_type="SCAN",
            table_name="orders",
        ),
    )
    findings = analyze_query_plan(nodes)
    rule_ids = [f.rule_id for f in findings]
    assert rule_ids == ["SQL001", "SQL002", "SQL005"]

    compound_finding = next(f for f in findings if f.rule_id == "SQL005")
    assert compound_finding.severity == "info"
    assert compound_finding.category == "compound"
    assert "node 1" in compound_finding.evidence
    assert "UNION" in compound_finding.detail


def test_multiple_findings_and_deterministic_repeated_output() -> None:
    nodes = (
        _node(node_id=4, parent_id=0, detail="SCAN orders", operation_type="SCAN", table_name="orders"),
        _node(
            node_id=6,
            parent_id=0,
            detail="SEARCH users USING INTEGER PRIMARY KEY (rowid=?)",
            operation_type="SEARCH",
            table_name="users",
        ),
        _node(
            node_id=9,
            parent_id=0,
            detail="USE TEMP B-TREE FOR ORDER BY",
            operation_type="USE_TEMP_B_TREE",
        ),
    )
    first = analyze_query_plan(nodes)
    second = analyze_query_plan(nodes)
    assert first == second
    assert [f.rule_id for f in first] == ["SQL001", "SQL002", "SQL004"]
    assert all(f.severity in {"info", "warning"} for f in first)


def test_empty_unknown_and_missing_optional_fields() -> None:
    assert analyze_query_plan(()) == ()
    assert analyze_query_plan([]) == ()

    unknown_and_sparse = (
        _node(node_id=1, parent_id=0, detail="CUSTOM PLANNER STEP", operation_type="OTHER"),
        _node(node_id=2, parent_id=0, detail="CO-ROUTINE cte", operation_type="COROUTINE"),
        _node(node_id=3, parent_id=0, detail="SCAN", operation_type="SCAN", table_name=None),
        _node(node_id=4, parent_id=0, detail="SEARCH", operation_type="SEARCH", table_name=None, index_name=None),
    )
    findings = analyze_query_plan(unknown_and_sparse)
    assert [f.rule_id for f in findings] == ["SQL001", "SQL004"]
    assert "node 3" in findings[0].evidence
    assert "node 4" in findings[1].evidence


@pytest.mark.parametrize("bad_input", ["not-a-sequence", b"bytes", 123, ("not-a-node",)])
def test_analyze_query_plan_rejects_invalid_inputs(bad_input: object) -> None:
    with pytest.raises(ValidationError):
        analyze_query_plan(bad_input)  # type: ignore[arg-type]


def test_integration_with_sqlite_inspector_produces_grounded_findings() -> None:
    schema = """
        CREATE TABLE users (id INTEGER PRIMARY KEY, email TEXT NOT NULL, age INTEGER);
        CREATE INDEX idx_users_email ON users(email);
        CREATE TABLE orders (id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, total REAL);
    """

    # Unindexed scan + temp B-tree for ORDER BY
    scan_order_plan = inspect_sqlite_query(
        "SELECT id, total FROM orders ORDER BY total",
        schema_sql=schema,
    )
    scan_order_findings = analyze_query_plan(scan_order_plan)
    rule_ids = {f.rule_id for f in scan_order_findings}
    assert "SQL001" in rule_ids
    assert "SQL002" in rule_ids

    # GROUP BY / DISTINCT temp B-tree or index scan
    group_plan = inspect_sqlite_query(
        "SELECT total, COUNT(*) FROM orders GROUP BY total",
        schema_sql=schema,
    )
    group_findings = analyze_query_plan(group_plan)
    assert any(f.rule_id == "SQL001" for f in group_findings)

    # Indexed lookup
    indexed_plan = inspect_sqlite_query(
        "SELECT id FROM users WHERE email = 'a@example.com'",
        schema_sql=schema,
    )
    indexed_findings = analyze_query_plan(indexed_plan)
    assert any(f.rule_id == "SQL004" for f in indexed_findings)
    assert all(f.severity == "info" for f in indexed_findings)

    # Compound query
    compound_plan = inspect_sqlite_query(
        "SELECT id FROM users UNION SELECT id FROM orders",
        schema_sql=schema,
    )
    compound_findings = analyze_query_plan(compound_plan)
    assert any(f.rule_id == "SQL005" for f in compound_findings)
