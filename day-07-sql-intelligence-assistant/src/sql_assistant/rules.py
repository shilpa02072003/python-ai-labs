"""Deterministic Python rules engine for analyzing SQLite EXPLAIN QUERY PLAN nodes.

All rules in this module are pure, offline functions operating strictly on
validated ``ExplainPlanNode`` sequences. They do not connect to SQLite,
execute SQL, infer table sizes/row counts, or invoke any LLM.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

from .exceptions import ValidationError
from .models import ExplainPlanNode, PerformanceFinding

RuleFunc = Callable[[Sequence[ExplainPlanNode]], list[PerformanceFinding]]

_TEMP_BTREE_FOR_RE = re.compile(r"\bFOR\s+(?P<reason>.+)$", re.IGNORECASE)
_COMPOUND_DETAIL_KEYWORDS: tuple[str, ...] = (
    "COMPOUND",
    "LEFT-MOST SUBQUERY",
    "UNION USING TEMP B-TREE",
    "INTERSECT USING TEMP B-TREE",
    "EXCEPT USING TEMP B-TREE",
)


def _format_node_evidence(node: ExplainPlanNode) -> str:
    """Build traceable evidence citing node ID, parent ID, and detail text."""
    return (
        f"EXPLAIN QUERY PLAN node {node.node_id} "
        f"(parent={node.parent_id}): {node.detail}"
    )


def _is_internal_or_non_table_scan(node: ExplainPlanNode) -> bool:
    """Return True for SQLite internal objects, pseudo-rows, or index-backed scans."""
    upper_detail = node.detail.upper()
    if "CONSTANT ROW" in upper_detail or "SUBQUERY" in upper_detail:
        return True
    if node.table_name is not None and node.table_name.lower().startswith("sqlite_"):
        return True
    # Scans backed by a covering/named/automatic index are handled by SQL003/SQL004,
    # not reported as unindexed full table heap scans.
    if (
        node.index_name is not None
        or node.is_covering_index
        or "USING COVERING INDEX" in upper_detail
        or "USING INDEX" in upper_detail
        or "AUTOMATIC" in upper_detail
    ):
        return True
    return False


def check_full_table_scan(
    explain_plan: Sequence[ExplainPlanNode],
) -> list[PerformanceFinding]:
    """SQL001: Detect potential full table scans while excluding internal objects."""
    findings: list[PerformanceFinding] = []
    for node in explain_plan:
        if node.operation_type != "SCAN":
            continue
        if _is_internal_or_non_table_scan(node):
            continue

        target_label = (
            f"table or alias '{node.table_name}'"
            if node.table_name is not None
            else "the target relation"
        )
        findings.append(
            PerformanceFinding(
                rule_id="SQL001",
                severity="warning",
                category="scan",
                title="Potential full table scan observed",
                detail=(
                    f"SQLite plans a full scan of {target_label} without an index "
                    "search. Depending on table size, predicate selectivity, and "
                    "workload, a full scan may be appropriate or may increase I/O "
                    "as data volume grows."
                ),
                recommendation=(
                    f"Review filter and join predicates on {target_label} and verify "
                    "whether a selective index would benefit realistic data volumes."
                ),
                evidence=_format_node_evidence(node),
                limitations=(
                    "EXPLAIN QUERY PLAN does not report table row counts, page sizes, "
                    "or runtime latency; small tables or broad reads often favor scans."
                ),
            )
        )
    return findings


def _extract_temp_btree_reason(detail: str) -> str:
    """Extract the sorting/grouping/set operation described in a TEMP B-TREE detail."""
    upper = detail.upper()
    for op in ("ORDER BY", "GROUP BY", "DISTINCT", "UNION", "INTERSECT", "EXCEPT"):
        if op in upper:
            return op
    match = _TEMP_BTREE_FOR_RE.search(detail)
    if match:
        reason = match.group("reason").strip()
        if reason:
            return reason
    return "intermediate sorting or deduplication"


def check_temp_b_tree(
    explain_plan: Sequence[ExplainPlanNode],
) -> list[PerformanceFinding]:
    """SQL002: Detect temporary B-tree structures for ORDER BY, GROUP BY, or DISTINCT."""
    findings: list[PerformanceFinding] = []
    for node in explain_plan:
        upper_detail = node.detail.upper()
        if node.operation_type != "USE_TEMP_B_TREE" and "TEMP B-TREE" not in upper_detail:
            continue

        reason = _extract_temp_btree_reason(node.detail)
        findings.append(
            PerformanceFinding(
                rule_id="SQL002",
                severity="warning",
                category="sorting",
                title=f"Temporary B-tree used for {reason}",
                detail=(
                    f"SQLite plans a temporary B-tree for {reason}. Materializing "
                    "and sorting or deduplicating intermediate rows may introduce "
                    "additional memory and CPU overhead when intermediate result "
                    "sets are large."
                ),
                recommendation=(
                    "Evaluate whether the result set needs this ordering, grouping, "
                    "or deduplication step, and inspect the query predicates and "
                    "schema before deciding if an index alignment is warranted."
                ),
                evidence=_format_node_evidence(node),
                limitations=(
                    "EXPLAIN QUERY PLAN does not reveal intermediate row counts or "
                    "whether the temporary B-tree remains in memory; small intermediate "
                    "sets usually incur minimal overhead."
                ),
            )
        )
    return findings


def check_automatic_index(
    explain_plan: Sequence[ExplainPlanNode],
) -> list[PerformanceFinding]:
    """SQL003: Observe automatic transient index generation by SQLite."""
    findings: list[PerformanceFinding] = []
    for node in explain_plan:
        upper_detail = node.detail.upper()
        if "AUTOMATIC" not in upper_detail or "INDEX" not in upper_detail:
            continue

        target_label = (
            f" on '{node.table_name}'" if node.table_name is not None else ""
        )
        findings.append(
            PerformanceFinding(
                rule_id="SQL003",
                severity="info",
                category="indexing",
                title="Automatic transient index planned",
                detail=(
                    f"SQLite plans to construct an automatic transient index{target_label} "
                    "for this query execution. This indicates SQLite could use an "
                    "index lookup at runtime, while incurring transient index build "
                    "work per execution."
                ),
                recommendation=(
                    f"Treat this as an optimization clue: if this query runs "
                    f"frequently against large data{target_label}, evaluate whether a "
                    "permanent index justifies its write and storage cost."
                ),
                evidence=_format_node_evidence(node),
                limitations=(
                    "Automatic index presence does not prove a permanent index is "
                    "necessary; query frequency, table size, and write workload are "
                    "not observable from EXPLAIN QUERY PLAN."
                ),
            )
        )
    return findings


def check_index_assisted_search(
    explain_plan: Sequence[ExplainPlanNode],
) -> list[PerformanceFinding]:
    """SQL004: Report SEARCH operations and distinguish named vs. automatic/PK indexes."""
    findings: list[PerformanceFinding] = []
    for node in explain_plan:
        if node.operation_type != "SEARCH":
            continue

        upper_detail = node.detail.upper()
        target_label = (
            f"'{node.table_name}'"
            if node.table_name is not None
            else "the target relation"
        )

        if "AUTOMATIC" in upper_detail:
            index_desc = "an automatic transient index"
            if node.is_covering_index:
                index_desc = "an automatic covering index"
        elif node.index_name is not None:
            covering_note = " (covering)" if node.is_covering_index else ""
            index_desc = f"named index '{node.index_name}'{covering_note}"
        elif "INTEGER PRIMARY KEY" in upper_detail or "ROWID" in upper_detail:
            index_desc = "the primary key / rowid index"
        else:
            index_desc = "an unspecified index or search access path"

        findings.append(
            PerformanceFinding(
                rule_id="SQL004",
                severity="info",
                category="indexing",
                title="Index-assisted search observed",
                detail=(
                    f"SQLite plans a SEARCH on {target_label} using {index_desc}. "
                    "Using a targeted search avoids scanning unrelated rows where "
                    "the predicate is selective, though overall efficiency still "
                    "depends on actual selectivity and query structure."
                ),
                recommendation=(
                    "Confirm that the selected index aligns with your most selective "
                    "predicates and workload requirements; index usage alone does "
                    "not guarantee optimal end-to-end execution."
                ),
                evidence=_format_node_evidence(node),
                limitations=(
                    "EXPLAIN QUERY PLAN confirms index selection only and does not "
                    "report predicate selectivity, key cardinality, or runtime cost."
                ),
            )
        )
    return findings


def check_compound_query_plan(
    explain_plan: Sequence[ExplainPlanNode],
) -> list[PerformanceFinding]:
    """SQL005: Report compound query plan structure conservatively."""
    compound_nodes = [
        node for node in explain_plan if node.operation_type == "COMPOUND"
    ]
    related_nodes = [
        node
        for node in explain_plan
        if node.operation_type != "COMPOUND"
        and any(marker in node.detail.upper() for marker in _COMPOUND_DETAIL_KEYWORDS)
    ]

    if not compound_nodes and not related_nodes:
        return []

    evidence_nodes: list[ExplainPlanNode] = []
    seen_ids: set[tuple[int, str]] = set()
    for node in [*compound_nodes, *related_nodes]:
        key = (node.node_id, node.detail)
        if key not in seen_ids:
            seen_ids.add(key)
            evidence_nodes.append(node)

    evidence = "; ".join(_format_node_evidence(node) for node in evidence_nodes)

    set_ops_found = sorted(
        {
            op
            for node in evidence_nodes
            for op in ("UNION", "INTERSECT", "EXCEPT")
            if op in node.detail.upper()
        }
    )
    ops_summary = (
        f" ({', '.join(set_ops_found)})" if set_ops_found else ""
    )

    return [
        PerformanceFinding(
            rule_id="SQL005",
            severity="info",
            category="compound",
            title="Compound query plan structure observed",
            detail=(
                f"SQLite plans a multi-branch compound query{ops_summary}. "
                "Compound plans execute and combine multiple sub-branches; this "
                "observation describes plan structure rather than a confirmed "
                "performance defect."
            ),
            recommendation=(
                "Verify that individual branches use appropriate access paths and "
                "that deduplicating set operators (such as UNION vs. UNION ALL) "
                "match your intent."
            ),
            evidence=evidence,
            limitations=(
                "Compound query plan structure does not indicate branch row "
                "counts, memory consumption, or whether combining branches is "
                "expensive at runtime."
            ),
        )
    ]


ALL_RULES: tuple[RuleFunc, ...] = (
    check_full_table_scan,
    check_temp_b_tree,
    check_automatic_index,
    check_index_assisted_search,
    check_compound_query_plan,
)


def analyze_query_plan(
    explain_plan: Sequence[ExplainPlanNode],
    *,
    rules: Sequence[RuleFunc] = ALL_RULES,
) -> tuple[PerformanceFinding, ...]:
    """Analyze validated ExplainPlanNode items deterministically using Python rules.

    Pure function: performs no database connections, SQL execution, file I/O,
    network requests, or LLM calls. Identical inputs always yield identical outputs.
    """
    if isinstance(explain_plan, (str, bytes)) or not isinstance(explain_plan, Sequence):
        raise ValidationError(
            "explain_plan must be a sequence of ExplainPlanNode instances, "
            f"got {type(explain_plan).__name__}."
        )

    validated_plan: list[ExplainPlanNode] = []
    for index, node in enumerate(explain_plan):
        if not isinstance(node, ExplainPlanNode):
            raise ValidationError(
                f"explain_plan[{index}] must be an ExplainPlanNode, "
                f"got {type(node).__name__}."
            )
        validated_plan.append(node)

    if not validated_plan:
        return ()

    findings: list[PerformanceFinding] = []
    for rule in rules:
        findings.extend(rule(validated_plan))

    findings.sort(key=lambda item: (item.rule_id, item.evidence, item.title))
    return tuple(findings)
