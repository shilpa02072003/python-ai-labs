"""Read-only SQLite syntax validation, object resolution, and EXPLAIN QUERY PLAN inspection.

Security layers enforced by this module:
1. Pre-flight token validation via ``safety.validate_read_only_sql`` and
   ``safety.validate_schema_ddl``.
2. Read-only SQLite URI mode (``?mode=ro``) for existing database files, or
   ephemeral ``:memory:`` databases for validated schema DDL.
3. Extension loading explicitly disabled on every connection.
4. Runtime ``sqlite3.set_authorizer`` allowlist denying all write, DDL, PRAGMA,
   ATTACH/DETACH, transaction, extension-loading, and unknown action codes.
5. Execution restricted strictly to ``EXPLAIN QUERY PLAN <validated_sql>``; the
   original SELECT statement is never executed against table data.
"""

from __future__ import annotations

import math
import re
import sqlite3
from collections.abc import Callable
from pathlib import Path

from .config import DEFAULT_TIMEOUT_SECONDS
from .exceptions import (
    ConfigurationError,
    InvalidSQLError,
    SQLiteInspectionError,
    UnsafeSQLError,
)
from .models import ExplainPlanNode, PlanOperationType
from .safety import validate_read_only_sql, validate_schema_ddl

AuthorizerCallback = Callable[
    [int, str | None, str | None, str | None, str | None], int
]

ALLOWED_AUTHORIZER_ACTIONS: frozenset[int] = frozenset(
    action
    for action in (
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        getattr(sqlite3, "SQLITE_RECURSIVE", None),
    )
    if isinstance(action, int)
)

_IDENT_PATTERN = r'(?:"(?:[^"]|"")+"|`(?:[^`]|``)+`|\[[^\]]+\]|[^\s(]+)'
_SCAN_OR_SEARCH_TARGET_RE = re.compile(
    rf"^(?:SCAN|SEARCH)\s+(?:TABLE\s+)?(?P<target>{_IDENT_PATTERN})",
    re.IGNORECASE,
)
_USING_INDEX_RE = re.compile(
    rf"\bUSING\s+(?:COVERING\s+)?INDEX\s+(?P<index>{_IDENT_PATTERN})",
    re.IGNORECASE,
)


def _strip_identifier_quotes(raw_name: str) -> str:
    """Strip surrounding SQLite identifier quotes/brackets and unescape doubled quotes."""
    stripped = raw_name.strip()
    if len(stripped) >= 2:
        if stripped.startswith('"') and stripped.endswith('"'):
            return stripped[1:-1].replace('""', '"')
        if stripped.startswith("`") and stripped.endswith("`"):
            return stripped[1:-1].replace("``", "`")
        if stripped.startswith("[") and stripped.endswith("]"):
            return stripped[1:-1]
    return stripped


def _validate_timeout_seconds(timeout_seconds: float) -> float:
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0
    ):
        raise ConfigurationError(
            "timeout_seconds must be a finite number greater than 0."
        )
    return float(timeout_seconds)


def build_readonly_authorizer() -> AuthorizerCallback:
    """Build a conservative SQLite authorizer callback allowing read-only planning only.

    Permits only ``SQLITE_SELECT``, ``SQLITE_READ``, ``SQLITE_FUNCTION`` (excluding
    ``load_extension`` regardless of argument slot or quoting), and
    ``SQLITE_RECURSIVE`` when supported by the runtime SQLite build. All other
    and unknown action codes return ``sqlite3.SQLITE_DENY``.
    """

    def _authorizer(
        action: int,
        arg1: str | None,
        arg2: str | None,
        db_name: str | None,
        trigger_name: str | None,
    ) -> int:
        # Unused metadata parameters remain part of SQLite's 5-arg authorizer ABI.
        _ = (db_name, trigger_name)

        if isinstance(action, bool) or not isinstance(action, int):
            return sqlite3.SQLITE_DENY

        if action not in ALLOWED_AUTHORIZER_ACTIONS:
            return sqlite3.SQLITE_DENY

        if action == sqlite3.SQLITE_FUNCTION:
            for candidate in (arg1, arg2):
                if isinstance(candidate, str):
                    normalized = _strip_identifier_quotes(candidate).lower()
                    if normalized == "load_extension":
                        return sqlite3.SQLITE_DENY

        return sqlite3.SQLITE_OK

    return _authorizer


def _disable_extension_loading(conn: sqlite3.Connection) -> None:
    """Disable SQLite dynamic extension loading when exposed by the connection API."""
    enable_fn = getattr(conn, "enable_load_extension", None)
    if callable(enable_fn):
        try:
            enable_fn(False)
        except sqlite3.Error as exc:
            raise SQLiteInspectionError(
                "Failed to disable SQLite extension loading."
            ) from exc


def _build_readonly_db_uri(db_path: Path | str) -> str:
    """Validate an existing regular database file path and return a mode=ro SQLite URI."""
    if not isinstance(db_path, (Path, str)):
        raise SQLiteInspectionError(
            f"db_path must be a Path or str, got {type(db_path).__name__}."
        )
    if isinstance(db_path, str) and not db_path.strip():
        raise SQLiteInspectionError("db_path must not be empty.")

    candidate = Path(db_path)
    if not candidate.exists():
        raise SQLiteInspectionError(
            f"SQLite database file not found: '{candidate}'."
        )
    if candidate.is_dir() or not candidate.is_file():
        raise SQLiteInspectionError(
            f"SQLite database path must be a regular file: '{candidate}'."
        )

    try:
        resolved = candidate.resolve(strict=True)
        base_uri = resolved.as_uri()
    except (OSError, ValueError) as exc:
        raise SQLiteInspectionError(
            f"Unable to build read-only SQLite URI for '{candidate}'."
        ) from exc

    return f"{base_uri}?mode=ro"


def _classify_operation_type(detail: str) -> PlanOperationType:
    """Classify an EXPLAIN QUERY PLAN detail string conservatively."""
    upper = detail.upper()
    if "USE TEMP B-TREE" in upper or "USING TEMP B-TREE" in upper:
        return "USE_TEMP_B_TREE"
    if upper.startswith("SCAN ") or upper == "SCAN":
        return "SCAN"
    if upper.startswith("SEARCH ") or upper == "SEARCH":
        return "SEARCH"
    if upper.startswith("CO-ROUTINE ") or upper.startswith("COROUTINE "):
        return "COROUTINE"
    if upper.startswith("COMPOUND "):
        return "COMPOUND"
    return "OTHER"


def _parse_explain_row(row: tuple[object, ...]) -> ExplainPlanNode:
    """Convert a 4-column SQLite EXPLAIN QUERY PLAN row into ExplainPlanNode."""
    if len(row) < 4:
        raise SQLiteInspectionError(
            f"Unexpected EXPLAIN QUERY PLAN row shape (expected >= 4 columns, got {len(row)})."
        )

    if isinstance(row[0], bool) or isinstance(row[1], bool):
        raise SQLiteInspectionError(
            "Invalid boolean EXPLAIN QUERY PLAN row identifier returned by SQLite."
        )
    try:
        node_id = int(row[0])  # type: ignore[arg-type]
        parent_id = int(row[1])  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise SQLiteInspectionError(
            "Invalid EXPLAIN QUERY PLAN row identifier returned by SQLite."
        ) from exc

    detail = "" if row[3] is None else str(row[3]).strip()
    if not detail:
        raise SQLiteInspectionError(
            "Empty EXPLAIN QUERY PLAN detail returned by SQLite."
        )
    operation_type = _classify_operation_type(detail)
    upper_detail = detail.upper()
    is_covering = "USING COVERING INDEX" in upper_detail

    table_name: str | None = None
    if operation_type in {"SCAN", "SEARCH"}:
        target_match = _SCAN_OR_SEARCH_TARGET_RE.match(detail)
        if target_match:
            raw_target = target_match.group("target")
            unquoted_target = _strip_identifier_quotes(raw_target)
            # Exclude SQLite pseudo-targets such as CONSTANT ROW or SUBQUERY 1
            if unquoted_target.upper() not in {"CONSTANT", "SUBQUERY"} and not unquoted_target.isdigit():
                table_name = unquoted_target

    index_name: str | None = None
    if "AUTOMATIC COVERING INDEX" not in upper_detail:
        idx_match = _USING_INDEX_RE.search(detail)
        if idx_match:
            unquoted_index = _strip_identifier_quotes(idx_match.group("index"))
            if unquoted_index:
                index_name = unquoted_index

    return ExplainPlanNode(
        node_id=node_id,
        parent_id=parent_id,
        detail=detail,
        operation_type=operation_type,
        table_name=table_name,
        index_name=index_name,
        is_covering_index=is_covering,
    )


def _map_sqlite_query_error(exc: sqlite3.Error) -> Exception:
    """Map a SQLite error during EXPLAIN QUERY PLAN to a domain exception."""
    message = str(exc)
    lower = message.lower()

    if "not authorized" in lower:
        return UnsafeSQLError(
            "SQLite read-only authorizer denied an operation in the query."
        )

    syntax_or_object_markers = (
        "syntax error",
        "unrecognized token",
        "no such table",
        "no such column",
        "no such function",
        "no such window",
        "ambiguous column name",
        "incomplete input",
        "misuse of",
        "row value misused",
        "wrong number of arguments",
        "circular reference",
        "selects to the left and right of",
        "1st order by term does not match",
        "order by term out of range",
        "group by term out of range",
        "having clause on a non-aggregate query",
        "a group by clause is required before having",
        "sub-select returns",
        "cannot use window functions",
        "unable to use function",
    )
    if any(marker in lower for marker in syntax_or_object_markers):
        return InvalidSQLError(f"SQLite validation failed: {message}")

    if "file is not a database" in lower or "database disk image is malformed" in lower:
        return SQLiteInspectionError(
            "Target file is not a valid readable SQLite database."
        )

    if "locked" in lower or "busy" in lower or "timeout" in lower:
        return SQLiteInspectionError(
            "SQLite inspection timed out or encountered a database lock."
        )

    return SQLiteInspectionError(f"SQLite inspection failed: {message}")


def inspect_sqlite_query(
    sql: str,
    *,
    schema_sql: str | None = None,
    db_path: Path | str | None = None,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> tuple[ExplainPlanNode, ...]:
    """Validate SQL and inspect its SQLite EXPLAIN QUERY PLAN safely without execution.

    Supports either an isolated in-memory database initialized from validated
    ``schema_sql`` DDL, an existing database opened via ``mode=ro`` URI, or an
    empty ``:memory:`` database when neither is supplied.

    Raises:
        ConfigurationError: If ``timeout_seconds`` is invalid.
        InvalidSQLError: If SQL fails syntax, object-resolution, or pre-flight checks.
        UnsafeSQLError: If SQL/DDL violates read-only rules or triggers authorizer denial.
        SQLiteInspectionError: If both ``schema_sql`` and ``db_path`` are supplied,
            the database path is missing/invalid, or opening/inspecting SQLite fails.
    """
    if schema_sql is not None and db_path is not None:
        raise SQLiteInspectionError(
            "Provide either 'schema_sql' or 'db_path', not both."
        )

    validated_timeout = _validate_timeout_seconds(timeout_seconds)
    validated_sql = validate_read_only_sql(sql)

    ddl_statements: tuple[str, ...] = ()
    if schema_sql is not None:
        ddl_statements = validate_schema_ddl(schema_sql)

    conn: sqlite3.Connection | None = None
    try:
        if db_path is not None:
            ro_uri = _build_readonly_db_uri(db_path)
            try:
                conn = sqlite3.connect(ro_uri, uri=True, timeout=validated_timeout)
            except sqlite3.Error as exc:
                raise SQLiteInspectionError(
                    "Unable to open SQLite database in read-only mode."
                ) from exc
        else:
            try:
                conn = sqlite3.connect(":memory:", timeout=validated_timeout)
            except sqlite3.Error as exc:
                raise SQLiteInspectionError(
                    "Unable to open in-memory SQLite database."
                ) from exc

        _disable_extension_loading(conn)

        if ddl_statements:
            for stmt in ddl_statements:
                try:
                    conn.execute(stmt)
                except sqlite3.Error as exc:
                    raise InvalidSQLError(
                        f"Failed to initialize in-memory schema DDL: {exc}"
                    ) from exc

        conn.set_authorizer(build_readonly_authorizer())

        try:
            rows = conn.execute(f"EXPLAIN QUERY PLAN {validated_sql}").fetchall()
        except sqlite3.Error as exc:
            mapped = _map_sqlite_query_error(exc)
            raise mapped from exc

        return tuple(_parse_explain_row(tuple(row)) for row in rows)
    finally:
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass
