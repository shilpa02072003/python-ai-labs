"""Offline tests for SQLite inspector, read-only URI mode, and authorizer."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest

from sql_assistant import (
    ConfigurationError,
    ExplainPlanNode,
    InvalidSQLError,
    SQLiteInspectionError,
    UnsafeSQLError,
    build_readonly_authorizer,
    inspect_sqlite_query,
)
from sql_assistant.sqlite_inspector import (
    _map_sqlite_query_error,
    _parse_explain_row,
)


def _create_sample_db(db_file: Path, *, with_rows: bool = True) -> None:
    db_file.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_file))
    try:
        conn.execute(
            "CREATE TABLE users (id INTEGER PRIMARY KEY, email TEXT NOT NULL, age INTEGER);"
        )
        conn.execute("CREATE INDEX idx_users_email ON users(email);")
        conn.execute(
            "CREATE TABLE orders (id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, total REAL);"
        )
        if with_rows:
            conn.execute(
                "INSERT INTO users (id, email, age) VALUES (1, 'a@example.com', 30);"
            )
            conn.execute(
                "INSERT INTO orders (id, user_id, total) VALUES (10, 1, 99.5);"
            )
            conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Authorizer unit tests
# ---------------------------------------------------------------------------


def test_readonly_authorizer_allows_expected_read_only_actions() -> None:
    auth = build_readonly_authorizer()
    assert auth(sqlite3.SQLITE_SELECT, None, None, None, None) == sqlite3.SQLITE_OK
    assert auth(sqlite3.SQLITE_READ, "users", "email", "main", None) == sqlite3.SQLITE_OK
    assert auth(sqlite3.SQLITE_FUNCTION, None, "lower", None, None) == sqlite3.SQLITE_OK
    if hasattr(sqlite3, "SQLITE_RECURSIVE"):
        assert auth(sqlite3.SQLITE_RECURSIVE, None, None, None, None) == sqlite3.SQLITE_OK


@pytest.mark.parametrize(
    "denied_action",
    [
        sqlite3.SQLITE_INSERT,
        sqlite3.SQLITE_UPDATE,
        sqlite3.SQLITE_DELETE,
        sqlite3.SQLITE_CREATE_TABLE,
        sqlite3.SQLITE_CREATE_INDEX,
        sqlite3.SQLITE_CREATE_TRIGGER,
        sqlite3.SQLITE_CREATE_VTABLE,
        sqlite3.SQLITE_DROP_TABLE,
        sqlite3.SQLITE_ALTER_TABLE,
        sqlite3.SQLITE_PRAGMA,
        sqlite3.SQLITE_ATTACH,
        sqlite3.SQLITE_DETACH,
        sqlite3.SQLITE_TRANSACTION,
        sqlite3.SQLITE_SAVEPOINT,
        sqlite3.SQLITE_REINDEX,
        sqlite3.SQLITE_ANALYZE,
        999999,
        -1,
    ],
)
def test_readonly_authorizer_denies_write_ddl_pragma_and_unknown_codes(
    denied_action: int,
) -> None:
    auth = build_readonly_authorizer()
    assert auth(denied_action, "users", "id", "main", None) == sqlite3.SQLITE_DENY


@pytest.mark.parametrize("bad_action", [True, False, "SELECT", None])
def test_readonly_authorizer_denies_non_int_action_codes(bad_action: Any) -> None:
    auth = build_readonly_authorizer()
    assert auth(bad_action, None, None, None, None) == sqlite3.SQLITE_DENY


@pytest.mark.parametrize(
    ("arg1", "arg2"),
    [
        (None, "load_extension"),
        (None, "LOAD_EXTENSION"),
        ("Load_Extension", None),
        (None, '"load_extension"'),
        (None, "`load_extension`"),
        (None, "[load_extension]"),
    ],
)
def test_readonly_authorizer_denies_load_extension_representations(
    arg1: str | None,
    arg2: str | None,
) -> None:
    auth = build_readonly_authorizer()
    assert auth(sqlite3.SQLITE_FUNCTION, arg1, arg2, None, None) == sqlite3.SQLITE_DENY


def test_direct_write_and_pragma_attempts_denied_by_authorizer() -> None:
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT);")
        conn.set_authorizer(build_readonly_authorizer())

        for stmt in (
            "INSERT INTO users (id, name) VALUES (1, 'alice')",
            "UPDATE users SET name = 'bob' WHERE id = 1",
            "DELETE FROM users",
            "CREATE TABLE extra (x INT)",
            "DROP TABLE users",
            "PRAGMA user_version = 42",
            "ATTACH DATABASE ':memory:' AS extra_db",
            "BEGIN",
        ):
            with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
                conn.execute(stmt)
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# In-memory schema inspection tests
# ---------------------------------------------------------------------------


def test_inspect_in_memory_schema_select_join_and_index_lookup() -> None:
    schema = """
        CREATE TABLE users (id INTEGER PRIMARY KEY, email TEXT NOT NULL);
        CREATE INDEX idx_users_email ON users(email);
        CREATE TABLE orders (id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL);
    """

    scan_nodes = inspect_sqlite_query("SELECT * FROM orders", schema_sql=schema)
    assert scan_nodes
    assert all(isinstance(node, ExplainPlanNode) for node in scan_nodes)
    assert any(node.operation_type == "SCAN" and node.table_name == "orders" for node in scan_nodes)

    search_nodes = inspect_sqlite_query(
        "SELECT id FROM users WHERE email = 'a@example.com'",
        schema_sql=schema,
    )
    assert any(
        node.operation_type == "SEARCH"
        and node.table_name == "users"
        and node.index_name == "idx_users_email"
        and node.is_covering_index is True
        for node in search_nodes
    )

    join_nodes = inspect_sqlite_query(
        "SELECT u.id, o.id FROM users u JOIN orders o ON o.user_id = u.id ORDER BY o.id",
        schema_sql=schema,
    )
    assert len(join_nodes) >= 2
    assert any(node.operation_type in {"SCAN", "SEARCH"} for node in join_nodes)


def test_inspect_in_memory_supports_views_and_plan_node_types() -> None:
    schema = """
        CREATE TABLE users (id INTEGER PRIMARY KEY, email TEXT NOT NULL, age INTEGER);
        CREATE TABLE orders (id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL);
        CREATE VIEW adult_users AS SELECT id, email, age FROM users WHERE age >= 18;
    """
    view_nodes = inspect_sqlite_query(
        "SELECT id, email FROM adult_users ORDER BY age",
        schema_sql=schema,
    )
    assert view_nodes
    assert any(node.operation_type == "USE_TEMP_B_TREE" for node in view_nodes)

    compound_nodes = inspect_sqlite_query(
        "SELECT id FROM users UNION SELECT id FROM orders",
        schema_sql=schema,
    )
    assert any(node.operation_type == "COMPOUND" for node in compound_nodes)
    assert any(node.operation_type == "USE_TEMP_B_TREE" for node in compound_nodes)


def test_inspect_in_memory_supports_recursive_cte() -> None:
    sql = (
        "WITH RECURSIVE cnt(x) AS ("
        "  SELECT 1 UNION ALL SELECT x + 1 FROM cnt WHERE x < 4"
        ") SELECT x FROM cnt"
    )
    nodes = inspect_sqlite_query(sql)
    assert nodes
    assert all(isinstance(node, ExplainPlanNode) for node in nodes)
    assert any(node.operation_type == "COROUTINE" for node in nodes)


def test_inspect_in_memory_reports_syntax_and_missing_object_errors() -> None:
    schema = "CREATE TABLE users (id INTEGER PRIMARY KEY);"

    with pytest.raises(InvalidSQLError) as missing_tbl:
        inspect_sqlite_query("SELECT * FROM nonexistent", schema_sql=schema)
    assert isinstance(missing_tbl.value.__cause__, sqlite3.Error)

    with pytest.raises(InvalidSQLError) as missing_col:
        inspect_sqlite_query("SELECT nope FROM users", schema_sql=schema)
    assert isinstance(missing_col.value.__cause__, sqlite3.Error)

    with pytest.raises(InvalidSQLError) as bad_syntax:
        inspect_sqlite_query("SELECT FROM users", schema_sql=schema)
    assert isinstance(bad_syntax.value.__cause__, sqlite3.Error)

    for bad_query in (
        "SELECT id FROM users HAVING id > 0",
        "SELECT id FROM users GROUP BY 99",
        "SELECT (SELECT id, id FROM users)",
        "SELECT id FROM users WHERE id = (SELECT id, id FROM users)",
        "SELECT x'gg'",
    ):
        with pytest.raises(InvalidSQLError) as exc_info:
            inspect_sqlite_query(bad_query, schema_sql=schema)
        assert isinstance(exc_info.value.__cause__, sqlite3.Error)

    if sqlite3.sqlite_version_info >= (3, 25, 0):
        with pytest.raises(InvalidSQLError) as win_exc:
            inspect_sqlite_query(
                "SELECT ROW_NUMBER() OVER w FROM users",
                schema_sql=schema,
            )
        assert isinstance(win_exc.value.__cause__, sqlite3.Error)


def test_map_sqlite_query_error_preserves_sqlite_inspection_error_for_infra_failures() -> None:
    for infra_msg in (
        "database is locked",
        "disk I/O error",
        "unable to open database file",
        "database or disk is full",
    ):
        mapped = _map_sqlite_query_error(sqlite3.OperationalError(infra_msg))
        assert isinstance(mapped, SQLiteInspectionError)


@pytest.mark.parametrize(
    "bad_ddl",
    [
        "CREATE TRIGGER tr AFTER INSERT ON users BEGIN SELECT 1; END;",
        "CREATE TABLE t (id INT); INSERT INTO t VALUES (1);",
        "CREATE TEMP TABLE scratch (x INT);",
        "PRAGMA journal_mode=WAL;",
    ],
)
def test_inspect_rejects_prohibited_schema_ddl(bad_ddl: str) -> None:
    with pytest.raises(UnsafeSQLError):
        inspect_sqlite_query("SELECT 1", schema_sql=bad_ddl)


def test_inspect_rejects_duplicate_table_ddl_and_closes_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closed_flags: list[bool] = []
    disable_ext_calls: list[bool] = []
    real_connect = sqlite3.connect

    class _TrackingConn(sqlite3.Connection):
        def enable_load_extension(self, enabled: bool) -> None:
            disable_ext_calls.append(enabled)
            super().enable_load_extension(enabled)

        def close(self) -> None:
            closed_flags.append(True)
            super().close()

    def tracking_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        kwargs["factory"] = _TrackingConn
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", tracking_connect)

    # Success path closes connection and disables extension loading
    inspect_sqlite_query("SELECT 1")
    assert closed_flags == [True]
    assert disable_ext_calls == [False]

    # EXPLAIN failure path closes connection and disables extension loading
    with pytest.raises(InvalidSQLError):
        inspect_sqlite_query("SELECT * FROM missing_table")
    assert closed_flags == [True, True]
    assert disable_ext_calls == [False, False]

    # DDL failure path closes connection and disables extension loading
    dup_ddl = "CREATE TABLE t (id INT); CREATE TABLE t (id INT);"
    with pytest.raises(InvalidSQLError) as exc_info:
        inspect_sqlite_query("SELECT * FROM t", schema_sql=dup_ddl)
    assert isinstance(exc_info.value.__cause__, sqlite3.Error)
    assert closed_flags == [True, True, True]
    assert disable_ext_calls == [False, False, False]


def test_parse_explain_row_escaped_identifiers_and_malformed_rows() -> None:
    schema = """
        CREATE TABLE "a""b" (id INTEGER PRIMARY KEY, val TEXT);
        CREATE INDEX `i``dx` ON "a""b"(val);
    """
    nodes = inspect_sqlite_query(
        'SELECT val FROM "a""b" WHERE val = \'x\'',
        schema_sql=schema,
    )
    assert any(
        node.table_name == 'a"b' and node.index_name == "i`dx"
        for node in nodes
    )

    quoted_node = _parse_explain_row(
        (2, 0, 0, 'SCAN "a""b" USING COVERING INDEX `i``dx` (val=?)')
    )
    assert quoted_node.table_name == 'a"b'
    assert quoted_node.index_name == "i`dx"
    assert quoted_node.is_covering_index is True

    for short_row in ((), (1, 0, "SCAN t")):
        with pytest.raises(SQLiteInspectionError):
            _parse_explain_row(short_row)

    for bad_row in (
        ("not_int", 0, 0, "SCAN t"),
        (1, "not_int", 0, "SCAN t"),
        (None, 0, 0, "SCAN t"),
    ):
        with pytest.raises(SQLiteInspectionError) as exc_info:
            _parse_explain_row(bad_row)
        assert isinstance(exc_info.value.__cause__, (TypeError, ValueError))

    for bad_flag_or_detail in (
        (True, 0, 0, "SCAN t"),
        (1, False, 0, "SCAN t"),
        (1, 0, 0, "   "),
        (1, 0, 0, None),
    ):
        with pytest.raises(SQLiteInspectionError):
            _parse_explain_row(bad_flag_or_detail)


def test_inspect_rejects_both_schema_and_db_path(tmp_path: Path) -> None:
    db_file = tmp_path / "existing.db"
    _create_sample_db(db_file)
    with pytest.raises(SQLiteInspectionError, match="not both"):
        inspect_sqlite_query(
            "SELECT * FROM users",
            schema_sql="CREATE TABLE users (id INT);",
            db_path=db_file,
        )


# ---------------------------------------------------------------------------
# Existing database (mode=ro) tests
# ---------------------------------------------------------------------------


def test_inspect_existing_database_with_spaces_and_special_chars(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "folder with spaces #1" / "my test db.sqlite"
    _create_sample_db(db_file)

    nodes = inspect_sqlite_query(
        "SELECT id FROM users WHERE email = 'a@example.com'",
        db_path=db_file,
    )
    assert any(
        node.operation_type == "SEARCH" and node.index_name == "idx_users_email"
        for node in nodes
    )


def test_inspect_existing_database_opens_mode_ro_and_rejects_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_file = tmp_path / "ro_check.db"
    _create_sample_db(db_file)

    connect_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    real_connect = sqlite3.connect

    def spy_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        connect_calls.append((args, dict(kwargs)))
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", spy_connect)

    inspect_sqlite_query("SELECT * FROM users", db_path=db_file)
    assert len(connect_calls) == 1
    uri_arg = connect_calls[0][0][0]
    assert isinstance(uri_arg, str)
    assert uri_arg.startswith("file:")
    assert uri_arg.endswith("?mode=ro")
    assert connect_calls[0][1].get("uri") is True

    # Independently confirm a mode=ro connection refuses writes at the SQLite level
    ro_conn = real_connect(uri_arg, uri=True)
    try:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            ro_conn.execute("INSERT INTO users (id, email, age) VALUES (2, 'b@x.com', 20)")
    finally:
        ro_conn.close()


def test_inspect_existing_database_missing_dir_and_corrupt_file(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.db"
    with pytest.raises(SQLiteInspectionError, match="not found"):
        inspect_sqlite_query("SELECT 1", db_path=missing)
    assert not missing.exists()

    directory_path = tmp_path / "a_dir"
    directory_path.mkdir()
    with pytest.raises(SQLiteInspectionError, match="regular file"):
        inspect_sqlite_query("SELECT 1", db_path=directory_path)

    not_a_db = tmp_path / "plain.txt"
    not_a_db.write_text("this is not a sqlite database", encoding="utf-8")
    with pytest.raises(SQLiteInspectionError, match="not a valid readable SQLite database"):
        inspect_sqlite_query("SELECT * FROM users", db_path=not_a_db)

    for bad_db_path in ("", "   ", 123):
        with pytest.raises(SQLiteInspectionError):
            inspect_sqlite_query("SELECT 1", db_path=bad_db_path)  # type: ignore[arg-type]


def test_inspect_existing_database_via_symlink(tmp_path: Path) -> None:
    target_db = tmp_path / "target.db"
    _create_sample_db(target_db)
    link_db = tmp_path / "link.db"
    try:
        link_db.symlink_to(target_db)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"Symlink creation unavailable in this environment: {exc}")

    nodes = inspect_sqlite_query("SELECT * FROM users", db_path=link_db)
    assert nodes
    assert any(node.table_name == "users" for node in nodes)

    broken_link = tmp_path / "broken_link.db"
    missing_target = tmp_path / "nonexistent_target.db"
    try:
        broken_link.symlink_to(missing_target)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"Symlink creation unavailable in this environment: {exc}")

    with pytest.raises(SQLiteInspectionError, match="not found"):
        inspect_sqlite_query("SELECT * FROM users", db_path=broken_link)


def test_authorizer_remains_active_as_second_layer_during_inspection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_file = tmp_path / "auth_layer.db"
    _create_sample_db(db_file)

    # Simulate bypassing pre-flight validation to prove runtime authorizer enforces safety
    monkeypatch.setattr(
        "sql_assistant.sqlite_inspector.validate_read_only_sql",
        lambda s: s,
    )
    with pytest.raises(UnsafeSQLError, match="authorizer"):
        inspect_sqlite_query("PRAGMA table_info(users)", db_path=db_file)


# ---------------------------------------------------------------------------
# Proof that original SELECT is never executed
# ---------------------------------------------------------------------------


def test_original_select_is_never_executed_using_side_effect_udf(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_file = tmp_path / "udf_proof.db"
    _create_sample_db(db_file, with_rows=True)

    udf_invocations: list[Any] = []
    real_connect = sqlite3.connect

    def boom_udf(value: Any) -> Any:
        udf_invocations.append(value)
        raise RuntimeError("Side-effecting UDF must never be invoked during inspection!")

    def connect_with_udf(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        conn = real_connect(*args, **kwargs)
        conn.create_function("boom", 1, boom_udf)
        return conn

    monkeypatch.setattr(sqlite3, "connect", connect_with_udf)

    nodes = inspect_sqlite_query(
        "SELECT boom(id) FROM users WHERE email = 'a@example.com'",
        db_path=db_file,
    )
    assert nodes
    assert udf_invocations == []


# ---------------------------------------------------------------------------
# General input & configuration validation tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bad_sql", "expected_exc"),
    [
        ("", InvalidSQLError),
        ("   ", InvalidSQLError),
        ("SELECT 'unterminated", InvalidSQLError),
        ("DELETE FROM users", UnsafeSQLError),
        ("SELECT 1; DROP TABLE users;", UnsafeSQLError),
        ("WITH c AS (SELECT 1) UPDATE users SET age = 1", UnsafeSQLError),
    ],
)
def test_inspect_rejects_empty_malformed_and_unsafe_queries(
    bad_sql: str,
    expected_exc: type[Exception],
) -> None:
    with pytest.raises(expected_exc):
        inspect_sqlite_query(bad_sql)


@pytest.mark.parametrize("bad_timeout", [0, -1.0, True, float("nan"), float("inf")])
def test_inspect_rejects_invalid_timeout_seconds(bad_timeout: Any) -> None:
    with pytest.raises(ConfigurationError):
        inspect_sqlite_query("SELECT 1", timeout_seconds=bad_timeout)
