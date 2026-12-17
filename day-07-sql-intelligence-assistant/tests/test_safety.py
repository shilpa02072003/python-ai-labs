"""Offline unit tests for read-only SQL and schema DDL safety validation."""

from __future__ import annotations

import pytest

from sql_assistant.exceptions import InvalidSQLError, UnsafeSQLError
from sql_assistant.safety import validate_read_only_sql, validate_schema_ddl


def test_validate_read_only_sql_allows_select_and_trailing_semicolon() -> None:
    assert validate_read_only_sql("SELECT id, name FROM users") == "SELECT id, name FROM users"
    assert (
        validate_read_only_sql("  SELECT id FROM users;  ")
        == "SELECT id FROM users"
    )
    assert (
        validate_read_only_sql("-- lead\nEXPLAIN QUERY PLAN SELECT 1; -- trail")
        == "SELECT 1"
    )


def test_validate_read_only_sql_allows_case_expressions_and_compound_selects() -> None:
    sql = (
        "SELECT CASE WHEN status = 'ok' THEN 1 ELSE 0 END AS flag FROM orders "
        "UNION ALL SELECT 1"
    )
    assert validate_read_only_sql(sql) == sql


def test_validate_read_only_sql_allows_with_and_nested_ctes() -> None:
    sql = (
        "WITH base AS (SELECT id, user_id FROM orders), "
        "nested AS (WITH inner_cte AS (SELECT id FROM base) SELECT id FROM inner_cte) "
        "SELECT id FROM nested"
    )
    assert validate_read_only_sql(sql) == sql

    recursive_sql = (
        "WITH RECURSIVE seq(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM seq WHERE n < 5) "
        "SELECT n FROM seq"
    )
    assert validate_read_only_sql(recursive_sql) == recursive_sql

    mat_sql = "WITH c AS MATERIALIZED (SELECT 1 AS x) SELECT x FROM c"
    assert validate_read_only_sql(mat_sql) == mat_sql

    not_mat_sql = "WITH c AS NOT MATERIALIZED (SELECT 1 AS x) SELECT x FROM c"
    assert validate_read_only_sql(not_mat_sql) == not_mat_sql


def test_validate_read_only_sql_allows_harmless_load_extension_literals_and_columns() -> None:
    for sql in (
        "SELECT 'load_extension(''evil.dll'')' AS txt",
        'SELECT "load_extension" FROM settings',
        "SELECT load_extension_enabled FROM settings",
    ):
        assert validate_read_only_sql(sql) == sql


def test_validate_read_only_sql_ignores_dangerous_keywords_in_literals_comments_and_idents() -> None:
    sql = (
        "SELECT 'DROP TABLE users; DELETE FROM orders; INSERT INTO x VALUES (1)' AS note, "
        '"delete", `update`, [pragma] '
        "FROM \"drop\" /* ALTER TABLE users; ATTACH DATABASE 'x' AS y */ "
        "-- VACUUM; PRAGMA writable_schema=ON;"
    )
    expected = (
        "SELECT 'DROP TABLE users; DELETE FROM orders; INSERT INTO x VALUES (1)' AS note, "
        '"delete", `update`, [pragma] FROM "drop"'
    )
    assert validate_read_only_sql(sql) == expected


@pytest.mark.parametrize(
    "stacked_sql",
    [
        "SELECT 1; SELECT 2",
        "SELECT 1; DROP TABLE users;",
        "SELECT 1;;",
        "; SELECT 1",
    ],
)
def test_validate_read_only_sql_rejects_stacked_statements(stacked_sql: str) -> None:
    with pytest.raises(UnsafeSQLError):
        validate_read_only_sql(stacked_sql)


@pytest.mark.parametrize(
    "unsafe_sql",
    [
        "INSERT INTO users (name) VALUES ('a')",
        "UPDATE users SET name = 'a' WHERE id = 1",
        "DELETE FROM users WHERE id = 1",
        "REPLACE INTO users (id, name) VALUES (1, 'a')",
        "MERGE INTO target USING src ON target.id = src.id WHEN MATCHED THEN DELETE",
        "CREATE TABLE evil (id INT)",
        "DROP TABLE users",
        "ALTER TABLE users ADD COLUMN x TEXT",
        "TRUNCATE TABLE users",
        "ATTACH DATABASE 'other.db' AS other",
        "DETACH DATABASE other",
        "VACUUM",
        "REINDEX",
        "PRAGMA table_info(users)",
        "BEGIN TRANSACTION",
        "COMMIT",
        "ROLLBACK",
        "SAVEPOINT sp1",
        "RELEASE sp1",
        "ANALYZE",
        "VALUES (1, 2)",
        "SELECT 1 UNION VALUES (2)",
        "SELECT * FROM (SELECT 1 UNION VALUES (2))",
        "SELECT * FROM t WHERE id IN (SELECT 1 EXCEPT VALUES (2))",
        "WITH c AS (SELECT 1 INTERSECT VALUES (2)) SELECT * FROM c",
        "SELECT load_extension('evil.dll')",
        'SELECT "load_extension"(\'evil.dll\')',
        "SELECT `load_extension`('evil.dll')",
        "SELECT [load_extension]('evil.dll')",
        "SELECT load_extension /* bypass attempt */ ('evil.dll')",
        "EXPLAIN DROP TABLE users",
    ],
)
def test_validate_read_only_sql_rejects_non_select_and_destructive_statements(
    unsafe_sql: str,
) -> None:
    with pytest.raises(UnsafeSQLError):
        validate_read_only_sql(unsafe_sql)


@pytest.mark.parametrize(
    "with_write_sql",
    [
        "WITH cte AS (SELECT 1) DELETE FROM users",
        "WITH cte AS (SELECT 1) INSERT INTO users VALUES (1)",
        "WITH cte AS (SELECT 1) UPDATE users SET name = 'x'",
        "WITH cte AS (SELECT 1) REPLACE INTO users VALUES (1, 'x')",
        "WITH cte AS (DELETE FROM users RETURNING id) SELECT * FROM cte",
        "WITH cte AS (INSERT INTO logs VALUES ('x') RETURNING id) SELECT * FROM cte",
        "WITH cte AS (UPDATE users SET a = 1 RETURNING id) SELECT * FROM cte",
        "WITH /* comment */ c AS (SELECT 1) /* comment */ DROP TABLE users",
        "WITH a AS (WITH b AS (DELETE FROM users RETURNING 1) SELECT * FROM b) SELECT * FROM a",
    ],
)
def test_validate_read_only_sql_rejects_with_modifying_statements(
    with_write_sql: str,
) -> None:
    with pytest.raises(UnsafeSQLError):
        validate_read_only_sql(with_write_sql)


@pytest.mark.parametrize(
    "malformed_sql",
    [
        "",
        "   \n\t ",
        "-- only comment",
        "/* only block comment */",
        "EXPLAIN",
        "EXPLAIN QUERY PLAN",
        "SELECT (1",
        "SELECT 1)",
        "WITH cte AS (SELECT 1)",
        "WITH cte AS () SELECT 1",
        "WITH c AS NOT (SELECT 1) SELECT * FROM c",
        "WITH c AS NOT MATERIALIZED",
        "WITH c AS INVALID (SELECT 1) SELECT * FROM c",
        "SELECT 'unterminated",
    ],
)
def test_validate_read_only_sql_rejects_empty_and_malformed_sql(
    malformed_sql: str,
) -> None:
    with pytest.raises((InvalidSQLError, UnsafeSQLError)):
        validate_read_only_sql(malformed_sql)


def test_validate_schema_ddl_allows_multiple_valid_ddl_statements() -> None:
    ddl = """
        -- Users table
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY,
            email TEXT NOT NULL DEFAULT 'DROP TABLE; -- safe literal'
        );
        CREATE TABLE orders (
            id INTEGER PRIMARY KEY,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE ON UPDATE NO ACTION
        ) STRICT;
        CREATE INDEX idx_orders_user_id ON orders(user_id);
        CREATE UNIQUE INDEX IF NOT EXISTS idx_users_email ON users(email);
        CREATE VIEW active_orders AS SELECT id, user_id FROM orders;
        CREATE TABLE items_strict (id INTEGER PRIMARY KEY) STRICT;
        CREATE TABLE items_without (id INTEGER PRIMARY KEY) WITHOUT ROWID;
        CREATE TABLE items_both_a (id INTEGER PRIMARY KEY) STRICT, WITHOUT ROWID;
        CREATE TABLE items_both_b (id INTEGER PRIMARY KEY) WITHOUT ROWID, STRICT;
        CREATE INDEX idx_orders_active ON orders(user_id) WHERE status = 'paid' AND total > -5;
        CREATE INDEX idx_users_email_present ON users(email) WHERE LOWER(email) IS NOT NULL;
        CREATE INDEX idx_orders_unarchived ON orders(id) WHERE NOT archived;
    """
    statements = validate_schema_ddl(ddl)
    assert len(statements) == 12
    assert statements[0].startswith("CREATE TABLE IF NOT EXISTS users")
    assert statements[1].startswith("CREATE TABLE orders")
    assert statements[2].startswith("CREATE INDEX idx_orders_user_id")
    assert statements[3].startswith("CREATE UNIQUE INDEX IF NOT EXISTS idx_users_email")
    assert statements[4].startswith("CREATE VIEW active_orders")
    assert statements[5].endswith("STRICT")
    assert statements[6].endswith("WITHOUT ROWID")
    assert statements[7].endswith("STRICT, WITHOUT ROWID")
    assert statements[8].endswith("WITHOUT ROWID, STRICT")


@pytest.mark.parametrize(
    "unsafe_ddl",
    [
        "CREATE TRIGGER tr AFTER INSERT ON users BEGIN DELETE FROM users; END;",
        "CREATE VIRTUAL TABLE docs USING fts5(body);",
        "CREATE TEMP TABLE scratch (x INT);",
        "CREATE TEMPORARY VIEW v AS SELECT 1;",
        "CREATE TABLE temp.users (id INT);",
        "CREATE VIEW evil_view AS DELETE FROM users;",
        "CREATE TABLE users (id INT); INSERT INTO users VALUES (1);",
        "CREATE TABLE users (id INT); DROP TABLE users;",
        "CREATE TABLE users (id INT); ALTER TABLE users ADD COLUMN x TEXT;",
        "CREATE TABLE users (id INT); PRAGMA journal_mode=WAL;",
        "CREATE TABLE users (id INT); ATTACH DATABASE 'x.db' AS x;",
        "CREATE TABLE t AS SELECT 1;",
        "CREATE /* c */ TRIGGER tr BEFORE DELETE ON users BEGIN SELECT 1; END;",
        "SELECT 1;",
    ],
)
def test_validate_schema_ddl_rejects_disallowed_statements(unsafe_ddl: str) -> None:
    with pytest.raises((UnsafeSQLError, InvalidSQLError)):
        validate_schema_ddl(unsafe_ddl)


@pytest.mark.parametrize(
    "malformed_ddl",
    [
        "",
        "   ",
        "-- comment only",
        ";",
        "CREATE TABLE users (id INT);;",
        "CREATE TABLE users ();",
        "CREATE TABLE users (id INT",
        "CREATE INDEX idx ON users ();",
        "CREATE INDEX idx_missing_on users(id);",
        "CREATE TABLE t (id INT) ROWID;",
        "CREATE TABLE t (id INT) WITHOUT;",
        "CREATE TABLE t (id INT) ,;",
        "CREATE TABLE t (id INT) , STRICT;",
        "CREATE TABLE t (id INT) STRICT,;",
        "CREATE TABLE t (id INT) WITHOUT ROWID,;",
        "CREATE TABLE t (id INT) STRICT, STRICT;",
        "CREATE TABLE t (id INT) WITHOUT ROWID, WITHOUT ROWID;",
        "CREATE TABLE t (id INT) STRICT WITHOUT ROWID;",
        "CREATE INDEX idx ON users(id) WHERE (SELECT 1);",
        "CREATE INDEX idx ON users(id) WHERE WITH c AS (SELECT 1) 1;",
        "CREATE INDEX idx ON users(id) WHERE VALUES (1);",
        "CREATE INDEX idx ON users(id) WHERE active =;",
        "CREATE INDEX idx ON users(id) WHERE AND active = 1;",
        "CREATE INDEX idx ON users(id) WHERE active AND;",
        "CREATE INDEX idx ON users(id) WHERE ();",
    ],
)
def test_validate_schema_ddl_rejects_empty_and_malformed_boundaries(
    malformed_ddl: str,
) -> None:
    with pytest.raises((InvalidSQLError, UnsafeSQLError)):
        validate_schema_ddl(malformed_ddl)
