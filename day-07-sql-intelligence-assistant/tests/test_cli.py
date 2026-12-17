"""Offline CLI integration tests for app/main.py."""

from __future__ import annotations

import io
import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from app.main import (
    EXIT_OPERATIONAL_ERROR,
    EXIT_SQL_REJECTED,
    EXIT_SUCCESS,
    EXIT_USAGE_ERROR,
    run_cli,
)


def _create_sample_db(db_file: Path) -> None:
    conn = sqlite3.connect(str(db_file))
    try:
        conn.execute(
            "CREATE TABLE users (id INTEGER PRIMARY KEY, email TEXT NOT NULL);"
        )
        conn.execute("CREATE INDEX idx_users_email ON users(email);")
        conn.execute(
            "INSERT INTO users (id, email) VALUES (1, 'alice@example.com');"
        )
        conn.commit()
    finally:
        conn.close()


def test_cli_positional_sql_and_schema_json_output(tmp_path: Path) -> None:
    schema_file = tmp_path / "schema.sql"
    schema_file.write_text(
        "CREATE TABLE orders (id INTEGER PRIMARY KEY, total REAL);",
        encoding="utf-8",
    )
    stdout = io.StringIO()
    stderr = io.StringIO()

    code = run_cli(
        [
            "SELECT * FROM orders ORDER BY total",
            "--schema",
            str(schema_file),
            "--mock",
            "--json",
        ],
        stdout=stdout,
        stderr=stderr,
    )
    assert code == EXIT_SUCCESS
    assert stderr.getvalue() == ""
    payload = json.loads(stdout.getvalue())
    assert payload["ai_status"] == "success"
    assert payload["ai_explanation"]["ai_sql_executed"] is False
    assert payload["deterministic"]["execution_mode"] == "EXPLAIN_QUERY_PLAN_ONLY"
    assert {f["rule_id"] for f in payload["deterministic"]["findings"]} >= {
        "SQL001",
        "SQL002",
    }


def test_cli_file_input_db_path_no_ai_and_output_file(tmp_path: Path) -> None:
    sql_file = tmp_path / "query.sql"
    sql_file.write_text(
        "SELECT id FROM users WHERE email = 'alice@example.com'",
        encoding="utf-8",
    )
    db_file = tmp_path / "app.db"
    _create_sample_db(db_file)
    out_file = tmp_path / "reports" / "report.txt"

    stdout = io.StringIO()
    stderr = io.StringIO()
    code = run_cli(
        [
            "--file",
            str(sql_file),
            "--db",
            str(db_file),
            "--no-ai",
            "--output",
            str(out_file),
        ],
        stdout=stdout,
        stderr=stderr,
    )
    assert code == EXIT_SUCCESS
    assert stderr.getvalue() == ""
    assert out_file.exists()
    text = out_file.read_text(encoding="utf-8")
    assert text == stdout.getvalue()
    assert "AI Status       : skipped" in text
    assert "SQL004" in text


def test_cli_stdin_input_works_offline() -> None:
    stdin = io.StringIO("SELECT 1;")
    stdout = io.StringIO()
    stderr = io.StringIO()

    code = run_cli(
        ["--stdin", "--mock", "--json"],
        stdin=stdin,
        stdout=stdout,
        stderr=stderr,
    )
    assert code == EXIT_SUCCESS
    assert stderr.getvalue() == ""
    payload = json.loads(stdout.getvalue())
    assert payload["deterministic"]["normalized_sql"] == "SELECT 1"


def test_cli_provider_failure_preserves_deterministic_output_and_exits_operational_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_file = tmp_path / "ro.db"
    _create_sample_db(db_file)

    import urllib.error

    def fail_urlopen(*args: Any, **kwargs: Any) -> Any:
        raise urllib.error.URLError("Connection refused")

    monkeypatch.setattr("urllib.request.urlopen", fail_urlopen)

    stdout = io.StringIO()
    stderr = io.StringIO()
    code = run_cli(
        [
            "SELECT * FROM users",
            "--db",
            str(db_file),
            "--provider",
            "ollama",
            "--json",
        ],
        stdout=stdout,
        stderr=stderr,
    )
    assert code == EXIT_OPERATIONAL_ERROR
    assert "AI explanation failed" in stderr.getvalue()
    payload = json.loads(stdout.getvalue())
    assert payload["ai_status"] == "failed"
    assert payload["ai_explanation"] is None
    assert "ProviderConnectionError" in payload["ai_error"]
    assert any(f["rule_id"] == "SQL001" for f in payload["deterministic"]["findings"])


@pytest.mark.parametrize(
    "bad_argv",
    [
        [],
        ["SELECT 1", "--file", "q.sql"],
        ["SELECT 1", "--stdin"],
        ["--file", "q.sql", "--stdin"],
        ["SELECT 1", "--schema", "s.sql", "--db", "d.db"],
        ["SELECT 1", "--mock", "--provider", "ollama"],
    ],
)
def test_cli_rejects_missing_or_conflicting_arguments_with_exit_2(
    bad_argv: list[str],
) -> None:
    stdout = io.StringIO()
    stderr = io.StringIO()
    code = run_cli(bad_argv, stdout=stdout, stderr=stderr)
    assert code == EXIT_USAGE_ERROR
    assert "error:" in stderr.getvalue().lower()


@pytest.mark.parametrize(
    "bad_sql",
    [
        "DROP TABLE users",
        "DELETE FROM users",
        "WITH c AS (SELECT 1) UPDATE users SET email = 'x'",
        "SELECT 'unterminated",
        "SELECT * FROM missing_table",
    ],
)
def test_cli_rejects_unsafe_or_invalid_sql_with_exit_3(bad_sql: str) -> None:
    stdout = io.StringIO()
    stderr = io.StringIO()
    code = run_cli([bad_sql, "--mock"], stdout=stdout, stderr=stderr)
    assert code == EXIT_SQL_REJECTED
    assert stdout.getvalue() == ""
    assert "sql error" in stderr.getvalue().lower()


def test_cli_prevents_output_from_overwriting_input_schema_or_db(tmp_path: Path) -> None:
    sql_file = tmp_path / "query.sql"
    sql_file.write_text("SELECT 1", encoding="utf-8")
    schema_file = tmp_path / "schema.sql"
    schema_file.write_text("CREATE TABLE t (id INTEGER PRIMARY KEY);", encoding="utf-8")
    db_file = tmp_path / "existing.db"
    _create_sample_db(db_file)

    # Cannot overwrite SQL input file
    stderr = io.StringIO()
    assert (
        run_cli(
            ["--file", str(sql_file), "--no-ai", "--output", str(sql_file)],
            stdout=io.StringIO(),
            stderr=stderr,
        )
        == EXIT_OPERATIONAL_ERROR
    )
    assert "refusing to overwrite" in stderr.getvalue().lower()
    assert sql_file.read_text(encoding="utf-8") == "SELECT 1"

    # Cannot overwrite schema file
    stderr = io.StringIO()
    assert (
        run_cli(
            ["SELECT * FROM t", "--schema", str(schema_file), "--no-ai", "--output", str(schema_file)],
            stdout=io.StringIO(),
            stderr=stderr,
        )
        == EXIT_OPERATIONAL_ERROR
    )
    assert "refusing to overwrite" in stderr.getvalue().lower()

    # Cannot overwrite existing SQLite DB file
    db_bytes_before = db_file.read_bytes()
    stderr = io.StringIO()
    assert (
        run_cli(
            ["SELECT * FROM users", "--db", str(db_file), "--no-ai", "--output", str(db_file)],
            stdout=io.StringIO(),
            stderr=stderr,
        )
        == EXIT_OPERATIONAL_ERROR
    )
    assert "refusing to overwrite" in stderr.getvalue().lower()
    assert db_file.read_bytes() == db_bytes_before


def test_cli_handles_missing_files_directory_output_and_write_os_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stderr = io.StringIO()
    assert (
        run_cli(["--file", str(tmp_path / "missing.sql"), "--no-ai"], stdout=io.StringIO(), stderr=stderr)
        == EXIT_OPERATIONAL_ERROR
    )

    out_dir = tmp_path / "dir_target"
    out_dir.mkdir()
    stderr = io.StringIO()
    assert (
        run_cli(["SELECT 1", "--no-ai", "--output", str(out_dir)], stdout=io.StringIO(), stderr=stderr)
        == EXIT_OPERATIONAL_ERROR
    )

    out_file = tmp_path / "report.json"

    def fail_write_text(self: Path, *args: Any, **kwargs: Any) -> int:
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_text", fail_write_text)
    stderr = io.StringIO()
    assert (
        run_cli(["SELECT 1", "--no-ai", "--output", str(out_file)], stdout=io.StringIO(), stderr=stderr)
        == EXIT_OPERATIONAL_ERROR
    )
    assert "failed to write output file" in stderr.getvalue().lower()


def test_cli_never_executes_original_select_udf(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_file = tmp_path / "cli_udf.db"
    _create_sample_db(db_file)

    udf_calls: list[Any] = []
    real_connect = sqlite3.connect

    def boom_udf(val: Any) -> Any:
        udf_calls.append(val)
        raise RuntimeError("CLI must never execute SELECT!")

    def connect_with_udf(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        conn = real_connect(*args, **kwargs)
        conn.create_function("boom", 1, boom_udf)
        return conn

    monkeypatch.setattr(sqlite3, "connect", connect_with_udf)

    stdout = io.StringIO()
    stderr = io.StringIO()
    code = run_cli(
        ["SELECT boom(id) FROM users", "--db", str(db_file), "--mock", "--json"],
        stdout=stdout,
        stderr=stderr,
    )
    assert code == EXIT_SUCCESS
    assert udf_calls == []
    assert json.loads(stdout.getvalue())["ai_explanation"]["ai_sql_executed"] is False
