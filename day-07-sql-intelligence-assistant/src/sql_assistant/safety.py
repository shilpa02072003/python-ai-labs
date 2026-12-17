"""Conservative token-aware SQL read-only and schema DDL safety validation.

Note: This validator is a pre-flight lexical/structural gate only. It does NOT
alone make SQL execution safe—runtime enforcement (read-only SQLite URI mode,
disabled extension loading, EXPLAIN QUERY PLAN only, and sqlite3.set_authorizer)
is layered on top in Phase 3.
"""

from __future__ import annotations

from collections.abc import Sequence

from .exceptions import InvalidSQLError, UnsafeSQLError
from .models import SQLToken
from .sql_tokenizer import _unquote_identifier, tokenize_sql

PROHIBITED_READ_ONLY_KEYWORDS: frozenset[str] = frozenset(
    {
        "INSERT",
        "UPDATE",
        "DELETE",
        "REPLACE",
        "MERGE",
        "UPSERT",
        "CREATE",
        "DROP",
        "ALTER",
        "TRUNCATE",
        "ATTACH",
        "DETACH",
        "VACUUM",
        "REINDEX",
        "PRAGMA",
        "BEGIN",
        "COMMIT",
        "ROLLBACK",
        "SAVEPOINT",
        "RELEASE",
        "ANALYZE",
        "TRIGGER",
        "EXPLAIN",
        "RETURNING",
    }
)

_PROHIBITED_DDL_KEYWORDS: frozenset[str] = frozenset(
    {
        "INSERT",
        "UPDATE",
        "DELETE",
        "REPLACE",
        "MERGE",
        "UPSERT",
        "DROP",
        "ALTER",
        "TRUNCATE",
        "ATTACH",
        "DETACH",
        "VACUUM",
        "REINDEX",
        "PRAGMA",
        "BEGIN",
        "COMMIT",
        "ROLLBACK",
        "SAVEPOINT",
        "RELEASE",
        "ANALYZE",
        "TRIGGER",
        "VIRTUAL",
        "TEMP",
        "TEMPORARY",
        "EXPLAIN",
        "RETURNING",
    }
)

_SET_OPERATORS: frozenset[str] = frozenset({"UNION", "INTERSECT", "EXCEPT"})


def _is_word(token: SQLToken, keyword: str | None = None) -> bool:
    if token.kind != "WORD":
        return False
    if keyword is None:
        return True
    return token.value.upper() == keyword


def _is_symbol(token: SQLToken, symbol: str | None = None) -> bool:
    if token.kind != "SYMBOL":
        return False
    if symbol is None:
        return True
    return token.value == symbol


def _slice_sql(raw_sql: str, tokens: Sequence[SQLToken]) -> str:
    start = tokens[0].position
    last = tokens[-1]
    end = last.position + len(last.value)
    return raw_sql[start:end]


def _find_matching_paren(tokens: Sequence[SQLToken], open_idx: int) -> int:
    depth = 0
    for idx in range(open_idx, len(tokens)):
        if _is_symbol(tokens[idx], "("):
            depth += 1
        elif _is_symbol(tokens[idx], ")"):
            depth -= 1
            if depth == 0:
                return idx
    raise InvalidSQLError(
        f"Unbalanced '(' starting at position {tokens[open_idx].position}."
    )


def _check_balanced_parens(tokens: Sequence[SQLToken]) -> None:
    depth = 0
    for tok in tokens:
        if _is_symbol(tok, "("):
            depth += 1
        elif _is_symbol(tok, ")"):
            depth -= 1
            if depth < 0:
                raise InvalidSQLError(
                    f"Unexpected ')' at position {tok.position}."
                )
    if depth != 0:
        raise InvalidSQLError("Unbalanced parentheses in SQL input.")


def _reject_prohibited_keywords(
    tokens: Sequence[SQLToken],
    prohibited: frozenset[str],
    *,
    allow_fk_on_actions: bool = False,
) -> None:
    n = len(tokens)
    for i, tok in enumerate(tokens):
        if (
            tok.kind in {"WORD", "QUOTED_IDENT"}
            and _unquote_identifier(tok).upper() == "LOAD_EXTENSION"
            and i + 1 < n
            and _is_symbol(tokens[i + 1], "(")
        ):
            raise UnsafeSQLError("Extension loading functions are prohibited.")
        if tok.kind != "WORD":
            continue
        upper = tok.value.upper()
        if upper in prohibited:
            if (
                allow_fk_on_actions
                and upper in {"DELETE", "UPDATE"}
                and i > 0
                and _is_word(tokens[i - 1], "ON")
            ):
                continue
            raise UnsafeSQLError(
                f"Prohibited SQL keyword '{upper}' is not allowed."
            )


def _strip_single_trailing_semicolon(
    code_tokens: Sequence[SQLToken],
) -> list[SQLToken]:
    tokens = list(code_tokens)
    if not tokens:
        raise InvalidSQLError("SQL input contains no executable statements.")

    for idx, tok in enumerate(tokens):
        if _is_symbol(tok, ";") and idx < len(tokens) - 1:
            raise UnsafeSQLError(
                "Stacked or multiple SQL statements are not allowed."
            )

    if _is_symbol(tokens[-1], ";"):
        tokens.pop()
    if not tokens:
        raise InvalidSQLError("SQL input contains no executable statements.")
    return tokens


def _strip_optional_explain(tokens: Sequence[SQLToken]) -> list[SQLToken]:
    if not tokens or not _is_word(tokens[0], "EXPLAIN"):
        return list(tokens)
    idx = 1
    if (
        idx + 1 < len(tokens)
        and _is_word(tokens[idx], "QUERY")
        and _is_word(tokens[idx + 1], "PLAN")
    ):
        idx += 2
    remaining = list(tokens[idx:])
    if not remaining:
        raise InvalidSQLError("EXPLAIN must be followed by a SELECT statement.")
    return remaining


def _validate_read_only_tokens(tokens: Sequence[SQLToken]) -> None:
    """Conservatively verify tokens represent a single read-only SELECT or WITH..SELECT."""
    if not tokens:
        raise InvalidSQLError("SQL query must not be empty.")

    _check_balanced_parens(tokens)
    _reject_prohibited_keywords(tokens, PROHIBITED_READ_ONLY_KEYWORDS)

    first = tokens[0]
    if not _is_word(first):
        raise UnsafeSQLError(
            "Only top-level SELECT or WITH ... SELECT statements are permitted."
        )

    lead = first.value.upper()
    if lead == "WITH":
        main_idx = _validate_with_ctes(tokens)
        main_tokens = tokens[main_idx:]
    elif lead == "SELECT":
        main_tokens = tokens
    else:
        raise UnsafeSQLError(
            f"Unsupported or non-read-only statement '{lead}'. Only SELECT is permitted."
        )

    _validate_select_compound_chain(main_tokens)


def _validate_with_ctes(tokens: Sequence[SQLToken]) -> int:
    """Validate WITH [RECURSIVE] CTE bodies recursively and return main query start index."""
    n = len(tokens)
    idx = 1
    if idx < n and _is_word(tokens[idx], "RECURSIVE"):
        idx += 1

    if idx >= n:
        raise InvalidSQLError("Incomplete WITH clause.")

    cte_count = 0
    while idx < n:
        name_tok = tokens[idx]
        if name_tok.kind not in {"WORD", "QUOTED_IDENT"}:
            raise InvalidSQLError(
                f"Expected CTE name at position {name_tok.position}."
            )
        idx += 1

        # Optional column list: cte_name(c1, c2)
        if idx < n and _is_symbol(tokens[idx], "("):
            idx = _find_matching_paren(tokens, idx) + 1

        if idx >= n or not _is_word(tokens[idx], "AS"):
            raise InvalidSQLError("Expected AS in WITH CTE definition.")
        idx += 1

        if idx < n and _is_word(tokens[idx], "NOT"):
            if idx + 1 >= n or not _is_word(tokens[idx + 1], "MATERIALIZED"):
                raise InvalidSQLError(
                    "Invalid CTE modifier: NOT must be followed by MATERIALIZED."
                )
            idx += 2
        elif idx < n and _is_word(tokens[idx], "MATERIALIZED"):
            idx += 1

        if idx >= n or not _is_symbol(tokens[idx], "("):
            raise InvalidSQLError("Expected '(' opening WITH CTE body.")
        close_idx = _find_matching_paren(tokens, idx)

        cte_body = tokens[idx + 1 : close_idx]
        if not cte_body:
            raise InvalidSQLError("WITH CTE body must not be empty.")
        _validate_read_only_tokens(cte_body)

        cte_count += 1
        idx = close_idx + 1

        if idx < n and _is_symbol(tokens[idx], ","):
            idx += 1
            if idx >= n:
                raise InvalidSQLError("Trailing comma in WITH CTE list.")
            continue
        break

    if cte_count == 0 or idx >= n:
        raise UnsafeSQLError(
            "WITH clause must conclude with a top-level SELECT statement."
        )

    if not _is_word(tokens[idx], "SELECT"):
        found = tokens[idx].value.upper() if _is_word(tokens[idx]) else tokens[idx].value
        raise UnsafeSQLError(
            f"WITH clause must precede a SELECT statement, found '{found}'."
        )
    return idx


def _validate_select_compound_chain(tokens: Sequence[SQLToken]) -> None:
    """Verify top-level statement starts with SELECT and compound branches are SELECT."""
    if not tokens or not _is_word(tokens[0], "SELECT"):
        raise UnsafeSQLError("Top-level query must be a SELECT statement.")

    n = len(tokens)
    for i, tok in enumerate(tokens):
        if _is_word(tok) and tok.value.upper() in _SET_OPERATORS:
            next_idx = i + 1
            if (
                tok.value.upper() == "UNION"
                and next_idx < n
                and _is_word(tokens[next_idx], "ALL")
            ):
                next_idx += 1
            if next_idx >= n or not _is_word(tokens[next_idx], "SELECT"):
                raise UnsafeSQLError(
                    f"Compound operator '{tok.value.upper()}' must be followed by SELECT."
                )


def validate_read_only_sql(sql: str) -> str:
    """Validate that input SQL is a single clearly read-only SELECT query.

    Returns the normalized query string (with comments/trailing semicolon and
    optional EXPLAIN [QUERY PLAN] prefix stripped). Does not execute SQL.
    """
    tokens = tokenize_sql(sql)
    code_tokens = [tok for tok in tokens if tok.kind != "COMMENT"]
    single_stmt_tokens = _strip_single_trailing_semicolon(code_tokens)
    query_tokens = _strip_optional_explain(single_stmt_tokens)
    _validate_read_only_tokens(query_tokens)
    return _slice_sql(sql, query_tokens)


def _split_ddl_statements(code_tokens: Sequence[SQLToken]) -> list[list[SQLToken]]:
    """Split schema DDL tokens on top-level semicolons while rejecting empty segments."""
    if not code_tokens:
        raise InvalidSQLError("Schema DDL contains no executable statements.")

    _check_balanced_parens(code_tokens)
    statements: list[list[SQLToken]] = []
    current: list[SQLToken] = []
    depth = 0

    for idx, tok in enumerate(code_tokens):
        if _is_symbol(tok, "("):
            depth += 1
            current.append(tok)
            continue
        if _is_symbol(tok, ")"):
            depth -= 1
            current.append(tok)
            continue
        if _is_symbol(tok, ";") and depth == 0:
            if not current:
                raise InvalidSQLError(
                    f"Empty statement before ';' at position {tok.position}."
                )
            statements.append(current)
            current = []
            continue
        current.append(tok)

    if current:
        statements.append(current)
    return statements


def _validate_single_ddl_statement(stmt_tokens: Sequence[SQLToken]) -> None:
    """Allow only CREATE TABLE, CREATE INDEX, CREATE UNIQUE INDEX, and CREATE VIEW."""
    n = len(stmt_tokens)
    if n < 3 or not _is_word(stmt_tokens[0], "CREATE"):
        lead = stmt_tokens[0].value.upper() if _is_word(stmt_tokens[0]) else stmt_tokens[0].value
        raise UnsafeSQLError(
            f"Unsupported schema statement starting with '{lead}'. "
            "Only CREATE TABLE, CREATE INDEX, CREATE UNIQUE INDEX, and CREATE VIEW are allowed."
        )

    second = stmt_tokens[1]
    if _is_word(second, "TEMP") or _is_word(second, "TEMPORARY"):
        raise UnsafeSQLError("Temporary schema objects are not allowed.")
    if _is_word(second, "TRIGGER"):
        raise UnsafeSQLError("Triggers are not allowed in schema DDL.")
    if _is_word(second, "VIRTUAL"):
        raise UnsafeSQLError("Virtual tables are not allowed in schema DDL.")

    if _is_word(second, "TABLE"):
        _reject_prohibited_keywords(
            stmt_tokens,
            _PROHIBITED_DDL_KEYWORDS,
            allow_fk_on_actions=True,
        )
        _validate_create_table_tokens(stmt_tokens)
        return

    if _is_word(second, "INDEX"):
        _reject_prohibited_keywords(stmt_tokens, _PROHIBITED_DDL_KEYWORDS)
        _validate_create_index_tokens(stmt_tokens, name_idx=2)
        return

    if _is_word(second, "UNIQUE") and n >= 4 and _is_word(stmt_tokens[2], "INDEX"):
        _reject_prohibited_keywords(stmt_tokens, _PROHIBITED_DDL_KEYWORDS)
        _validate_create_index_tokens(stmt_tokens, name_idx=3)
        return

    if _is_word(second, "VIEW"):
        _validate_create_view_tokens(stmt_tokens)
        return

    found = second.value.upper() if _is_word(second) else second.value
    raise UnsafeSQLError(
        f"Unsupported CREATE '{found}' statement in schema DDL."
    )


def _skip_if_not_exists(tokens: Sequence[SQLToken], idx: int) -> int:
    n = len(tokens)
    if (
        idx + 2 < n
        and _is_word(tokens[idx], "IF")
        and _is_word(tokens[idx + 1], "NOT")
        and _is_word(tokens[idx + 2], "EXISTS")
    ):
        return idx + 3
    return idx


def _skip_object_name(tokens: Sequence[SQLToken], idx: int) -> int:
    n = len(tokens)
    if idx >= n or tokens[idx].kind not in {"WORD", "QUOTED_IDENT"}:
        raise InvalidSQLError("Expected schema object name in CREATE statement.")
    idx += 1
    if (
        idx + 1 < n
        and _is_symbol(tokens[idx], ".")
        and tokens[idx + 1].kind in {"WORD", "QUOTED_IDENT"}
    ):
        # Reject cross-database schema prefixes such as temp.tbl or other_db.tbl
        raise UnsafeSQLError(
            "Schema-qualified object names are not permitted in isolated DDL."
        )
    return idx


def _validate_create_table_tokens(tokens: Sequence[SQLToken]) -> None:
    idx = _skip_if_not_exists(tokens, 2)
    idx = _skip_object_name(tokens, idx)
    if idx >= len(tokens) or not _is_symbol(tokens[idx], "("):
        raise UnsafeSQLError(
            "CREATE TABLE must provide an explicit parenthesized column/constraint definition."
        )
    close_idx = _find_matching_paren(tokens, idx)
    if close_idx == idx + 1:
        raise InvalidSQLError("CREATE TABLE definition must not be empty.")
    # Allow valid combinations of STRICT and WITHOUT ROWID after ')'
    trailing = tokens[close_idx + 1 :]
    if trailing:
        _validate_create_table_options(trailing)


def _validate_create_table_options(trailing: Sequence[SQLToken]) -> None:
    """Validate comma-separated SQLite table options (STRICT, WITHOUT ROWID)."""
    seen: set[str] = set()
    idx = 0
    n = len(trailing)

    while idx < n:
        tok = trailing[idx]
        if _is_word(tok, "STRICT"):
            option_name = "STRICT"
            idx += 1
        elif _is_word(tok, "WITHOUT"):
            if idx + 1 >= n or not _is_word(trailing[idx + 1], "ROWID"):
                raise InvalidSQLError(
                    "Incomplete WITHOUT ROWID table option in CREATE TABLE."
                )
            option_name = "WITHOUT ROWID"
            idx += 2
        else:
            raise InvalidSQLError(
                f"Unexpected table option token '{tok.value}' in CREATE TABLE."
            )

        if option_name in seen:
            raise InvalidSQLError(
                f"Duplicate table option '{option_name}' in CREATE TABLE."
            )
        seen.add(option_name)

        if idx < n:
            if not _is_symbol(trailing[idx], ","):
                raise InvalidSQLError(
                    f"Expected ',' between CREATE TABLE options, got '{trailing[idx].value}'."
                )
            idx += 1
            if idx >= n:
                raise InvalidSQLError(
                    "Trailing comma in CREATE TABLE options is not allowed."
                )


def _validate_create_index_tokens(
    tokens: Sequence[SQLToken],
    *,
    name_idx: int,
) -> None:
    idx = _skip_if_not_exists(tokens, name_idx)
    idx = _skip_object_name(tokens, idx)
    n = len(tokens)
    if idx >= n or not _is_word(tokens[idx], "ON"):
        raise InvalidSQLError("CREATE INDEX must contain an ON <table> clause.")
    idx += 1
    if idx >= n or tokens[idx].kind not in {"WORD", "QUOTED_IDENT"}:
        raise InvalidSQLError("Expected target table name after ON in CREATE INDEX.")
    idx += 1
    if idx >= n or not _is_symbol(tokens[idx], "("):
        raise InvalidSQLError("CREATE INDEX must specify parenthesized indexed columns.")
    close_idx = _find_matching_paren(tokens, idx)
    if close_idx == idx + 1:
        raise InvalidSQLError("CREATE INDEX column list must not be empty.")

    # Optional partial index WHERE clause: reject subqueries and malformed boundaries
    if close_idx + 1 < n:
        if not _is_word(tokens[close_idx + 1], "WHERE") or close_idx + 2 >= n:
            raise InvalidSQLError(
                "Unexpected trailing tokens after CREATE INDEX column list."
            )
        _validate_partial_index_where(tokens[close_idx + 2 :])


_PARTIAL_INDEX_DISALLOWED_WORDS: frozenset[str] = frozenset(
    {"SELECT", "WITH", "VALUES"}
)
_BINARY_LEADING_DISALLOWED_WORDS: frozenset[str] = frozenset(
    {"AND", "OR", "IS", "IN", "LIKE", "GLOB", "REGEXP", "MATCH", "BETWEEN"}
)
_BINARY_LEADING_DISALLOWED_SYMBOLS: frozenset[str] = frozenset(
    {"=", "!=", "<>", "<", "<=", ">", ">=", "*", "/", "%", "||", "&", "|", "<<", ">>", ",", ".", ")"}
)
_TRAILING_DISALLOWED_WORDS: frozenset[str] = frozenset(
    {
        "AND",
        "OR",
        "NOT",
        "IS",
        "IN",
        "LIKE",
        "GLOB",
        "REGEXP",
        "MATCH",
        "BETWEEN",
        "CASE",
        "WHEN",
        "THEN",
        "ELSE",
        "WHERE",
    }
)
_TRAILING_DISALLOWED_SYMBOLS: frozenset[str] = frozenset(
    {"=", "!=", "<>", "<", "<=", ">", ">=", "+", "-", "*", "/", "%", "||", "&", "|", "<<", ">>", ",", ".", "("}
)


def _validate_partial_index_where(where_tokens: Sequence[SQLToken]) -> None:
    """Conservatively validate a CREATE INDEX partial WHERE predicate."""
    _check_balanced_parens(where_tokens)
    for i, tok in enumerate(where_tokens):
        if _is_word(tok) and tok.value.upper() in _PARTIAL_INDEX_DISALLOWED_WORDS:
            raise UnsafeSQLError(
                f"Subquery or '{tok.value.upper()}' construct is not allowed in CREATE INDEX WHERE."
            )
        if _is_symbol(tok, "(") and i + 1 < len(where_tokens) and _is_symbol(where_tokens[i + 1], ")"):
            prev = where_tokens[i - 1] if i > 0 else None
            if prev is None or prev.kind not in {"WORD", "QUOTED_IDENT"}:
                raise InvalidSQLError("Empty parentheses in CREATE INDEX WHERE clause.")

    first = where_tokens[0]
    if (
        _is_word(first) and first.value.upper() in _BINARY_LEADING_DISALLOWED_WORDS
    ) or (
        _is_symbol(first) and first.value in _BINARY_LEADING_DISALLOWED_SYMBOLS
    ):
        raise InvalidSQLError(
            f"Malformed CREATE INDEX WHERE clause starting with '{first.value}'."
        )

    last = where_tokens[-1]
    if (
        _is_word(last) and last.value.upper() in _TRAILING_DISALLOWED_WORDS
    ) or (
        _is_symbol(last) and last.value in _TRAILING_DISALLOWED_SYMBOLS
    ):
        raise InvalidSQLError(
            f"Malformed CREATE INDEX WHERE clause ending with '{last.value}'."
        )


def _validate_create_view_tokens(tokens: Sequence[SQLToken]) -> None:
    idx = _skip_if_not_exists(tokens, 2)
    idx = _skip_object_name(tokens, idx)
    n = len(tokens)
    if idx < n and _is_symbol(tokens[idx], "("):
        idx = _find_matching_paren(tokens, idx) + 1
    if idx >= n or not _is_word(tokens[idx], "AS"):
        raise InvalidSQLError("CREATE VIEW must contain AS <SELECT query>.")
    query_tokens = tokens[idx + 1 :]
    if not query_tokens:
        raise InvalidSQLError("CREATE VIEW AS must be followed by a SELECT query.")
    _validate_read_only_tokens(query_tokens)


def validate_schema_ddl(schema_sql: str) -> tuple[str, ...]:
    """Validate restricted schema DDL statements without executing them.

    Permits multiple statements separated by top-level semicolons when each
    statement is strictly CREATE TABLE, CREATE INDEX, CREATE UNIQUE INDEX,
    or CREATE VIEW.
    """
    tokens = tokenize_sql(schema_sql)
    code_tokens = [tok for tok in tokens if tok.kind != "COMMENT"]
    statements = _split_ddl_statements(code_tokens)

    validated: list[str] = []
    for stmt_tokens in statements:
        _validate_single_ddl_statement(stmt_tokens)
        validated.append(_slice_sql(schema_sql, stmt_tokens))
    return tuple(validated)
