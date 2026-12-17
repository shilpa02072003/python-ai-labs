"""Lightweight lexical SQL tokenizer and conservative structural heuristics.

This module intentionally performs lexical tokenization and shallow structural
heuristics only. It is NOT a complete SQL grammar parser and does not execute
SQL or connect to any database. Authoritative syntax validation and object
resolution are delegated to SQLite (Phase 3).
"""

from __future__ import annotations

from collections.abc import Sequence

from .exceptions import InvalidSQLError, ValidationError
from .models import SQLHeuristics, SQLToken

_TWO_CHAR_SYMBOLS: frozenset[str] = frozenset(
    {"!=", "<>", "<=", ">=", "||", "<<", ">>", "==", "->"}
)
_THREE_CHAR_SYMBOLS: frozenset[str] = frozenset({"->>"})
_SINGLE_CHAR_SYMBOLS: frozenset[str] = frozenset("(),;.*+-/%<>=&|~?:@$")

_CLAUSE_BOUNDARY_KEYWORDS: frozenset[str] = frozenset(
    {
        "FROM",
        "WHERE",
        "GROUP",
        "HAVING",
        "ORDER",
        "LIMIT",
        "OFFSET",
        "UNION",
        "INTERSECT",
        "EXCEPT",
        "JOIN",
        "LEFT",
        "RIGHT",
        "INNER",
        "OUTER",
        "FULL",
        "CROSS",
        "NATURAL",
        "ON",
        "USING",
        "WINDOW",
        "VALUES",
    }
)

_JOIN_MODIFIERS: frozenset[str] = frozenset(
    {"INNER", "LEFT", "RIGHT", "FULL", "OUTER", "CROSS", "NATURAL"}
)

_NON_FUNCTION_KEYWORDS: frozenset[str] = frozenset(
    {
        "AND",
        "OR",
        "NOT",
        "IN",
        "EXISTS",
        "ANY",
        "ALL",
        "SOME",
        "BETWEEN",
        "LIKE",
        "GLOB",
        "REGEXP",
        "MATCH",
        "IS",
        "WHEN",
        "THEN",
        "ELSE",
        "END",
        "CASE",
        "VALUES",
        "SELECT",
        "WITH",
        "WHERE",
        "HAVING",
        "ON",
        "USING",
    }
)

_SET_OPERATORS: frozenset[str] = frozenset({"UNION", "INTERSECT", "EXCEPT"})

DEFAULT_HEURISTIC_LIMITATIONS: tuple[str, ...] = (
    "Lightweight lexical heuristics do not build a full SQL AST or resolve column scopes.",
    "Top-level clause flags and join_count reflect the outer main SELECT scope (depth == 0) rather than CTE or subquery internals.",
    "Subquery clues, leading-wildcard LIKE, and WHERE function-wrapping heuristics inspect the main SELECT query rather than CTE definition bodies.",
    "Table extraction skips derived subqueries and table-valued functions when references are ambiguous.",
    "Correlated-subquery detection relies on qualified outer table/alias clues and cannot prove correlation for unqualified columns.",
    "SQLite EXPLAIN QUERY PLAN is authoritative for syntax validation, object resolution, and execution plans.",
)


def tokenize_sql(sql: str) -> tuple[SQLToken, ...]:
    """Lexically tokenize a SQL string into an immutable tuple of SQLToken items."""
    if not isinstance(sql, str) or not sql.strip():
        raise InvalidSQLError("SQL input must be a non-empty string.")

    tokens: list[SQLToken] = []
    n = len(sql)
    i = 0

    while i < n:
        ch = sql[i]

        if ch.isspace():
            i += 1
            continue

        # Line comment: -- ... until newline (newline itself is skipped as whitespace)
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            start = i
            i += 2
            while i < n and sql[i] != "\n":
                i += 1
            tokens.append(
                SQLToken(kind="COMMENT", value=sql[start:i], position=start)
            )
            continue

        # Block comment: /* ... */
        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            start = i
            end_idx = sql.find("*/", i + 2)
            if end_idx == -1:
                raise InvalidSQLError(
                    f"Unterminated block comment starting at position {start}."
                )
            i = end_idx + 2
            tokens.append(
                SQLToken(kind="COMMENT", value=sql[start:i], position=start)
            )
            continue

        # Single-quoted string literal with '' escape handling
        if ch == "'":
            value, next_idx = _scan_delimited(
                sql,
                i,
                quote_char="'",
                label="string literal",
            )
            tokens.append(SQLToken(kind="STRING", value=value, position=i))
            i = next_idx
            continue

        # Double-quoted identifier with "" escape handling
        if ch == '"':
            value, next_idx = _scan_delimited(
                sql,
                i,
                quote_char='"',
                label="double-quoted identifier",
            )
            tokens.append(SQLToken(kind="QUOTED_IDENT", value=value, position=i))
            i = next_idx
            continue

        # Backtick-quoted identifier with `` escape handling
        if ch == "`":
            value, next_idx = _scan_delimited(
                sql,
                i,
                quote_char="`",
                label="backtick-quoted identifier",
            )
            tokens.append(SQLToken(kind="QUOTED_IDENT", value=value, position=i))
            i = next_idx
            continue

        # Bracket-quoted identifier: [identifier]
        if ch == "[":
            start = i
            end_idx = sql.find("]", i + 1)
            if end_idx == -1:
                raise InvalidSQLError(
                    f"Unterminated bracket-quoted identifier starting at position {start}."
                )
            if end_idx == start + 1:
                raise InvalidSQLError(
                    f"Empty bracket-quoted identifier at position {start}."
                )
            i = end_idx + 1
            tokens.append(
                SQLToken(kind="QUOTED_IDENT", value=sql[start:i], position=start)
            )
            continue

        # Numeric literal (digits, optional decimal, optional exponent, or 0x hex)
        if ch.isdigit() or (ch == "." and i + 1 < n and sql[i + 1].isdigit()):
            value, next_idx = _scan_number(sql, i)
            tokens.append(SQLToken(kind="NUMBER", value=value, position=i))
            i = next_idx
            continue

        # Unquoted keyword or identifier
        if ch.isalpha() or ch == "_":
            start = i
            i += 1
            while i < n and (sql[i].isalnum() or sql[i] in {"_", "$"}):
                i += 1
            tokens.append(SQLToken(kind="WORD", value=sql[start:i], position=start))
            continue

        # Three- and two-character symbols
        if i + 3 <= n and sql[i : i + 3] in _THREE_CHAR_SYMBOLS:
            tokens.append(
                SQLToken(kind="SYMBOL", value=sql[i : i + 3], position=i)
            )
            i += 3
            continue

        if i + 2 <= n and sql[i : i + 2] in _TWO_CHAR_SYMBOLS:
            tokens.append(
                SQLToken(kind="SYMBOL", value=sql[i : i + 2], position=i)
            )
            i += 2
            continue

        if ch in _SINGLE_CHAR_SYMBOLS:
            tokens.append(SQLToken(kind="SYMBOL", value=ch, position=i))
            i += 1
            continue

        raise InvalidSQLError(
            f"Unexpected character {ch!r} in SQL input at position {i}."
        )

    return tuple(tokens)


def _scan_delimited(
    sql: str,
    start: int,
    *,
    quote_char: str,
    label: str,
) -> tuple[str, int]:
    """Scan a quoted literal or identifier supporting doubled-quote escaping."""
    n = len(sql)
    i = start + 1
    while i < n:
        if sql[i] == quote_char:
            if i + 1 < n and sql[i + 1] == quote_char:
                i += 2
                continue
            return sql[start : i + 1], i + 1
        i += 1
    raise InvalidSQLError(f"Unterminated {label} starting at position {start}.")


def _scan_number(sql: str, start: int) -> tuple[str, int]:
    """Scan an integer, decimal, hex, or scientific-notation numeric literal."""
    n = len(sql)
    i = start

    if sql[i] == "0" and i + 2 < n and sql[i + 1] in {"x", "X"} and _is_hex_digit(sql[i + 2]):
        i += 2
        while i < n and _is_hex_digit(sql[i]):
            i += 1
        return sql[start:i], i

    while i < n and sql[i].isdigit():
        i += 1

    if i < n and sql[i] == ".":
        i += 1
        while i < n and sql[i].isdigit():
            i += 1

    if i < n and sql[i] in {"e", "E"}:
        exp_pos = i + 1
        if exp_pos < n and sql[exp_pos] in {"+", "-"}:
            exp_pos += 1
        if exp_pos >= n or not sql[exp_pos].isdigit():
            raise InvalidSQLError(
                f"Malformed scientific notation literal starting at position {start}."
            )
        i = exp_pos
        while i < n and sql[i].isdigit():
            i += 1

    return sql[start:i], i


def _is_hex_digit(ch: str) -> bool:
    return ch.isdigit() or ch.lower() in {"a", "b", "c", "d", "e", "f"}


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


def _unquote_identifier(token: SQLToken) -> str:
    """Return an unquoted identifier string from a WORD or QUOTED_IDENT token."""
    raw = token.value
    if token.kind == "WORD":
        return raw
    if raw.startswith('"') and raw.endswith('"'):
        return raw[1:-1].replace('""', '"')
    if raw.startswith("`") and raw.endswith("`"):
        return raw[1:-1].replace("``", "`")
    if raw.startswith("[") and raw.endswith("]"):
        return raw[1:-1]
    return raw


def _strip_optional_trailing_semicolon(
    code_tokens: Sequence[SQLToken],
) -> list[SQLToken]:
    """Ensure no embedded semicolons exist and strip a single trailing semicolon."""
    tokens = list(code_tokens)
    if not tokens:
        raise InvalidSQLError("SQL input contains no executable statements.")
    for idx, tok in enumerate(tokens):
        if _is_symbol(tok, ";") and idx < len(tokens) - 1:
            raise InvalidSQLError(
                "Multiple or stacked SQL statements are not supported for heuristic extraction."
            )
    if _is_symbol(tokens[-1], ";"):
        tokens.pop()
    if not tokens:
        raise InvalidSQLError("SQL input contains no executable statements.")
    return tokens


def _find_matching_paren(tokens: Sequence[SQLToken], open_idx: int) -> int:
    """Return index of the matching ')' for '(' at open_idx, or raise InvalidSQLError."""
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


def _skip_explain_prefix(tokens: Sequence[SQLToken]) -> int:
    """Return token index after optional EXPLAIN [QUERY PLAN] prefix."""
    if not tokens or not _is_word(tokens[0], "EXPLAIN"):
        return 0
    idx = 1
    if (
        idx + 1 < len(tokens)
        and _is_word(tokens[idx], "QUERY")
        and _is_word(tokens[idx + 1], "PLAN")
    ):
        idx += 2
    if idx >= len(tokens):
        raise InvalidSQLError("EXPLAIN prefix must be followed by a SQL statement.")
    return idx


def _parse_cte_header(
    tokens: Sequence[SQLToken],
    start_idx: int,
) -> tuple[tuple[str, ...], int]:
    """Parse WITH [RECURSIVE] CTE definitions and return (cte_names, main_stmt_idx)."""
    n = len(tokens)
    idx = start_idx + 1
    if idx < n and _is_word(tokens[idx], "RECURSIVE"):
        idx += 1

    cte_names: list[str] = []
    while idx < n:
        name_tok = tokens[idx]
        if name_tok.kind not in {"WORD", "QUOTED_IDENT"}:
            raise InvalidSQLError(
                f"Expected CTE name at position {name_tok.position}."
            )
        cte_names.append(_unquote_identifier(name_tok))
        idx += 1

        # Optional CTE column list: (col1, col2)
        if idx < n and _is_symbol(tokens[idx], "("):
            idx = _find_matching_paren(tokens, idx) + 1

        if idx >= n or not _is_word(tokens[idx], "AS"):
            raise InvalidSQLError("Expected AS in WITH CTE definition.")
        idx += 1

        # Optional SQLite materialization hint: MATERIALIZED | NOT MATERIALIZED
        if idx < n and _is_word(tokens[idx], "NOT"):
            if idx + 1 >= n or not _is_word(tokens[idx + 1], "MATERIALIZED"):
                raise InvalidSQLError(
                    "Invalid CTE modifier: NOT must be followed by MATERIALIZED."
                )
            idx += 2
        elif idx < n and _is_word(tokens[idx], "MATERIALIZED"):
            idx += 1

        if idx >= n or not _is_symbol(tokens[idx], "("):
            raise InvalidSQLError("Expected '(' opening WITH CTE query body.")
        close_idx = _find_matching_paren(tokens, idx)
        idx = close_idx + 1

        if idx < n and _is_symbol(tokens[idx], ","):
            idx += 1
            continue
        break

    if idx >= n:
        raise InvalidSQLError("WITH clause must be followed by a SELECT statement.")
    return tuple(cte_names), idx


def _collect_top_level_clauses(
    main_tokens: Sequence[SQLToken],
) -> dict[str, Any]:
    """Collect top-level (depth == 0) SQL clauses in the main SELECT statement."""
    depth = 0
    join_count = 0
    has_select_star = False
    has_where = False
    has_group_by = False
    has_having = False
    has_order_by = False
    has_limit = False
    has_distinct = False
    in_projection = False

    n = len(main_tokens)
    for i, tok in enumerate(main_tokens):
        if _is_symbol(tok, "("):
            depth += 1
            continue
        if _is_symbol(tok, ")"):
            depth = max(0, depth - 1)
            continue

        if depth != 0:
            continue

        if _is_word(tok, "SELECT"):
            in_projection = True
            continue

        if in_projection:
            if _is_word(tok, "DISTINCT") and i > 0 and _is_word(main_tokens[i - 1], "SELECT"):
                has_distinct = True
                continue
            if _is_symbol(tok, "*"):
                prev = main_tokens[i - 1] if i > 0 else None
                if prev is not None and (
                    _is_word(prev, "SELECT")
                    or _is_word(prev, "DISTINCT")
                    or _is_word(prev, "ALL")
                    or _is_symbol(prev, ",")
                    or _is_symbol(prev, ".")
                ):
                    has_select_star = True
                continue
            if _is_word(tok) and tok.value.upper() in _CLAUSE_BOUNDARY_KEYWORDS:
                in_projection = False

        if _is_word(tok, "JOIN"):
            join_count += 1
        elif _is_word(tok, "WHERE"):
            has_where = True
        elif _is_word(tok, "HAVING"):
            has_having = True
        elif _is_word(tok, "LIMIT"):
            has_limit = True
        elif _is_word(tok, "GROUP") and i + 1 < n and _is_word(main_tokens[i + 1], "BY"):
            has_group_by = True
        elif _is_word(tok, "ORDER") and i + 1 < n and _is_word(main_tokens[i + 1], "BY"):
            has_order_by = True

    return {
        "join_count": join_count,
        "has_select_star": has_select_star,
        "has_where": has_where,
        "has_group_by": has_group_by,
        "has_having": has_having,
        "has_order_by": has_order_by,
        "has_limit": has_limit,
        "has_distinct": has_distinct,
    }


def _read_table_reference(
    tokens: Sequence[SQLToken],
    start_idx: int,
) -> tuple[str | None, int]:
    """Conservatively extract a table reference at start_idx, or None if ambiguous."""
    n = len(tokens)
    if start_idx >= n:
        return None, start_idx

    tok = tokens[start_idx]
    # Subquery or parenthesized join: FROM (SELECT ...)
    if _is_symbol(tok, "("):
        return None, start_idx

    if tok.kind not in {"WORD", "QUOTED_IDENT"}:
        return None, start_idx

    # Table-valued function call: FROM json_each(...)
    if start_idx + 1 < n and _is_symbol(tokens[start_idx + 1], "("):
        return None, start_idx

    first = _unquote_identifier(tok)
    if first.upper() in _CLAUSE_BOUNDARY_KEYWORDS:
        return None, start_idx

    next_idx = start_idx + 1
    if (
        next_idx + 1 < n
        and _is_symbol(tokens[next_idx], ".")
        and tokens[next_idx + 1].kind in {"WORD", "QUOTED_IDENT"}
    ):
        second = _unquote_identifier(tokens[next_idx + 1])
        return f"{first}.{second}", next_idx + 2

    return first, next_idx


def _collect_table_candidates_and_aliases(
    tokens: Sequence[SQLToken],
    cte_names: tuple[str, ...],
) -> tuple[tuple[str, ...], set[str]]:
    """Collect non-CTE candidate table names and visible aliases across scopes."""
    cte_lower = {name.lower() for name in cte_names}
    tables: list[str] = []
    seen_tables: set[str] = set()
    aliases: set[str] = set()

    n = len(tokens)
    i = 0
    while i < n:
        tok = tokens[i]
        if _is_word(tok, "FROM") or _is_word(tok, "JOIN"):
            i += 1
            while i < n:
                table_name, after_ref = _read_table_reference(tokens, i)
                if table_name is not None:
                    base_name = table_name.split(".")[-1]
                    if table_name.lower() not in cte_lower:
                        if table_name not in seen_tables:
                            seen_tables.add(table_name)
                            tables.append(table_name)
                    aliases.add(base_name.lower())
                    i = after_ref

                    # Optional alias: [AS] alias_name
                    if i < n and _is_word(tokens[i], "AS"):
                        if i + 1 < n and tokens[i + 1].kind in {"WORD", "QUOTED_IDENT"}:
                            aliases.add(_unquote_identifier(tokens[i + 1]).lower())
                            i += 2
                    elif (
                        i < n
                        and tokens[i].kind in {"WORD", "QUOTED_IDENT"}
                        and tokens[i].value.upper() not in _CLAUSE_BOUNDARY_KEYWORDS
                        and tokens[i].value.upper() not in _JOIN_MODIFIERS
                        and tokens[i].value.upper() not in _SET_OPERATORS
                    ):
                        aliases.add(_unquote_identifier(tokens[i]).lower())
                        i += 1

                    # Comma-separated FROM t1, t2
                    if i < n and _is_symbol(tokens[i], ","):
                        i += 1
                        continue
                break
            continue
        i += 1

    return tuple(tables), aliases


def _collect_local_from_aliases(tokens: Sequence[SQLToken]) -> set[str]:
    """Collect table names and aliases declared at depth == 0 of a SELECT slice."""
    local: set[str] = set()
    depth = 0
    n = len(tokens)
    i = 0
    while i < n:
        tok = tokens[i]
        if _is_symbol(tok, "("):
            depth += 1
            i += 1
            continue
        if _is_symbol(tok, ")"):
            depth = max(0, depth - 1)
            i += 1
            continue
        if depth == 0 and (_is_word(tok, "FROM") or _is_word(tok, "JOIN")):
            i += 1
            while i < n:
                table_name, after_ref = _read_table_reference(tokens, i)
                if table_name is not None:
                    local.add(table_name.split(".")[-1].lower())
                    i = after_ref
                    if i < n and _is_word(tokens[i], "AS"):
                        if i + 1 < n and tokens[i + 1].kind in {"WORD", "QUOTED_IDENT"}:
                            local.add(_unquote_identifier(tokens[i + 1]).lower())
                            i += 2
                    elif (
                        i < n
                        and tokens[i].kind in {"WORD", "QUOTED_IDENT"}
                        and tokens[i].value.upper() not in _CLAUSE_BOUNDARY_KEYWORDS
                        and tokens[i].value.upper() not in _JOIN_MODIFIERS
                        and tokens[i].value.upper() not in _SET_OPERATORS
                    ):
                        local.add(_unquote_identifier(tokens[i]).lower())
                        i += 1
                    if i < n and _is_symbol(tokens[i], ","):
                        i += 1
                        continue
                break
            continue
        i += 1
    return local


def _detect_subquery_clues(
    tokens: Sequence[SQLToken],
    cte_header_end_idx: int,
) -> tuple[bool, bool]:
    """Detect nested SELECT/WITH subqueries and outer-alias correlation clues."""
    outer_aliases = _collect_local_from_aliases(tokens[cte_header_end_idx:])
    has_subquery = False
    has_correlated_clue = False

    n = len(tokens)
    i = cte_header_end_idx
    while i < n:
        if (
            _is_symbol(tokens[i], "(")
            and i + 1 < n
            and (_is_word(tokens[i + 1], "SELECT") or _is_word(tokens[i + 1], "WITH"))
        ):
            has_subquery = True
            close_idx = _find_matching_paren(tokens, i)
            sub_tokens = tokens[i + 1 : close_idx]
            sub_local_aliases = _collect_local_from_aliases(sub_tokens)

            for j in range(len(sub_tokens) - 2):
                prefix_tok = sub_tokens[j]
                dot_tok = sub_tokens[j + 1]
                col_tok = sub_tokens[j + 2]
                if (
                    prefix_tok.kind in {"WORD", "QUOTED_IDENT"}
                    and _is_symbol(dot_tok, ".")
                    and col_tok.kind in {"WORD", "QUOTED_IDENT"}
                ):
                    prefix = _unquote_identifier(prefix_tok).lower()
                    if prefix in outer_aliases and prefix not in sub_local_aliases:
                        has_correlated_clue = True
                        break
            if has_correlated_clue:
                break
        i += 1

    return has_subquery, has_correlated_clue


def _detect_leading_wildcard_like(tokens: Sequence[SQLToken]) -> bool:
    """Detect LIKE followed by a string literal starting with '%' or '_'."""
    for i in range(len(tokens) - 1):
        if _is_word(tokens[i], "LIKE") and tokens[i + 1].kind == "STRING":
            raw = tokens[i + 1].value
            inner = raw[1:-1].replace("''", "'")
            if inner.startswith("%") or inner.startswith("_"):
                return True
    return False


def _detect_function_wrapped_where_columns(
    main_tokens: Sequence[SQLToken],
) -> tuple[str, ...]:
    """Conservatively detect FUNC(col) patterns inside the top-level WHERE clause."""
    where_tokens: list[SQLToken] = []
    depth = 0
    in_where = False

    for i, tok in enumerate(main_tokens):
        if _is_symbol(tok, "("):
            depth += 1
        elif _is_symbol(tok, ")"):
            depth = max(0, depth - 1)

        if depth == 0 and _is_word(tok, "WHERE"):
            in_where = True
            continue
        if in_where and depth == 0 and _is_word(tok):
            upper = tok.value.upper()
            if upper in {"GROUP", "HAVING", "ORDER", "LIMIT"} or upper in _SET_OPERATORS:
                break
        if in_where:
            where_tokens.append(tok)

    found: list[str] = []
    seen: set[str] = set()
    n = len(where_tokens)
    i = 0
    while i < n - 3:
        func_tok = where_tokens[i]
        open_tok = where_tokens[i + 1]
        if (
            _is_word(func_tok)
            and func_tok.value.upper() not in _NON_FUNCTION_KEYWORDS
            and _is_symbol(open_tok, "(")
        ):
            arg_idx = i + 2
            arg_tok = where_tokens[arg_idx]
            if (
                arg_tok.kind in {"WORD", "QUOTED_IDENT"}
                and arg_tok.value.upper() not in _NON_FUNCTION_KEYWORDS
            ):
                col_name = _unquote_identifier(arg_tok)
                after_arg = arg_idx + 1
                if (
                    after_arg + 1 < n
                    and _is_symbol(where_tokens[after_arg], ".")
                    and where_tokens[after_arg + 1].kind in {"WORD", "QUOTED_IDENT"}
                ):
                    col_name = f"{col_name}.{_unquote_identifier(where_tokens[after_arg + 1])}"
                    after_arg += 2

                if after_arg < n and (
                    _is_symbol(where_tokens[after_arg], ")")
                    or _is_symbol(where_tokens[after_arg], ",")
                ):
                    if col_name not in seen:
                        seen.add(col_name)
                        found.append(col_name)
        i += 1

    return tuple(found)


def extract_sql_heuristics(tokens: tuple[SQLToken, ...]) -> SQLHeuristics:
    """Extract conservative static SQL heuristics from an immutable token tuple."""
    if not isinstance(tokens, tuple):
        raise ValidationError(
            f"tokens must be a tuple of SQLToken, got {type(tokens).__name__}."
        )
    for index, token in enumerate(tokens):
        if not isinstance(token, SQLToken):
            raise ValidationError(
                f"tokens[{index}] must be a SQLToken, got {type(token).__name__}."
            )

    code_tokens = _strip_optional_trailing_semicolon(
        [tok for tok in tokens if tok.kind != "COMMENT"]
    )

    first = code_tokens[0]
    if not _is_word(first) or first.value.upper() not in {"SELECT", "WITH", "EXPLAIN"}:
        raise InvalidSQLError(
            "Heuristic extraction supports only SELECT, WITH ... SELECT, or EXPLAIN queries."
        )

    leading_keyword = first.value.upper()
    stmt_start_idx = _skip_explain_prefix(code_tokens)
    stmt_first = code_tokens[stmt_start_idx]

    cte_names: tuple[str, ...] = ()
    main_start_idx = stmt_start_idx
    if _is_word(stmt_first, "WITH"):
        cte_names, main_start_idx = _parse_cte_header(code_tokens, stmt_start_idx)

    if main_start_idx >= len(code_tokens) or not _is_word(
        code_tokens[main_start_idx], "SELECT"
    ):
        raise InvalidSQLError(
            "Top-level statement following WITH/EXPLAIN must be SELECT."
        )

    main_tokens = code_tokens[main_start_idx:]
    clauses = _collect_top_level_clauses(main_tokens)
    candidate_tables, _ = _collect_table_candidates_and_aliases(
        code_tokens[stmt_start_idx:], cte_names
    )
    has_subquery, has_correlated_clue = _detect_subquery_clues(
        code_tokens, main_start_idx
    )
    has_leading_wildcard = _detect_leading_wildcard_like(main_tokens)
    wrapped_columns = _detect_function_wrapped_where_columns(main_tokens)

    return SQLHeuristics(
        leading_keyword=leading_keyword,
        effective_statement_type="SELECT",
        candidate_tables=candidate_tables,
        cte_names=cte_names,
        join_count=clauses["join_count"],
        has_select_star=clauses["has_select_star"],
        has_where=clauses["has_where"],
        has_group_by=clauses["has_group_by"],
        has_having=clauses["has_having"],
        has_order_by=clauses["has_order_by"],
        has_limit=clauses["has_limit"],
        has_distinct=clauses["has_distinct"],
        has_subquery=has_subquery,
        has_correlated_subquery_clue=has_correlated_clue,
        has_leading_wildcard_like=has_leading_wildcard,
        function_wrapped_where_columns=wrapped_columns,
        heuristic_limitations=DEFAULT_HEURISTIC_LIMITATIONS,
    )
