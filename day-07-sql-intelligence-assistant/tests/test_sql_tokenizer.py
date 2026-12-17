"""Offline unit tests for sql_tokenizer.tokenize_sql and extract_sql_heuristics."""

from __future__ import annotations

import pytest

from sql_assistant.exceptions import InvalidSQLError, ValidationError
from sql_assistant.models import SQLToken
from sql_assistant.sql_tokenizer import extract_sql_heuristics, tokenize_sql


def test_tokenize_covers_every_token_kind_and_exact_positions() -> None:
    sql = 'SELECT "id", 42, 3.5e-2, \'hello\' FROM [orders] -- tail\n/* blk */'
    tokens = tokenize_sql(sql)

    kinds = {tok.kind for tok in tokens}
    assert kinds == {"WORD", "QUOTED_IDENT", "NUMBER", "STRING", "SYMBOL", "COMMENT"}

    for tok in tokens:
        assert sql[tok.position : tok.position + len(tok.value)] == tok.value

    assert tokens[0] == SQLToken(kind="WORD", value="SELECT", position=0)
    assert tokens[1] == SQLToken(kind="QUOTED_IDENT", value='"id"', position=7)
    assert tokens[2] == SQLToken(kind="SYMBOL", value=",", position=11)
    assert tokens[3] == SQLToken(kind="NUMBER", value="42", position=13)
    assert tokens[5] == SQLToken(kind="NUMBER", value="3.5e-2", position=17)
    assert tokens[7] == SQLToken(kind="STRING", value="'hello'", position=25)
    assert tokens[9] == SQLToken(kind="QUOTED_IDENT", value="[orders]", position=38)
    assert tokens[10] == SQLToken(kind="COMMENT", value="-- tail", position=47)
    assert tokens[11] == SQLToken(kind="COMMENT", value="/* blk */", position=55)


def test_tokenize_handles_escaped_quotes_backticks_and_operators() -> None:
    sql = (
        "SELECT `my``col`, \"a\"\"b\", 'it''s ok' "
        "FROM tbl WHERE a != 1 AND b <> 2 AND c <= 3 AND d >= 4 AND e || 'x' = 'yx'"
    )
    tokens = tokenize_sql(sql)

    quoted_idents = [tok.value for tok in tokens if tok.kind == "QUOTED_IDENT"]
    strings = [tok.value for tok in tokens if tok.kind == "STRING"]
    symbols = [tok.value for tok in tokens if tok.kind == "SYMBOL"]

    assert quoted_idents == ["`my``col`", '"a""b"']
    assert strings == ["'it''s ok'", "'x'", "'yx'"]
    for op in ("!=", "<>", "<=", ">=", "||", "="):
        assert op in symbols


def test_tokenize_handles_hex_and_leading_dot_numbers_and_ignores_whitespace() -> None:
    sql = "  SELECT\t0x1A,\n.75, 10.0, 1e5, 3.5e-2, 2E+4  "
    tokens = tokenize_sql(sql)
    assert [tok.value for tok in tokens if tok.kind == "NUMBER"] == [
        "0x1A",
        ".75",
        "10.0",
        "1e5",
        "3.5e-2",
        "2E+4",
    ]
    assert all(tok.value.strip() != "" for tok in tokens)


def test_tokenize_treats_keywords_inside_comments_and_strings_as_non_words() -> None:
    sql = "SELECT 'WHERE ORDER BY JOIN' /* GROUP BY LIMIT */ -- DELETE DROP\nFROM items"
    tokens = tokenize_sql(sql)
    words = [tok.value.upper() for tok in tokens if tok.kind == "WORD"]
    assert words == ["SELECT", "FROM", "ITEMS"]


@pytest.mark.parametrize(
    "bad_sql",
    [
        "SELECT 'unterminated",
        "SELECT 'escaped '' still open",
        'SELECT "unterminated',
        "SELECT `unterminated",
        "SELECT [unterminated",
        "SELECT [] FROM t",
        "SELECT /* unterminated comment",
        "SELECT 1e",
        "SELECT 1e FROM t",
        "SELECT 1e+",
        "SELECT 1e-",
        "SELECT 1.5e",
        "SELECT .5e+",
        "SELECT 1 ^ 2",
        "SELECT 1 #",
    ],
)
def test_tokenize_rejects_unterminated_literals_comments_and_bad_chars(
    bad_sql: str,
) -> None:
    with pytest.raises(InvalidSQLError):
        tokenize_sql(bad_sql)


@pytest.mark.parametrize("empty_or_invalid", ["", "   \n\t ", None, 123, ["SELECT 1"]])
def test_tokenize_rejects_empty_and_invalid_inputs(empty_or_invalid: object) -> None:
    with pytest.raises(InvalidSQLError):
        tokenize_sql(empty_or_invalid)  # type: ignore[arg-type]


def test_heuristics_simple_select_and_select_star() -> None:
    heuristics = extract_sql_heuristics(tokenize_sql("SELECT * FROM orders;"))
    assert heuristics.leading_keyword == "SELECT"
    assert heuristics.effective_statement_type == "SELECT"
    assert heuristics.candidate_tables == ("orders",)
    assert heuristics.cte_names == ()
    assert heuristics.join_count == 0
    assert heuristics.has_select_star is True
    assert heuristics.has_where is False
    assert heuristics.heuristic_limitations


def test_heuristics_multiplication_and_count_star_do_not_trigger_select_star() -> None:
    heuristics = extract_sql_heuristics(
        tokenize_sql("SELECT COUNT(*), price * qty FROM line_items")
    )
    assert heuristics.has_select_star is False
    assert heuristics.candidate_tables == ("line_items",)


def test_heuristics_joins_clauses_and_table_candidates() -> None:
    sql = (
        "SELECT DISTINCT u.id, o.total "
        "FROM public.users AS u "
        "INNER JOIN orders o ON o.user_id = u.id "
        "LEFT JOIN payments p ON p.order_id = o.id "
        "WHERE o.status = 'paid' "
        "GROUP BY u.id, o.total "
        "HAVING o.total > 10 "
        "ORDER BY o.total DESC "
        "LIMIT 25"
    )
    heuristics = extract_sql_heuristics(tokenize_sql(sql))
    assert heuristics.candidate_tables == ("public.users", "orders", "payments")
    assert heuristics.join_count == 2
    assert heuristics.has_distinct is True
    assert heuristics.has_select_star is False
    assert heuristics.has_where is True
    assert heuristics.has_group_by is True
    assert heuristics.has_having is True
    assert heuristics.has_order_by is True
    assert heuristics.has_limit is True


def test_heuristics_ctes_and_nested_select_clauses_do_not_pollute_top_level() -> None:
    sql = (
        "WITH recent_orders AS ("
        "  SELECT DISTINCT * FROM orders WHERE created_at > '2026-01-01' "
        "  GROUP BY user_id HAVING COUNT(*) > 1 ORDER BY id LIMIT 10"
        ") "
        "SELECT user_id FROM recent_orders"
    )
    heuristics = extract_sql_heuristics(tokenize_sql(sql))
    assert heuristics.leading_keyword == "WITH"
    assert heuristics.effective_statement_type == "SELECT"
    assert heuristics.cte_names == ("recent_orders",)
    assert heuristics.candidate_tables == ("orders",)
    assert heuristics.has_select_star is False
    assert heuristics.has_distinct is False
    assert heuristics.has_where is False
    assert heuristics.has_group_by is False
    assert heuristics.has_having is False
    assert heuristics.has_order_by is False
    assert heuristics.has_limit is False
    assert heuristics.has_subquery is False


def test_heuristics_subquery_and_correlated_subquery_clues() -> None:
    uncorrelated = extract_sql_heuristics(
        tokenize_sql(
            "SELECT id FROM users u WHERE u.id IN (SELECT o.user_id FROM orders o)"
        )
    )
    assert uncorrelated.has_subquery is True
    assert uncorrelated.has_correlated_subquery_clue is False

    correlated = extract_sql_heuristics(
        tokenize_sql(
            "SELECT u.id FROM users u "
            "WHERE EXISTS (SELECT 1 FROM orders o WHERE o.user_id = u.id)"
        )
    )
    assert correlated.has_subquery is True
    assert correlated.has_correlated_subquery_clue is True


def test_heuristics_leading_wildcard_like_and_function_wrapped_where_columns() -> None:
    sql = (
        "SELECT id FROM users u "
        "WHERE LOWER(u.email) = 'a@b.com' "
        "AND COALESCE(status, 'open') = 'open' "
        "AND name LIKE '%smith'"
    )
    heuristics = extract_sql_heuristics(tokenize_sql(sql))
    assert heuristics.has_leading_wildcard_like is True
    assert heuristics.function_wrapped_where_columns == ("u.email", "status")


def test_heuristics_skips_ambiguous_derived_tables_and_table_functions() -> None:
    sql = "SELECT x.id FROM (SELECT id FROM items) x JOIN json_each('[1,2]') j ON 1=1"
    heuristics = extract_sql_heuristics(tokenize_sql(sql))
    assert heuristics.candidate_tables == ("items",)
    assert heuristics.has_subquery is True
    assert heuristics.join_count == 1


def test_heuristics_ignores_keywords_in_comments_and_strings() -> None:
    sql = (
        "SELECT 'SELECT * FROM fake WHERE LOWER(col) = 1 LIKE ''%x'' ORDER BY a' "
        "/* JOIN evil GROUP BY HAVING LIMIT DISTINCT */ "
        "FROM real_table -- WHERE x = 1"
    )
    heuristics = extract_sql_heuristics(tokenize_sql(sql))
    assert heuristics.candidate_tables == ("real_table",)
    assert heuristics.join_count == 0
    assert heuristics.has_select_star is False
    assert heuristics.has_where is False
    assert heuristics.has_group_by is False
    assert heuristics.has_having is False
    assert heuristics.has_order_by is False
    assert heuristics.has_limit is False
    assert heuristics.has_distinct is False
    assert heuristics.has_leading_wildcard_like is False
    assert heuristics.function_wrapped_where_columns == ()


def test_heuristics_cte_scope_consistency_and_materialization_modifiers() -> None:
    cte_only_patterns = (
        "WITH c AS MATERIALIZED ("
        "  SELECT id FROM users u WHERE name LIKE '%a' AND EXISTS (SELECT 1 FROM orders o WHERE o.user_id = u.id)"
        ") "
        "SELECT id FROM c"
    )
    h1 = extract_sql_heuristics(tokenize_sql(cte_only_patterns))
    assert h1.cte_names == ("c",)
    assert h1.has_subquery is False
    assert h1.has_leading_wildcard_like is False
    assert any("CTE definition bodies" in note for note in h1.heuristic_limitations)

    not_materialized = (
        "WITH c AS NOT MATERIALIZED (SELECT id FROM users) "
        "SELECT id FROM c WHERE name LIKE '%b' AND id IN (SELECT user_id FROM orders)"
    )
    h2 = extract_sql_heuristics(tokenize_sql(not_materialized))
    assert h2.cte_names == ("c",)
    assert h2.has_subquery is True
    assert h2.has_leading_wildcard_like is True

    with pytest.raises(InvalidSQLError, match="MATERIALIZED"):
        extract_sql_heuristics(tokenize_sql("WITH c AS NOT (SELECT 1) SELECT * FROM c"))


def test_extract_sql_heuristics_validates_token_container_and_comment_only() -> None:
    with pytest.raises(ValidationError):
        extract_sql_heuristics([])  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        extract_sql_heuristics(("not-a-token",))  # type: ignore[arg-type]
    with pytest.raises(InvalidSQLError):
        extract_sql_heuristics(tokenize_sql("-- only a comment"))
    with pytest.raises(InvalidSQLError):
        extract_sql_heuristics(tokenize_sql("DELETE FROM users"))
