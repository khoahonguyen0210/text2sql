import pytest

from text2sql.pg_safety import check_sql_pg

TABLES = {"singer", "concert"}

ALLOWED = [
    "SELECT count(*) FROM singer",
    "SELECT name, age FROM singer WHERE country = 'France' ORDER BY age DESC LIMIT 3",
    "SELECT T1.name FROM singer AS T1 JOIN concert AS T2 ON T1.singer_id = T2.singer_id",
    "SELECT country, avg(age) FROM singer GROUP BY country HAVING count(*) > 1",
    "SELECT name FROM singer WHERE singer_id IN (SELECT singer_id FROM concert)",
    "SELECT name FROM singer WHERE age BETWEEN 20 AND 40 AND name LIKE 'J%'",
    "SELECT name FROM singer UNION SELECT name FROM singer",
    "WITH s AS (SELECT * FROM singer) SELECT count(*) FROM s",
    "SELECT CASE WHEN age > 30 THEN 'old' ELSE 'young' END FROM singer",
    "SELECT lower(name), CAST(age AS integer), coalesce(country, '') FROM singer",
    "SELECT name FROM singer WHERE age IS NOT NULL;",
    "SELECT max(year) - min(year) FROM concert",
]

REJECTED = [
    ("", "empty"),
    ("SELECT 1; SELECT 2", "not_one_statement"),
    ("SELEC name FROM singer", "parse_error"),
    ("DELETE FROM singer", "not_select"),
    ("SHOW search_path", "not_select"),
    ("EXPLAIN SELECT 1", "not_select"),
    ("SELECT * INTO copy FROM singer", "select_into"),
    ("SELECT * FROM singer FOR UPDATE", "locking_clause"),
    ("WITH d AS (DELETE FROM singer RETURNING *) SELECT * FROM d", "forbidden_syntax"),
    ("WITH RECURSIVE r AS (SELECT 1 UNION SELECT 1 FROM r) SELECT * FROM r", "recursive_cte"),
    ("SELECT pg_sleep(1)", "forbidden_function"),
    ("SELECT pg_catalog.pg_read_file('x')", "forbidden_function"),
    ("SELECT set_config('a', 'b', false)", "forbidden_function"),
    ("SELECT public.lower(name) FROM singer", "forbidden_function"),
    ("SELECT rank() OVER (ORDER BY age) FROM singer", "forbidden_syntax"),
    ("SELECT * FROM generate_series(1, 10)", "forbidden_syntax"),
    ("SELECT * FROM pg_class", "forbidden_table"),
    ("SELECT * FROM information_schema.tables", "forbidden_table"),
    ("SELECT * FROM other.singer", "forbidden_table"),
    ("SELECT * FROM stadium", "forbidden_table"),
    ("SELECT name ~ 'a' FROM singer", "forbidden_operator"),
    ("SELECT name::regclass FROM singer", "forbidden_type"),
    ("SELECT current_user", "forbidden_syntax"),
    ("SELECT $1", "forbidden_syntax"),
    ("SELECT '" + "a" * 5000 + "'", "too_long"),
]


@pytest.mark.parametrize("sql", ALLOWED)
def test_plain_reads_are_allowed(sql):
    result = check_sql_pg(sql, TABLES)
    assert result.ok, result


@pytest.mark.parametrize("sql,reason", REJECTED)
def test_everything_else_is_rejected(sql, reason):
    result = check_sql_pg(sql, TABLES)
    assert not result.ok
    assert result.reason == reason


def test_without_a_table_list_system_tables_are_still_rejected():
    assert check_sql_pg("SELECT * FROM stadium").ok
    assert check_sql_pg("SELECT * FROM pg_authid").reason == "forbidden_table"


def test_quoted_and_escaped_names_resolve_before_the_check():
    assert check_sql_pg('SELECT "PG_SLEEP"(1)').ok is False
    assert check_sql_pg('SELECT U&"pg_sl\\0065ep"(1)').reason == "forbidden_function"
    assert check_sql_pg('SELECT "LOWER"(name) FROM singer', TABLES).reason == "forbidden_function"
