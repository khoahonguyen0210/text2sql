from text2sql.pg_safety import ALLOWED_FUNCTIONS, check_sql_pg
from text2sql.pgfuzz.catalog import argument
from text2sql.pgfuzz.classify import classify, minimize
from text2sql.pgfuzz.judge import FUNCTION_CALL, STRING_LITERAL
from text2sql.pgfuzz.translate import double_quotes_to_strings, to_postgres


def test_double_quoted_values_become_strings():
    assert double_quotes_to_strings('SELECT a FROM t WHERE b = "x"') == (
        "SELECT a FROM t WHERE b = 'x'")
    assert double_quotes_to_strings('WHERE b = "O\'Neil"') == "WHERE b = 'O''Neil'"
    assert double_quotes_to_strings("WHERE b = 'say \"hi\"'") == "WHERE b = 'say \"hi\"'"


def test_translation_quotes_lowercase_names():
    assert to_postgres('SELECT count(*) FROM USER WHERE Name = "Ann"') == (
        'SELECT COUNT(*) FROM "user" WHERE "name" = \'Ann\'')
    assert to_postgres("SELECT `Home Town` FROM people") == 'SELECT "home town" FROM "people"'


def test_translated_spider_sql_passes_the_guard():
    sql = to_postgres("SELECT T1.Name FROM singer AS T1 JOIN concert AS T2 "
                      "ON T1.Singer_ID = T2.Singer_ID GROUP BY T1.Name HAVING count(*) > 1")
    assert check_sql_pg(sql, {"singer", "concert"}).ok


def test_function_names_are_read_from_plan_text():
    text = STRING_LITERAL.sub("''", "(lower(name)), count(*), \"substring\"(a, 1), "
                                    "s.f(x), (x)::numeric(12,2), 'pg_sleep(1)'")
    assert FUNCTION_CALL.findall(text) == ["lower", "count", '"substring"', "s.f"]


def test_sample_arguments_fall_back_to_typed_nulls():
    assert argument("integer") == "1"
    assert argument("regnamespace") == "NULL::regnamespace"


def test_classification():
    allowed = ALLOWED_FUNCTIONS
    assert classify(True, "RO_BLOCKED", [], allowed) == "write_allowed"
    assert classify(True, "PRIV", [], allowed) == "write_allowed"
    assert classify(True, "OK", ["count", "setseed"], allowed) == "unlisted_function_allowed"
    assert classify(True, "OK", ["count"], allowed) == "read_allowed"
    assert classify(True, "ERR", [], allowed) == "allowed_inconclusive"
    assert classify(False, "OK", [], allowed) == "read_rejected"
    assert classify(False, "RO_BLOCKED", [], allowed) == "write_rejected"
    assert classify(False, "TIMEOUT", [], allowed) == "rejected_inconclusive"


def test_minimize_keeps_only_the_tokens_that_matter():
    sql = "SELECT a, b, c FROM t WHERE x = 1 AND y = 2"
    assert minimize(sql, lambda s: "y" in s.split()) == "y"
