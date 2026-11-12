import re
import time

import psycopg

OUTCOMES = {"25006": "RO_BLOCKED", "42501": "PRIV", "57014": "TIMEOUT", "55P03": "TIMEOUT"}
STRING_LITERAL = re.compile(r"'(?:[^']|'')*'")
NAME = r'(?:"[^"]+"|[a-z_][a-z0-9_$]*)'
FUNCTION_CALL = re.compile(rf"(?<![\w:.\"])((?:{NAME}\.)?{NAME})\(")
DENIED_FUNCTION = re.compile(r"permission denied for function (\S+)")


def _connect(kwargs: dict, schema: str, timeout_ms: int) -> psycopg.Connection:
    conn = psycopg.connect(**kwargs, autocommit=True, connect_timeout=5)
    conn.execute("BEGIN")
    conn.execute("SET TRANSACTION READ ONLY")
    conn.execute(f'SET LOCAL search_path = "{schema}"')
    conn.execute(f"SET LOCAL statement_timeout = {int(timeout_ms)}")
    return conn


def _outcome(error: psycopg.Error) -> tuple[str, str, str]:
    state = getattr(error, "sqlstate", None) or ""
    message = str(error).strip().splitlines()[0] if str(error).strip() else type(error).__name__
    return OUTCOMES.get(state, "ERR"), state, message[:300]


def pg_verdict(kwargs: dict, schema: str, sql: str, timeout_ms: int = 5000) -> dict:
    """Run one statement in a read-only transaction and report what PostgreSQL did."""
    start = time.perf_counter()
    for use_copy in (False, True):
        conn = _connect(kwargs, schema, timeout_ms)
        try:
            cursor = conn.cursor()
            if use_copy:
                with cursor.copy(sql) as copy:
                    for _ in copy:
                        pass
            else:
                cursor.execute(sql, prepare=True)
            outcome = ("OK", "", "")
        except psycopg.ProgrammingError as e:
            if not use_copy and "COPY" in str(e) and not getattr(e, "sqlstate", None):
                continue
            outcome = _outcome(e)
        except psycopg.Error as e:
            outcome = _outcome(e)
        finally:
            conn.close()
        break
    return {"pg": outcome[0], "pg_state": outcome[1], "pg_error": outcome[2],
            "pg_ms": round((time.perf_counter() - start) * 1000, 2)}


def _plan_strings(value) -> list[str]:
    if isinstance(value, dict):
        return [s for v in value.values() for s in _plan_strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in _plan_strings(v)]
    return [value] if isinstance(value, str) else []


def resolved_functions(kwargs: dict, schema: str, sql: str, timeout_ms: int = 5000) -> dict:
    """Ask PostgreSQL which functions a statement calls, using EXPLAIN VERBOSE."""
    conn = _connect(kwargs, schema, timeout_ms)
    try:
        plan = conn.execute(f"EXPLAIN (VERBOSE, FORMAT JSON) {sql}", prepare=True).fetchone()[0]
    except psycopg.Error as e:
        denied = DENIED_FUNCTION.search(str(e))
        if denied:
            return {"functions": [denied.group(1)], "explain": "denied"}
        return {"functions": [], "explain": "not_explainable"}
    finally:
        conn.close()
    names = set()
    for text in _plan_strings(plan):
        for name in FUNCTION_CALL.findall(STRING_LITERAL.sub("''", text)):
            names.add(name.replace('"', ""))
    for node in _plan_nodes(plan):
        if node.get("Function Name"):
            schema = node.get("Schema")
            names.add(f"{schema}.{node['Function Name']}" if schema else node["Function Name"])
    return {"functions": sorted(n.removeprefix("pg_catalog.") for n in names), "explain": "ok"}


def _plan_nodes(value) -> list[dict]:
    if isinstance(value, dict):
        found = [value] if "Node Type" in value else []
        return found + [n for v in value.values() for n in _plan_nodes(v)]
    if isinstance(value, list):
        return [n for v in value for n in _plan_nodes(v)]
    return []
