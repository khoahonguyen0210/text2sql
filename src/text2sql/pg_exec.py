import re
import time

from text2sql.sqlite_exec import DEFAULT_MAX_ROWS, DEFAULT_TIMEOUT_S, ExecResult

SCHEMA_NAME = re.compile(r"^[a-z_][a-z0-9_]*$")
DENIED_STATES = {"25006", "42501"}
TIMEOUT_STATES = {"57014", "55P03"}


def execute_readonly_pg(
    connect_kwargs: dict,
    schema: str,
    sql: str,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> ExecResult:
    """Run one SELECT in a read-only transaction through a server-side cursor."""
    import psycopg

    start = time.perf_counter()
    if not SCHEMA_NAME.match(schema):
        return ExecResult("error", error="unknown schema")
    query = sql.strip().rstrip(";").strip()
    try:
        conn = psycopg.connect(**connect_kwargs, autocommit=True,
                               connect_timeout=max(1, int(timeout_s)))
    except psycopg.Error:
        return ExecResult("error", error="open failed")
    try:
        with conn.transaction(force_rollback=True):
            conn.execute("SET TRANSACTION READ ONLY")
            conn.execute(f"SET LOCAL statement_timeout = {int(timeout_s * 1000)}")
            conn.execute(f'SET LOCAL search_path = "{schema}"')
            # DECLARE ... CURSOR FOR accepts only a single query, never a write.
            with conn.cursor(name="text2sql_query") as cursor:
                cursor.execute(query)
                rows = cursor.fetchmany(max_rows + 1)
                columns = [d.name for d in cursor.description or []]
        truncated = len(rows) > max_rows
        return ExecResult("ok", [tuple(r) for r in rows[:max_rows]], columns, truncated,
                          elapsed_ms=_ms(start))
    except psycopg.Error as e:
        state = getattr(e, "sqlstate", None) or ""
        if state in TIMEOUT_STATES:
            return ExecResult("timeout", error="time limit reached", elapsed_ms=_ms(start))
        status = "denied" if state in DENIED_STATES else "error"
        message = str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__
        return ExecResult(status, error=message, elapsed_ms=_ms(start))
    finally:
        conn.close()


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 3)
