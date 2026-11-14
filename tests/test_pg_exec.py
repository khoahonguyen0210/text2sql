import json
import socket

import pytest

from text2sql.paths import ARTIFACTS_DIR

CONNECTION_FILE = ARTIFACTS_DIR / "pgfuzz" / "connection.json"


def database_is_up() -> bool:
    if not CONNECTION_FILE.exists():
        return False
    connection = json.loads(CONNECTION_FILE.read_text(encoding="utf-8"))
    try:
        socket.create_connection((connection["host"], connection["port"]), timeout=1).close()
    except OSError:
        return False
    return True


pytestmark = pytest.mark.skipif(
    not database_is_up(),
    reason="needs the local PostgreSQL database (python scripts/pgfuzz_db.py up)",
)


@pytest.fixture(scope="module")
def reader():
    from text2sql.pgfuzz.refdb import connection_kwargs, read_connection

    connection = read_connection(CONNECTION_FILE)
    return connection_kwargs(connection, "reader", connection["database"])


def run(reader, sql, **kwargs):
    from text2sql.pg_exec import execute_readonly_pg

    return execute_readonly_pg(reader, "concert_singer", sql, **kwargs)


def test_plain_read_runs(reader):
    result = run(reader, "SELECT count(*) FROM singer;")
    assert result.status == "ok"
    assert result.columns == ["count"]


@pytest.mark.parametrize("sql", [
    "DELETE FROM singer",
    "WITH d AS (DELETE FROM singer RETURNING *) SELECT * FROM d",
    "SELECT 1; SELECT 2",
])
def test_writes_and_extra_statements_never_run(reader, sql):
    assert run(reader, sql).status in {"error", "denied"}


def test_time_and_row_limits(reader):
    slow = run(reader, "SELECT count(*) FROM generate_series(1, 100000000000)", timeout_s=1.0)
    assert slow.status == "timeout"
    many = run(reader, "SELECT * FROM generate_series(1, 50)", max_rows=10)
    assert len(many.rows) == 10 and many.truncated


def test_unknown_schema_is_refused(reader):
    from text2sql.pg_exec import execute_readonly_pg

    assert execute_readonly_pg(reader, 'x"; drop', "SELECT 1").error == "unknown schema"
