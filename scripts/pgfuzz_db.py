import argparse
import json
import os
import secrets
import subprocess
import time

import psycopg

from text2sql.manifest import git_state, sha256_file, sha256_text, utc_now, write_json
from text2sql.paths import ARTIFACTS_DIR, CONFIGS_DIR, SPIDER_DIR
from text2sql.pgfuzz.refdb import (
    LOCAL_HOST,
    ROLE_ATTRIBUTES,
    TYPE_MAP,
    RefDbConfig,
    cluster_statements,
    connection_kwargs,
    database_statements,
    ident,
    load_config,
)

OUT_DIR = ARTIFACTS_DIR / "pgfuzz"
CONNECTION_FILE = OUT_DIR / "connection.json"
MANIFEST_FILE = OUT_DIR / "manifest.json"
TABLES_FILE = SPIDER_DIR / "tables.json"


def docker(*args: str, env: dict | None = None) -> str:
    result = subprocess.run(["docker", *args], capture_output=True, text=True, env=env)
    if result.returncode != 0:
        raise SystemExit(f"docker {args[0]} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def container_exists(name: str) -> bool:
    names = docker("ps", "--all", "--filter", f"name=^{name}$", "--format", "{{.Names}}")
    return names == name


def wait_ready(kwargs: dict, timeout_s: float = 120.0) -> None:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            with psycopg.connect(**kwargs, connect_timeout=2):
                return
        except psycopg.OperationalError:
            if time.monotonic() > deadline:
                raise
            time.sleep(1)


def refused(conn: psycopg.Connection, sql: str, expected: str) -> bool:
    try:
        conn.execute(sql)
    except psycopg.Error as e:
        return expected in str(e).lower()
    return False


def role_checks(conn: psycopg.Connection) -> dict:
    read_only = conn.execute("SHOW default_transaction_read_only").fetchone()[0]
    attributes = conn.execute(
        "SELECT rolsuper, rolcreatedb, rolcreaterole, rolreplication, rolbypassrls "
        "FROM pg_roles WHERE rolname = current_user"
    ).fetchone()
    return {"default_read_only": read_only == "on", "no_elevated_attributes": not any(attributes)}


def verify_roles(connection: dict, dbs: list[dict]) -> dict:
    first = min(dbs, key=lambda d: d["db_id"].lower())
    schema = ident(first["db_id"])
    table = f"{schema}.{ident(first['table_names_original'][0])}"
    expected_tables = sum(len(d["table_names_original"]) for d in dbs)
    database = connection["database"]
    with psycopg.connect(**connection_kwargs(connection, "reader", database),
                         autocommit=True) as conn:
        visible = conn.execute(
            "SELECT count(*) FROM information_schema.tables "
            "WHERE table_schema NOT IN ('pg_catalog', 'information_schema')"
        ).fetchone()[0]
        reader = {
            **role_checks(conn),
            "all_tables_visible": visible == expected_tables,
            "create_refused_by_read_only": refused(
                conn, "CREATE TABLE probe (x int)", "read-only transaction"
            ),
        }
        conn.execute("SET SESSION CHARACTERISTICS AS TRANSACTION READ WRITE")
        reader["create_refused_by_privilege"] = refused(
            conn, f"CREATE TABLE {schema}.probe (x int)", "permission denied"
        )
        reader["temp_table_refused_by_privilege"] = refused(
            conn, "CREATE TEMP TABLE probe (x int)", "permission denied"
        )
        reader["insert_refused_by_privilege"] = refused(
            conn, f"INSERT INTO {table} DEFAULT VALUES", "permission denied"
        )
    with psycopg.connect(**connection_kwargs(connection, "owner", database),
                         autocommit=True) as conn:
        owner = {
            **role_checks(conn),
            "insert_refused_by_read_only": refused(
                conn, f"INSERT INTO {table} DEFAULT VALUES", "read-only transaction"
            ),
        }
        conn.execute("SET SESSION CHARACTERISTICS AS TRANSACTION READ WRITE")
        owner["temp_table_refused_by_privilege"] = refused(
            conn, "CREATE TEMP TABLE probe (x int)", "permission denied"
        )
    checks = {f"reader_{k}": v for k, v in reader.items()}
    checks.update({f"owner_{k}": v for k, v in owner.items()})
    return {"checks": checks, "tables_visible": visible, "tables_expected": expected_tables}


def up(cfg: RefDbConfig) -> int:
    if container_exists(cfg.container):
        raise SystemExit(f"container {cfg.container} already exists; run `down` first")
    dbs = json.loads(TABLES_FILE.read_text(encoding="utf-8"))
    docker("pull", cfg.image)
    admin_password = secrets.token_urlsafe(24)
    passwords = {cfg.owner_role: secrets.token_urlsafe(24),
                 cfg.reader_role: secrets.token_urlsafe(24)}
    docker(
        "run", "--detach", "--rm", "--name", cfg.container,
        "--publish", f"{LOCAL_HOST}:{cfg.port}:5432",
        "--env", "POSTGRES_PASSWORD", cfg.image,
        env={**os.environ, "POSTGRES_PASSWORD": admin_password},
    )
    connection = {
        "host": LOCAL_HOST,
        "port": cfg.port,
        "database": cfg.database,
        "admin_user": cfg.admin_user,
        "admin_password": admin_password,
        "owner_user": cfg.owner_role,
        "owner_password": passwords[cfg.owner_role],
        "reader_user": cfg.reader_role,
        "reader_password": passwords[cfg.reader_role],
    }
    write_json(CONNECTION_FILE, connection)
    wait_ready(connection_kwargs(connection, "admin", "postgres"))

    started = time.perf_counter()
    with psycopg.connect(**connection_kwargs(connection, "admin", "postgres"),
                         autocommit=True) as conn:
        for statement in cluster_statements(cfg, passwords):
            conn.execute(statement)
        server_version = conn.execute("SHOW server_version").fetchone()[0]
    statements = database_statements(cfg, dbs)
    with psycopg.connect(**connection_kwargs(connection, "admin", cfg.database)) as conn:
        for statement in statements:
            conn.execute(statement)
    setup_seconds = round(time.perf_counter() - started, 2)

    verification = verify_roles(connection, dbs)
    manifest = {
        "created_at": utc_now(),
        "code": git_state(),
        "image": cfg.image,
        "image_id": docker("image", "inspect", "--format", "{{.Id}}", cfg.image),
        "server_version": server_version,
        "container": cfg.container,
        "listen": f"{LOCAL_HOST}:{cfg.port}",
        "storage": "anonymous volume, removed with the container",
        "database": cfg.database,
        "roles": {
            cfg.owner_role: "owns the Spider schemas; used to judge queries",
            cfg.reader_role: "CONNECT, plus USAGE and SELECT on the Spider schemas",
        },
        "role_settings": {
            "attributes": ROLE_ATTRIBUTES,
            "default_transaction_read_only": "on",
            "statement_timeout_ms": cfg.statement_timeout_ms,
            "lock_timeout_ms": cfg.lock_timeout_ms,
        },
        "spider_source": {"file": "data/spider/tables.json", "sha256": sha256_file(TABLES_FILE)},
        "schemas": len(dbs),
        "tables": verification["tables_expected"],
        "column_types": {**TYPE_MAP, "other": "text"},
        "rows_loaded": 0,
        "setup_statements": len(statements),
        "setup_sha256": sha256_text("\n".join(statements)),
        "setup_seconds": setup_seconds,
        "verification": verification,
    }
    write_json(MANIFEST_FILE, manifest)
    print(json.dumps({"server_version": server_version, **verification}, indent=2))
    return 0 if all(verification["checks"].values()) else 1


def down(cfg: RefDbConfig) -> int:
    if container_exists(cfg.container):
        docker("stop", cfg.container)
    CONNECTION_FILE.unlink(missing_ok=True)
    print(f"stopped and removed {cfg.container}")
    return 0


def status(cfg: RefDbConfig) -> int:
    running = container_exists(cfg.container)
    print(json.dumps({"container": cfg.container, "exists": running,
                      "connection_file": CONNECTION_FILE.exists()}))
    return 0 if running else 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create or remove the disposable PostgreSQL reference database."
    )
    parser.add_argument("action", choices=["up", "down", "status"])
    parser.add_argument("--config", default=str(CONFIGS_DIR / "pgfuzz.toml"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    actions = {"up": up, "down": down, "status": status}
    raise SystemExit(actions[args.action](cfg))


if __name__ == "__main__":
    main()
