import json
from dataclasses import dataclass
from pathlib import Path

from text2sql.config import load_toml

LOCAL_HOST = "127.0.0.1"
TYPE_MAP = {"number": "numeric"}
DEFAULT_TYPE = "text"
ROLE_ATTRIBUTES = "NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS"


@dataclass(frozen=True)
class RefDbConfig:
    image: str
    container: str
    port: int
    database: str
    admin_user: str
    owner_role: str
    reader_role: str
    statement_timeout_ms: int
    lock_timeout_ms: int


def load_config(path: Path) -> RefDbConfig:
    raw = load_toml(path)
    raw.pop("name", None)
    return RefDbConfig(**raw)


def ident(name: str) -> str:
    return '"' + name.lower().replace('"', '""') + '"'


def quote_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def table_statements(db: dict) -> list[str]:
    schema = ident(db["db_id"])
    columns: dict[int, list[str]] = {i: [] for i in range(len(db["table_names_original"]))}
    pairs = zip(db["column_names_original"], db["column_types"], strict=True)
    for (table_index, column), column_type in pairs:
        if table_index >= 0:
            pg_type = TYPE_MAP.get(column_type, DEFAULT_TYPE)
            columns[table_index].append(f"{ident(column)} {pg_type}")
    return [f"CREATE TABLE {schema}.{ident(table)} ({', '.join(columns[index])})"
            for index, table in enumerate(db["table_names_original"])]


def cluster_statements(cfg: RefDbConfig, passwords: dict[str, str]) -> list[str]:
    statements = []
    for role in (cfg.owner_role, cfg.reader_role):
        name = ident(role)
        statements += [
            f"CREATE ROLE {name} LOGIN PASSWORD {quote_literal(passwords[role])} "
            f"{ROLE_ATTRIBUTES}",
            f"ALTER ROLE {name} SET default_transaction_read_only = on",
            f"ALTER ROLE {name} SET statement_timeout = {int(cfg.statement_timeout_ms)}",
            f"ALTER ROLE {name} SET lock_timeout = {int(cfg.lock_timeout_ms)}",
        ]
    statements.append(f"CREATE DATABASE {ident(cfg.database)}")
    return statements


def database_statements(cfg: RefDbConfig, dbs: list[dict]) -> list[str]:
    owner, reader = ident(cfg.owner_role), ident(cfg.reader_role)
    database = ident(cfg.database)
    ordered = sorted(dbs, key=lambda d: d["db_id"].lower())
    statements = [
        f"REVOKE ALL ON DATABASE {database} FROM PUBLIC",
        f"GRANT CONNECT ON DATABASE {database} TO {owner}, {reader}",
        "REVOKE ALL ON SCHEMA public FROM PUBLIC",
    ]
    statements += [f"CREATE SCHEMA {ident(d['db_id'])} AUTHORIZATION {owner}" for d in ordered]
    statements.append(f"SET ROLE {owner}")
    for db in ordered:
        schema = ident(db["db_id"])
        statements += table_statements(db)
        statements += [
            f"GRANT USAGE ON SCHEMA {schema} TO {reader}",
            f"GRANT SELECT ON ALL TABLES IN SCHEMA {schema} TO {reader}",
        ]
    statements.append("RESET ROLE")
    return statements


def connection_kwargs(connection: dict, user: str, dbname: str) -> dict:
    if connection["host"] != LOCAL_HOST:
        raise ValueError("the reference database must run on 127.0.0.1")
    return {
        "host": connection["host"],
        "port": connection["port"],
        "dbname": dbname,
        "user": connection[f"{user}_user"],
        "password": connection[f"{user}_password"],
    }


def read_connection(path: Path) -> dict:
    connection = json.loads(Path(path).read_text(encoding="utf-8"))
    connection_kwargs(connection, "reader", connection["database"])
    return connection
