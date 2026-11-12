import json

import pytest

from text2sql.paths import CONFIGS_DIR
from text2sql.pgfuzz.refdb import (
    RefDbConfig,
    cluster_statements,
    connection_kwargs,
    database_statements,
    ident,
    load_config,
    quote_literal,
    read_connection,
    table_statements,
)

CFG = RefDbConfig(
    image="postgres:18.6@sha256:abc",
    container="c",
    port=55432,
    database="fuzz",
    admin_user="postgres",
    owner_role="fuzz_owner",
    reader_role="fuzz_ro",
    statement_timeout_ms=5000,
    lock_timeout_ms=1000,
)

DB = {
    "db_id": "Concert_Singer",
    "table_names_original": ["Singer", "Home"],
    "column_names_original": [[-1, "*"], [0, "Singer_ID"], [0, "Name"], [1, "Home Town"],
                              [1, "%_Change"]],
    "column_types": ["text", "number", "text", "time", "number"],
}


def test_ident_lowercases_and_escapes():
    assert ident("Singer") == '"singer"'
    assert ident("Home Town") == '"home town"'
    assert ident('a"b') == '"a""b"'


def test_quote_literal_escapes_single_quotes():
    assert quote_literal("it's") == "'it''s'"


def test_table_statements_map_types_and_skip_star():
    assert table_statements(DB) == [
        'CREATE TABLE "concert_singer"."singer" ("singer_id" numeric, "name" text)',
        'CREATE TABLE "concert_singer"."home" ("home town" text, "%_change" numeric)',
    ]


def test_table_statements_reject_mismatched_types():
    broken = {**DB, "column_types": DB["column_types"][:-1]}
    with pytest.raises(ValueError):
        table_statements(broken)


def test_cluster_statements_create_two_limited_read_only_roles():
    statements = cluster_statements(CFG, {"fuzz_owner": "a", "fuzz_ro": "b"})
    creates = [s for s in statements if s.startswith("CREATE ROLE")]
    assert [s.split()[2] for s in creates] == ['"fuzz_owner"', '"fuzz_ro"']
    for statement in creates:
        for attribute in ["NOSUPERUSER", "NOCREATEDB", "NOCREATEROLE", "NOREPLICATION",
                          "NOBYPASSRLS"]:
            assert attribute in statement
    for role in ['"fuzz_owner"', '"fuzz_ro"']:
        assert f"ALTER ROLE {role} SET default_transaction_read_only = on" in statements
        assert f"ALTER ROLE {role} SET statement_timeout = 5000" in statements


def test_database_statements_give_tables_to_owner_and_reads_to_reader():
    other = {**DB, "db_id": "apartment_rentals"}
    statements = database_statements(CFG, [DB, other])
    assert statements[:3] == [
        'REVOKE ALL ON DATABASE "fuzz" FROM PUBLIC',
        'GRANT CONNECT ON DATABASE "fuzz" TO "fuzz_owner", "fuzz_ro"',
        "REVOKE ALL ON SCHEMA public FROM PUBLIC",
    ]
    schemas = [s for s in statements if s.startswith("CREATE SCHEMA")]
    assert schemas == ['CREATE SCHEMA "apartment_rentals" AUTHORIZATION "fuzz_owner"',
                       'CREATE SCHEMA "concert_singer" AUTHORIZATION "fuzz_owner"']
    first_table = next(i for i, s in enumerate(statements) if s.startswith("CREATE TABLE"))
    assert statements.index('SET ROLE "fuzz_owner"') < first_table
    assert statements[-1] == "RESET ROLE"
    grants = [s for s in statements if s.startswith("GRANT") and "SCHEMA" in s]
    assert all(s.endswith('TO "fuzz_ro"') for s in grants)
    assert database_statements(CFG, [other, DB]) == statements


def test_connection_must_be_local(tmp_path):
    connection = {"host": "10.0.0.5", "port": 5432, "database": "fuzz",
                  "reader_user": "fuzz_ro", "reader_password": "pw"}
    path = tmp_path / "connection.json"
    path.write_text(json.dumps(connection), encoding="utf-8")
    with pytest.raises(ValueError):
        read_connection(path)
    path.write_text(json.dumps({**connection, "host": "127.0.0.1"}), encoding="utf-8")
    assert connection_kwargs(read_connection(path), "reader", "fuzz")["user"] == "fuzz_ro"


def test_config_pins_the_image_by_digest():
    cfg = load_config(CONFIGS_DIR / "pgfuzz.toml")
    assert "@sha256:" in cfg.image
    assert len({cfg.admin_user, cfg.owner_role, cfg.reader_role}) == 3
