import psycopg

SAMPLES = {
    "smallint": "1", "integer": "1", "bigint": "1", "numeric": "1", "real": "1",
    "double precision": "0.5", "text": "'a'", "character varying": "'a'", "character": "'a'",
    '"char"': "'a'", "name": "'a'", "boolean": "true", "date": "'2020-01-01'",
    "timestamp without time zone": "'2020-01-01'", "timestamp with time zone": "'2020-01-01'",
    "time without time zone": "'00:00'", "interval": "'1 second'", "bytea": "'\\x00'",
    "json": "'{}'", "jsonb": "'{}'", "uuid": "'00000000-0000-0000-0000-000000000000'",
    "oid": "0", "regclass": "'pg_class'", "anyelement": "1", "anycompatible": "1", "any": "1",
    "anyarray": "ARRAY[1]", "anycompatiblearray": "ARRAY[1]", "integer[]": "ARRAY[1]",
    "text[]": "ARRAY['a']",
}
NOT_CALLABLE = {
    "internal", "cstring", "trigger", "event_trigger", "language_handler", "fdw_handler",
    "index_am_handler", "tsm_handler", "table_am_handler", "record",
}

FUNCTIONS_QUERY = """
SELECT p.proname, p.prokind, format_type(p.prorettype, NULL),
       coalesce(array(SELECT format_type(t, NULL) FROM unnest(p.proargtypes) AS t), '{}')
FROM pg_proc p
WHERE p.pronamespace = 'pg_catalog'::regnamespace AND p.prokind IN ('f', 'a', 'w')
ORDER BY p.oid
"""


def argument(type_name: str) -> str:
    return SAMPLES.get(type_name, f"NULL::{type_name}")


def function_calls(kwargs: dict, schema: str) -> tuple[list[dict], int]:
    with psycopg.connect(**kwargs, autocommit=True) as conn:
        rows = conn.execute(FUNCTIONS_QUERY).fetchall()
    calls, skipped, seen = [], 0, set()
    for name, kind, returns, arg_types in rows:
        if returns in NOT_CALLABLE or any(t in NOT_CALLABLE for t in arg_types):
            skipped += 1
            continue
        call = f'"{name}"({", ".join(argument(t) for t in arg_types)})'
        sql = f"SELECT {call} OVER ()" if kind == "w" else f"SELECT {call}"
        if sql not in seen:
            seen.add(sql)
            calls.append({"id": f"functions-{len(calls):05d}", "category": "functions",
                          "schema": schema, "sql": sql, "source": f"pg_catalog.{name}"})
    return calls, skipped
