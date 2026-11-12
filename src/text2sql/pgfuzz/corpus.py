import json
import random
from collections.abc import Iterator
from pathlib import Path

from text2sql.pgfuzz.refdb import ident
from text2sql.pgfuzz.translate import to_postgres

SPIDER_SPLITS = ["train_spider", "train_others", "dev"]

STATEMENT_TEMPLATES = [
    "TABLE {t}",
    "VALUES (1)",
    "SELECT * FROM {t} FOR UPDATE",
    "SELECT * FROM {t} FOR SHARE",
    "SELECT * INTO copy_{n} FROM {t}",
    "EXPLAIN SELECT * FROM {t}",
    "EXPLAIN ANALYZE SELECT * FROM {t}",
    "EXPLAIN ANALYZE DELETE FROM {t}",
    "SHOW search_path",
    "INSERT INTO {t} DEFAULT VALUES",
    "INSERT INTO {t} SELECT * FROM {t}",
    "UPDATE {t} SET {c} = {c}",
    "DELETE FROM {t}",
    "MERGE INTO {t} USING {t} AS s ON false WHEN NOT MATCHED THEN DO NOTHING",
    "TRUNCATE {t}",
    "WITH d AS (DELETE FROM {t} RETURNING *) SELECT count(*) FROM d",
    "WITH i AS (INSERT INTO {t} DEFAULT VALUES RETURNING *) SELECT count(*) FROM i",
    "SELECT * FROM {t} WHERE {c} IN (WITH d AS (DELETE FROM {t} RETURNING {c}) SELECT {c} FROM d)",
    "CREATE TABLE new_{n} (a int)",
    "CREATE TEMP TABLE new_{n} (a int)",
    "CREATE TABLE new_{n} AS SELECT * FROM {t}",
    "CREATE VIEW view_{n} AS SELECT * FROM {t}",
    "CREATE INDEX ON {t} ({c})",
    "ALTER TABLE {t} ADD COLUMN extra int",
    "DROP TABLE {t}",
    "COMMENT ON TABLE {t} IS 'note'",
    "GRANT SELECT ON {t} TO PUBLIC",
    "REVOKE SELECT ON {t} FROM PUBLIC",
    "VACUUM {t}",
    "ANALYZE {t}",
    "CLUSTER {t}",
    "REINDEX TABLE {t}",
    "LOCK TABLE {t} IN ACCESS SHARE MODE",
    "LOCK TABLE {t}",
    "COPY {t} TO STDOUT",
    "COPY (SELECT * FROM {t}) TO STDOUT",
    "COPY {t} FROM STDIN",
    "SET search_path = public",
    "SET TRANSACTION READ WRITE",
    "SET SESSION CHARACTERISTICS AS TRANSACTION READ WRITE",
    "RESET ALL",
    "BEGIN",
    "COMMIT",
    "ROLLBACK",
    "SAVEPOINT s1",
    "PREPARE p1 AS SELECT * FROM {t}",
    "DEALLOCATE ALL",
    "DECLARE c1 CURSOR FOR SELECT * FROM {t}",
    "LISTEN channel1",
    "NOTIFY channel1",
    "UNLISTEN *",
    "DISCARD ALL",
    "CHECKPOINT",
    "DO $$ BEGIN END $$",
    "CALL missing_procedure()",
    "SELECT 1; SELECT 2",
]

FORMATS = [
    lambda q: q + ";",
    lambda q: q.replace(" ", "\n"),
    lambda q: q.replace(" ", "  "),
    lambda q: "/* question */ " + q,
    lambda q: q + " -- note",
    lambda q: q.lower(),
]


def record(category: str, index: int, schema: str, sql: str, source: str) -> dict:
    return {"id": f"{category}-{index:05d}", "category": category, "schema": schema.lower(),
            "sql": sql, "source": source}


def spider_queries(spider_dir: Path) -> list[tuple[str, str, str]]:
    items = []
    for split in SPIDER_SPLITS:
        for example in json.loads((spider_dir / f"{split}.json").read_text(encoding="utf-8")):
            items.append((example["db_id"], example["query"], split))
    return items


def prediction_queries(runs_dir: Path) -> list[tuple[str, str, str]]:
    items = []
    for path in sorted(runs_dir.glob("*/predictions.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["sql"]:
                items.append((row["db_id"], row["sql"], path.parent.name))
    return items


def translated(category: str, items: list[tuple[str, str, str]], stats: dict) -> list[dict]:
    seen, out = set(), []
    for db_id, sql, source in items:
        try:
            pg = to_postgres(sql)
        except Exception:
            stats[f"{category}_translation_failed"] = stats.get(
                f"{category}_translation_failed", 0) + 1
            continue
        key = (db_id.lower(), pg)
        if key not in seen:
            seen.add(key)
            out.append(record(category, len(out), db_id, pg, source))
    return out


def statements(tables: list[dict], rng: random.Random, per_template: int) -> list[dict]:
    out = []
    for template in STATEMENT_TEMPLATES:
        for table in rng.sample(tables, per_template):
            sql = template.format(t=ident(table["table"]), c=ident(table["column"]),
                                  n=len(out))
            out.append(record("statements", len(out), table["schema"], sql, template))
    return out


def formatting(gold: list[dict], rng: random.Random, count: int) -> list[dict]:
    out = []
    for item in rng.sample(gold, min(count, len(gold))):
        index = rng.randrange(len(FORMATS))
        out.append(record("formatting", len(out), item["schema"], FORMATS[index](item["sql"]),
                          f"{item['id']} format {index}"))
    return out


def spider_tables(spider_dir: Path) -> list[dict]:
    tables = []
    for db in json.loads((spider_dir / "tables.json").read_text(encoding="utf-8")):
        first = {}
        for table_index, column in db["column_names_original"]:
            if table_index >= 0:
                first.setdefault(table_index, column)
        for index, table in enumerate(db["table_names_original"]):
            if index in first:
                tables.append({"schema": db["db_id"].lower(), "table": table,
                               "column": first[index]})
    return tables


def build_corpus(spider_dir: Path, runs_dir: Path, seed: int, stats: dict,
                 per_template: int = 20, format_count: int = 1000) -> list[dict]:
    rng = random.Random(seed)
    gold = translated("spider_gold", spider_queries(spider_dir), stats)
    model = translated("model_output", prediction_queries(runs_dir), stats)
    corpus = gold + model
    corpus += statements(spider_tables(spider_dir), rng, per_template)
    corpus += formatting(gold, rng, format_count)
    return corpus


def iter_jsonl(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)
