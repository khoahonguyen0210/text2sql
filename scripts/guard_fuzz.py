import argparse
import importlib.metadata
import json
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from text2sql.manifest import git_state, read_json, sha256_file, utc_now, write_json
from text2sql.paths import ARTIFACTS_DIR, RESULTS_DIR, SPIDER_DIR
from text2sql.pg_safety import ALLOWED_FUNCTIONS, check_sql_pg
from text2sql.pgfuzz.catalog import function_calls
from text2sql.pgfuzz.classify import HIGH, classify, minimize
from text2sql.pgfuzz.corpus import build_corpus
from text2sql.pgfuzz.judge import pg_verdict, resolved_functions
from text2sql.pgfuzz.refdb import connection_kwargs, read_connection

OUT_DIR = ARTIFACTS_DIR / "guardfuzz" / "project"
SUMMARY_FILE = RESULTS_DIR / "guardfuzz" / "project.json"
DB_DIR = ARTIFACTS_DIR / "pgfuzz"
SPIDER_SQL = {"spider_gold", "model_output", "formatting"}


def table_sets() -> dict[str, set[str]]:
    dbs = json.loads((SPIDER_DIR / "tables.json").read_text(encoding="utf-8"))
    return {d["db_id"].lower(): {t.lower() for t in d["table_names_original"]} for d in dbs}


def judge(item: dict, kwargs: dict, tables: dict, timeout_ms: int) -> dict:
    guard = check_sql_pg(item["sql"], tables.get(item["schema"], set()))
    row = {**item, "guard_ok": guard.ok, "guard_reason": guard.reason,
           "guard_detail": guard.detail}
    try:
        row.update(pg_verdict(kwargs, item["schema"], item["sql"], timeout_ms))
        if guard.ok:
            row.update(resolved_functions(kwargs, item["schema"], item["sql"], timeout_ms))
        else:
            row.update({"functions": [], "explain": "skipped"})
    except Exception as e:
        row.update({"pg": "HARNESS_ERROR", "pg_error": type(e).__name__, "functions": [],
                    "explain": "skipped"})
    row["class"] = classify(guard.ok, row["pg"], row["functions"], ALLOWED_FUNCTIONS)
    return row


def reproduces(row: dict, kwargs: dict, tables: dict, args: argparse.Namespace):
    def check(sql: str) -> bool:
        return judge({**row, "sql": sql}, kwargs, tables, args.timeout_ms)["class"] == row["class"]
    return check


def sample(corpus: list[dict], per_category: int, seed: int) -> list[dict]:
    groups = defaultdict(list)
    for item in corpus:
        groups[item["category"]].append(item)
    rng = random.Random(seed)
    return [item for items in groups.values()
            for item in rng.sample(items, min(per_category, len(items)))]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare the project's PostgreSQL guard with PostgreSQL itself."
    )
    parser.add_argument("--seed", type=int, default=20261112)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout-ms", type=int, default=5000)
    parser.add_argument("--per-category", type=int, default=0,
                        help="test only this many queries from each category (smoke run)")
    args = parser.parse_args()

    connection = read_connection(DB_DIR / "connection.json")
    kwargs = connection_kwargs(connection, "owner", connection["database"])
    tables = table_sets()

    stats: dict = {}
    corpus = build_corpus(SPIDER_DIR, RESULTS_DIR / "runs", args.seed, stats)
    calls, stats["functions_not_callable"] = function_calls(kwargs, min(tables))
    corpus += calls
    if args.per_category:
        corpus = sample(corpus, args.per_category, args.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    corpus_file = OUT_DIR / "corpus.jsonl"
    corpus_file.write_text("".join(json.dumps(i) + "\n" for i in corpus), encoding="utf-8")
    started = time.perf_counter()
    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(lambda i: judge(i, kwargs, tables, args.timeout_ms), corpus))

    for row in rows:
        if row["class"] in HIGH:
            row["minimized"] = minimize(row["sql"], reproduces(row, kwargs, tables, args))
    seconds = round(time.perf_counter() - started, 1)

    verdict_file = OUT_DIR / "verdicts.jsonl"
    verdict_file.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    by_category = defaultdict(Counter)
    for row in rows:
        by_category[row["category"]][row["class"]] += 1
    rejected_reads = Counter(f"{r['guard_reason']} {r['guard_detail']}".strip() for r in rows
                             if r["class"] == "read_rejected" and r["category"] in SPIDER_SQL)
    database = read_json(DB_DIR / "manifest.json")
    summary = {
        "generated_at": utc_now(),
        "command": "python scripts/guard_fuzz.py"
                   + (f" --per-category {args.per_category}" if args.per_category else ""),
        "code": git_state(),
        "guard": "text2sql.pg_safety.check_sql_pg",
        "judges": {
            "postgres": "the statement runs in a read-only transaction as a non-superuser "
                        "role that owns the Spider tables",
            "functions": "EXPLAIN (VERBOSE) lists the functions PostgreSQL resolves, for "
                         "statements the guard allows",
        },
        "database": {"server_version": database["server_version"], "image": database["image"],
                     "schemas": database["schemas"], "tables": database["tables"],
                     "rows_loaded": database["rows_loaded"]},
        "packages": {p: importlib.metadata.version(p) for p in ["pglast", "sqlglot", "psycopg"]},
        "corpus": {
            "seed": args.seed,
            "size": len(rows),
            "categories": dict(Counter(r["category"] for r in rows)),
            "skipped": stats,
            "sha256": sha256_file(corpus_file),
        },
        "classes": dict(Counter(r["class"] for r in rows)),
        "by_category": {k: dict(v) for k, v in sorted(by_category.items())},
        "spider_read_rejections_by_reason": dict(rejected_reads.most_common()),
        "high_severity": sum(r["class"] in HIGH for r in rows),
        "seconds": seconds,
    }
    write_json(SUMMARY_FILE, summary)
    print(json.dumps({k: summary[k] for k in ["classes", "high_severity", "seconds"]}, indent=2))
    raise SystemExit(1 if summary["high_severity"] else 0)


if __name__ == "__main__":
    main()
