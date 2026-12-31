import sqlglot
from sqlglot import exp


def gold_tables(sql: str) -> set[str]:
    return {t.name.lower() for t in sqlglot.parse_one(sql, read="sqlite").find_all(exp.Table)}


def right_calls(calls: list[dict]) -> int:
    right, listed, described = 0, False, False
    for call in calls:
        tool, failed = call["tool"], bool(call["error"])
        if tool == "list_tables" and not listed:
            listed = True
            right += 1
        elif tool == "describe_schema" and listed and not failed:
            described = True
            right += 1
        elif tool == "run_readonly_query" and described and not failed:
            right += 1
    return right


def tool_metrics(traces: list[dict], gold_sql: dict[str, str]) -> dict:
    calls = sum(len(t["calls"]) for t in traces)
    right = [right_calls(t["calls"]) for t in traces]
    clean = sum(n == len(t["calls"]) and t["ready"]
                for n, t in zip(right, traces, strict=True))
    covered = sum(gold_tables(gold_sql[t["id"]]) <= set(t["described"]) for t in traces)
    failed_first = [t for t in traces if t["attempts"][0]["status"] != "ok"]
    recovered = sum(t["attempts"][-1]["status"] == "ok" for t in failed_first)
    n = len(traces)
    return {
        "questions": n,
        "tool_calls": calls,
        "right_tool_calls": sum(right),
        "right_tool_call_rate": sum(right) / calls if calls else 0.0,
        "all_calls_right": clean,
        "all_calls_right_rate": clean / n if n else 0.0,
        "needed_tables_described": covered,
        "needed_tables_described_rate": covered / n if n else 0.0,
        "first_query_failed": len(failed_first),
        "runs_after_fixing": recovered,
    }
