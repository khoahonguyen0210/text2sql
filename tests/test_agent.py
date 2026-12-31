import asyncio
import sqlite3

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from tests.conftest import TOY_TABLES
from text2sql.agent.graph import MAX_TOOL_CALLS, SqlAgent
from text2sql.agent.hints import error_hint
from text2sql.agent.metrics import gold_tables, tool_metrics
from text2sql.agent.tools import DatabaseTools, ToolInputError
from text2sql.data.schema import schema_from_spider
from text2sql.manifest import sha256_file
from text2sql.serving.mcp_database import create_database_server

LIST = ("list_tables", {})
DESCRIBE = ("describe_schema", {"tables": ["singer"]})
RUN = ("run_readonly_query", {"sql": "SELECT 1"})
GOOD = "SELECT count(*) FROM singer"
BAD = "SELECT year FROM singer"


class FakeClient:
    def __init__(self, calls=(LIST, DESCRIBE, RUN), texts=(GOOD,)):
        self.calls = list(calls)
        self.texts = list(texts)
        self.prompts = []

    def tool_call(self, model, messages, tools):
        return self.calls.pop(0) if len(self.calls) > 1 else self.calls[0]

    def text(self, model, messages, temperature=0.0):
        self.prompts.append((model, messages))
        return self.texts.pop(0) if len(self.texts) > 1 else self.texts[0]


@pytest.fixture
def tools(toy_db):
    return DatabaseTools({"toy": schema_from_spider(TOY_TABLES)}, {"toy": toy_db}, max_rows=3)


def run(tools, client, **options):
    agent = SqlAgent(tools, client, "planner", "writer", "fixer", **options)
    return agent.run("How many singers?", "toy")


def test_list_and_describe(tools):
    assert tools.list_tables("toy") == ["singer", "concert"]
    ddl = tools.describe_schema("toy", ["SINGER"])
    assert "CREATE TABLE singer" in ddl and "concert" not in ddl
    assert "FOREIGN KEY" in tools.describe_schema("toy", ["singer", "concert"])


@pytest.mark.parametrize("names", [[], ["missing"], ["singer", "missing"]])
def test_describe_rejects_bad_names(tools, names):
    with pytest.raises(ToolInputError, match="Tables: singer, concert"):
        tools.describe_schema("toy", names)


@pytest.mark.parametrize("db_id", ["other", "../toy", ""])
def test_unknown_database_is_rejected_by_every_tool(tools, db_id):
    for call in (lambda: tools.list_tables(db_id),
                 lambda: tools.describe_schema(db_id, ["singer"]),
                 lambda: tools.run_readonly_query(db_id, GOOD)):
        with pytest.raises(ToolInputError):
            call()


def test_query_returns_limited_rows(tools):
    result = tools.run_readonly_query("toy", "SELECT name FROM singer")
    assert (result.status, len(result.rows), result.truncated) == ("ok", 3, True)


@pytest.mark.parametrize("sql", [
    "DELETE FROM singer",
    "DROP TABLE singer",
    "UPDATE singer SET age = 1",
    "INSERT INTO singer VALUES (9, 'x', 'y', 1)",
    "PRAGMA writable_schema = 1",
    "ATTACH DATABASE 'x.db' AS x",
    "SELECT 1; DELETE FROM singer",
    "SELECT load_extension('x')",
    "WITH x AS (SELECT 1) DELETE FROM singer",
    "",
])
def test_unsafe_sql_never_reaches_the_database(tools, toy_db, monkeypatch, sql):
    before = sha256_file(toy_db)

    def refuse(*args, **kwargs):
        raise AssertionError("the database was opened")

    monkeypatch.setattr(sqlite3, "connect", refuse)
    assert tools.run_readonly_query("toy", sql).status == "blocked"
    assert sha256_file(toy_db) == before


@pytest.mark.parametrize("sql, error, expected", [
    (BAD, "no such column: year", "year is in concert."),
    ("SELECT T1.year FROM singer AS T1", "no such column: T1.year",
     "T1 is singer, with columns singer_id, name, country, age. year is in concert."),
    ("SELECT nam FROM singer", "no such column: nam", "No table has nam. Close names: singer.name"),
    ("SELECT 1 FROM singers", "no such table: singers", "The tables are singer, concert."),
    ("SELECT", "near SELECT: syntax error", ""),
    ("SELECT ((", "no such column: x.year", "year is in concert."),
])
def test_error_hint(sql, error, expected):
    assert expected in error_hint(schema_from_spider(TOY_TABLES), sql, error)


def test_agent_reads_every_table_by_default(tools):
    client = FakeClient()
    state = run(tools, client)
    assert [c["tool"] for c in state["calls"]] == ["list_tables", "describe_schema"]
    assert state["result"]["rows"] == [[4]]
    assert "concert" in client.prompts[0][1][1]["content"]


def test_model_picks_the_tools_and_tables(tools):
    client = FakeClient()
    state = run(tools, client, pick_tables=True)
    assert [c["tool"] for c in state["calls"]] == [
        "list_tables", "describe_schema", "run_readonly_query"]
    assert state["result"]["rows"] == [[4]]
    assert len(state["attempts"]) == 1
    assert client.prompts[0][0] == "writer"
    assert "concert" not in client.prompts[0][1][1]["content"]


def test_agent_fixes_a_failed_query(tools):
    client = FakeClient(texts=[BAD, GOOD])
    state = run(tools, client)
    assert [a["status"] for a in state["attempts"]] == ["error", "ok"]
    assert state["sql"] == GOOD
    model, messages = client.prompts[1]
    assert model == "fixer"
    assert "no such column: year" in messages[1]["content"]
    assert "year is in concert" in messages[1]["content"]


def test_agent_stops_after_three_fixes(tools):
    state = run(tools, FakeClient(texts=[BAD]))
    assert len(state["attempts"]) == 4
    assert state["result"]["status"] == "error"


def test_agent_never_runs_a_write(tools, toy_db):
    before = sha256_file(toy_db)
    state = run(tools, FakeClient(texts=["DELETE FROM singer"]))
    assert {a["status"] for a in state["attempts"]} <= {"blocked", "error"}
    assert sha256_file(toy_db) == before


def test_agent_can_run_without_fixes(tools):
    state = run(tools, FakeClient(texts=[BAD, GOOD]), max_fixes=0)
    assert state["sql"] == BAD
    assert len(state["attempts"]) == 1


@pytest.mark.parametrize("call", [
    RUN, ("describe_schema", {"tables": "singer"}), ("describe_schema", {"tables": ["nope"]}),
    ("delete_everything", {}), ("", {}),
])
def test_bad_tool_calls_are_recorded_and_the_agent_goes_on(tools, call):
    client = FakeClient(calls=[call])
    state = run(tools, client, pick_tables=True)
    assert len(state["calls"]) == MAX_TOOL_CALLS
    assert all(c["error"] for c in state["calls"])
    assert "concert" in client.prompts[0][1][1]["content"]
    assert state["result"]["status"] == "ok"


def test_tool_metrics():
    def call(tool, error=""):
        return {"tool": tool, "arguments": {}, "error": error}

    good = [call("list_tables"), call("describe_schema"), call("run_readonly_query")]
    traces = [
        {"id": "a", "calls": good, "ready": True, "described": ["singer"],
         "attempts": [{"status": "error"}, {"status": "ok"}]},
        {"id": "b", "calls": [call("run_readonly_query", "early"), *good], "ready": True,
         "described": ["singer"], "attempts": [{"status": "ok"}]},
    ]
    gold = {"a": GOOD, "b": "SELECT 1 FROM singer JOIN concert"}
    assert gold_tables(gold["b"]) == {"singer", "concert"}
    out = tool_metrics(traces, gold)
    assert (out["right_tool_calls"], out["tool_calls"]) == (6, 7)
    assert out["all_calls_right"] == 1
    assert out["needed_tables_described"] == 1
    assert (out["first_query_failed"], out["runs_after_fixing"]) == (1, 1)


def call_server(tools, name, **arguments):
    return asyncio.run(create_database_server(tools).call_tool(name, arguments)).structured_content


def test_mcp_server_offers_three_read_only_tools(tools):
    listed = asyncio.run(create_database_server(tools).list_tools())
    assert [t.name for t in listed] == ["list_tables", "describe_schema", "run_readonly_query"]
    assert all(t.annotations.read_only_hint and not t.annotations.destructive_hint
               for t in listed)


def test_mcp_tools_return_data_errors_and_hints(tools):
    assert call_server(tools, "list_tables", db_id="toy")["tables"] == ["singer", "concert"]
    assert "singer_id" in call_server(tools, "describe_schema", db_id="toy",
                                      tables=["singer"])["ddl"]
    assert call_server(tools, "run_readonly_query", db_id="toy", sql=GOOD)["rows"] == [[4]]
    failed = call_server(tools, "run_readonly_query", db_id="toy", sql=BAD)
    assert failed["status"] == "error" and "concert" in failed["hint"]
    blocked = call_server(tools, "run_readonly_query", db_id="toy", sql="DROP TABLE singer")
    assert blocked["status"] == "blocked" and blocked["rows"] == []


@pytest.mark.parametrize("name, arguments", [
    ("list_tables", {"db_id": "other"}),
    ("list_tables", {"db_id": "../toy"}),
    ("describe_schema", {"db_id": "toy", "tables": []}),
    ("describe_schema", {"db_id": "toy", "tables": ["missing"]}),
    ("run_readonly_query", {"db_id": "other", "sql": GOOD}),
    ("run_readonly_query", {"db_id": "toy", "sql": "x" * 4001}),
])
def test_mcp_tools_reject_bad_input(tools, name, arguments):
    with pytest.raises(ToolError):
        asyncio.run(create_database_server(tools).call_tool(name, arguments))
