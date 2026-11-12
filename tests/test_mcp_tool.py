import ast
import asyncio
import inspect
import sqlite3

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from tests.conftest import TOY_TABLES
from text2sql.data.schema import schema_from_spider
from text2sql.serving import mcp_tool
from text2sql.serving.app import Backend, Generated
from text2sql.serving.mcp_tool import create_mcp_server
from text2sql.serving.schemas import ModelInfo


class FakeBackend(Backend):
    info = ModelInfo(id="fake", revision="0", adapter=None, prompt_version="v1")
    loads = 0

    def __init__(self, text: str = "SELECT count(*) FROM singer"):
        FakeBackend.loads += 1
        self.text = text

    def generate(self, question, schema):
        return Generated(self.text, 10, 5, 1.0)


def call(server, **arguments):
    result = asyncio.run(server.call_tool("generate_sql", arguments))
    return result.structured_content


@pytest.fixture
def server():
    FakeBackend.loads = 0
    return create_mcp_server(FakeBackend, {"toy": schema_from_spider(TOY_TABLES)}, {"toy"})


def test_only_one_read_only_tool(server):
    tools = asyncio.run(server.list_tools())
    assert [t.name for t in tools] == ["generate_sql"]
    assert tools[0].annotations.read_only_hint is True
    assert tools[0].annotations.destructive_hint is False


def test_returns_sql_and_safety_but_never_runs_it(server):
    out = call(server, question="How many singers?", db_id="toy")
    assert out["sql"] == "SELECT count(*) FROM singer"
    assert out["safety"] == {"ok": True, "reason": ""}
    assert out["executed"] is False
    assert out["model"]["id"] == "fake"


def test_unsafe_sql_is_returned_with_a_failed_check():
    server = create_mcp_server(lambda: FakeBackend("DELETE FROM singer"),
                               {"toy": schema_from_spider(TOY_TABLES)}, {"toy"})
    out = call(server, question="Remove all singers", db_id="toy")
    assert out["safety"]["ok"] is False
    assert out["executed"] is False


@pytest.mark.parametrize("arguments", [
    {"question": "How many?", "db_id": "unknown"},
    {"question": "How many?", "db_id": "../toy"},
    {"question": "", "db_id": "toy"},
    {"question": "x" * 501, "db_id": "toy"},
    {"question": "How many?"},
])
def test_bad_requests_are_rejected_before_the_model_loads(server, arguments):
    with pytest.raises(ToolError):
        asyncio.run(server.call_tool("generate_sql", arguments))
    assert FakeBackend.loads == 0


def test_no_code_path_runs_sql(server, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the MCP tool tried to open a database")

    monkeypatch.setattr(sqlite3, "connect", refuse)
    assert call(server, question="How many singers?", db_id="toy")["executed"] is False

    tree = ast.parse(inspect.getsource(mcp_tool))
    imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import)
                for alias in node.names}
    imported |= {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    for module in ["sqlite3", "psycopg", "text2sql.sqlite_exec", "text2sql.pg_exec"]:
        assert module not in imported
