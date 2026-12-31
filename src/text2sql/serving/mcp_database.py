import argparse
from pathlib import Path
from typing import Annotated

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations
from pydantic import BaseModel, Field

from text2sql.agent.tools import DatabaseTools, ToolInputError
from text2sql.config import load_toml
from text2sql.data.spider import load_schemas
from text2sql.paths import CONFIGS_DIR, ROOT
from text2sql.serving.schemas import DB_ID
from text2sql.sql_safety import MAX_SQL_CHARS

INSTRUCTIONS = (
    "Read-only access to the Spider dev databases. Call list_tables, then describe_schema for "
    "the tables you need, then run_readonly_query. If a query fails, read the error and hint, "
    "fix the SQL, and try again."
)
READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True,
                            openWorldHint=False)

DbId = Annotated[str, Field(pattern=DB_ID)]


class TableList(BaseModel):
    db_id: str
    tables: list[str]


class SchemaText(BaseModel):
    db_id: str
    ddl: str


class QueryRows(BaseModel):
    status: str
    columns: list[str]
    rows: list[list]
    truncated: bool
    error: str
    hint: str


def create_database_server(tools: DatabaseTools) -> MCPServer:
    server = MCPServer(name="text2sql-database", instructions=INSTRUCTIONS)

    @server.tool(name="list_tables", description="List the tables in one database.",
                 annotations=READ_ONLY)
    def list_tables(db_id: DbId) -> TableList:
        try:
            return TableList(db_id=db_id, tables=tools.list_tables(db_id))
        except ToolInputError as e:
            raise ToolError(str(e)) from None

    @server.tool(name="describe_schema", annotations=READ_ONLY,
                 description="Show the columns, types, and keys of the tables you name.")
    def describe_schema(
        db_id: DbId, tables: Annotated[list[str], Field(min_length=1, max_length=50)]
    ) -> SchemaText:
        try:
            return SchemaText(db_id=db_id, ddl=tools.describe_schema(db_id, tables))
        except ToolInputError as e:
            raise ToolError(str(e)) from None

    @server.tool(name="run_readonly_query", annotations=READ_ONLY,
                 description=f"Run one read-only SQLite SELECT. Returns up to {tools.max_rows} "
                             "rows, or the error and a hint for fixing it.")
    def run_readonly_query(
        db_id: DbId, sql: Annotated[str, Field(min_length=1, max_length=MAX_SQL_CHARS)]
    ) -> QueryRows:
        try:
            result = tools.run_readonly_query(db_id, sql)
        except ToolInputError as e:
            raise ToolError(str(e)) from None
        return QueryRows(status=result.status, columns=result.columns, rows=result.rows,
                         truncated=result.truncated, error=result.error, hint=result.hint)

    return server


def main() -> None:
    from text2sql.serving.backend import allowed_databases

    parser = argparse.ArgumentParser(
        description="Serve list_tables, describe_schema, and run_readonly_query over MCP (stdio)."
    )
    parser.add_argument("--config", type=Path, default=CONFIGS_DIR / "serve.toml")
    args = parser.parse_args()
    raw = load_toml(args.config)
    limits = raw.get("limits", {})
    tools = DatabaseTools(load_schemas(), allowed_databases(raw, ROOT / raw["db_root"]),
                          limits.get("query_timeout_s", 5.0), limits.get("max_rows", 100),
                          limits.get("max_cell_chars", 200))
    create_database_server(tools).run("stdio")


if __name__ == "__main__":
    main()
