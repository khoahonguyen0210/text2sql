from dataclasses import dataclass, field
from pathlib import Path

from text2sql.agent.hints import error_hint
from text2sql.data.schema import Schema, serialize_schema
from text2sql.sql_safety import check_sql
from text2sql.sqlite_exec import execute_readonly


class ToolInputError(ValueError):
    pass


@dataclass
class QueryResult:
    status: str
    columns: list[str] = field(default_factory=list)
    rows: list[list] = field(default_factory=list)
    truncated: bool = False
    error: str = ""
    hint: str = ""


class DatabaseTools:
    def __init__(self, schemas: dict[str, Schema], db_paths: dict[str, Path],
                 timeout_s: float = 5.0, max_rows: int = 100, max_cell_chars: int = 200):
        self.schemas = schemas
        self.db_paths = db_paths
        self.timeout_s = timeout_s
        self.max_rows = max_rows
        self.max_cell_chars = max_cell_chars

    def schema(self, db_id: str) -> Schema:
        if db_id not in self.db_paths:
            raise ToolInputError(f"No database named '{db_id}'.")
        return self.schemas[db_id]

    def list_tables(self, db_id: str) -> list[str]:
        return [t.name for t in self.schema(db_id).tables]

    def describe_schema(self, db_id: str, tables: list[str]) -> str:
        return serialize_schema(self.select_tables(db_id, tables))

    def select_tables(self, db_id: str, tables: list[str]) -> Schema:
        schema = self.schema(db_id)
        unknown = [name for name in tables if schema.table(name) is None]
        if unknown or not tables:
            problem = f"No table named {', '.join(unknown)}." if unknown else "Name a table."
            raise ToolInputError(f"{problem} Tables: {', '.join(self.list_tables(db_id))}.")
        wanted = {name.lower() for name in tables}
        kept = tuple(t for t in schema.tables if t.name.lower() in wanted)
        links = tuple(k for k in schema.foreign_keys
                      if {k.table.lower(), k.ref_table.lower()} <= wanted)
        return Schema(schema.db_id, kept, links)

    def run_readonly_query(self, db_id: str, sql: str) -> QueryResult:
        schema = self.schema(db_id)
        safety = check_sql(sql)
        if not safety.ok:
            return QueryResult("blocked", error=f"Only one read-only SELECT is allowed "
                                                f"({safety.reason}).")
        result = execute_readonly(self.db_paths[db_id], sql, self.timeout_s, self.max_rows)
        rows = [[self._cell(value) for value in row] for row in result.rows]
        return QueryResult(result.status, result.columns, rows, result.truncated, result.error,
                           error_hint(schema, sql, result.error))

    def _cell(self, value):
        if isinstance(value, bytes):
            return f"<{len(value)} bytes>"
        if isinstance(value, str) and len(value) > self.max_cell_chars:
            return value[: self.max_cell_chars] + "..."
        return value
