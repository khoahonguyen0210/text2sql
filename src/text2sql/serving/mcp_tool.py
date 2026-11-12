import argparse
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations
from pydantic import BaseModel, Field

from text2sql.config import load_toml
from text2sql.data.schema import Schema
from text2sql.data.spider import load_schemas
from text2sql.evaluation.extract import extract_sql
from text2sql.paths import CONFIGS_DIR, ROOT
from text2sql.serving.app import Backend
from text2sql.serving.schemas import DB_ID, ModelInfo, SafetyInfo
from text2sql.sql_safety import check_sql

INSTRUCTIONS = (
    "Writes SQL for a question about one Spider database. "
    "It never runs the SQL. Read the SQL, then run it yourself on a read-only connection."
)
DESCRIPTION = (
    "Write one SQLite query that answers a question about a Spider database. "
    "Returns the SQL and a safety check. The SQL is not run."
)


class SqlDraft(BaseModel):
    db_id: str
    sql: str
    status: str
    safety: SafetyInfo
    executed: Literal[False] = False
    model: ModelInfo
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int


def create_mcp_server(
    backend_factory: Callable[[], Backend],
    schemas: dict[str, Schema],
    db_ids: set[str],
    max_question_chars: int = 500,
) -> MCPServer:
    server = MCPServer(name="text2sql", instructions=INSTRUCTIONS)
    loaded: dict[str, Backend] = {}
    load_lock, generate_lock = threading.Lock(), threading.Lock()

    def backend() -> Backend:
        with load_lock:
            if "model" not in loaded:
                loaded["model"] = backend_factory()
            return loaded["model"]

    @server.tool(
        name="generate_sql",
        description=DESCRIPTION,
        annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False,
                                    idempotentHint=True, openWorldHint=False),
    )
    def generate_sql(
        question: Annotated[str, Field(min_length=1, max_length=max_question_chars)],
        db_id: Annotated[str, Field(pattern=DB_ID)],
    ) -> SqlDraft:
        if db_id not in db_ids:
            raise ToolError(f"No database named '{db_id}'.")
        model = backend()
        with generate_lock:
            out = model.generate(question, schemas[db_id])
        sql, status = extract_sql(out.text)
        safety = check_sql(sql) if sql else None
        return SqlDraft(
            db_id=db_id,
            sql=sql,
            status=status,
            safety=SafetyInfo(ok=bool(safety and safety.ok),
                              reason=safety.reason if safety else "no_sql"),
            model=model.info,
            latency_ms=out.latency_ms,
            prompt_tokens=out.prompt_tokens,
            completion_tokens=out.completion_tokens,
        )

    return server


def main() -> None:
    from text2sql.serving.backend import ModelBackend, allowed_databases

    parser = argparse.ArgumentParser(
        description="Serve the generate_sql tool over MCP (stdio). It never runs SQL."
    )
    parser.add_argument("--config", type=Path, default=CONFIGS_DIR / "serve.toml")
    parser.add_argument("--base", action="store_true", help="use the base model, no adapter")
    args = parser.parse_args()
    raw = load_toml(args.config)
    adapter = None if args.base else ROOT / raw["adapter"]
    if adapter and not (adapter / "adapter_config.json").exists():
        sys.exit(f"adapter not found at {raw['adapter']}; run with --base or download it")
    db_ids = set(allowed_databases(raw, ROOT / raw["db_root"]))
    limit = raw.get("limits", {}).get("max_question_chars", 500)
    server = create_mcp_server(lambda: ModelBackend(args.config, adapter), load_schemas(),
                               db_ids, limit)
    server.run("stdio")


if __name__ == "__main__":
    main()
