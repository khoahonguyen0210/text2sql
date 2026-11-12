import argparse
import asyncio
import json
import sys

from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from text2sql.data.spider import database_path
from text2sql.manifest import utc_now, write_json
from text2sql.paths import RESULTS_DIR, ROOT, SPIDER_DIR
from text2sql.sqlite_exec import execute_readonly

QUESTIONS = [
    ("concert_singer", "How many singers do we have?"),
    ("world_1", "What are the names of the countries in Asia with more than 50 million people?"),
]


async def run(base: bool) -> dict:
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "text2sql.serving.mcp_tool"] + (["--base"] if base else []),
        env={"HF_HUB_OFFLINE": "1"},
        cwd=str(ROOT),
    )
    steps = []
    async with stdio_client(server) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        tools = (await session.list_tools()).tools
        for db_id, question in QUESTIONS:
            result = await session.call_tool("generate_sql",
                                             {"question": question, "db_id": db_id})
            draft = result.structured_content
            step = {"db_id": db_id, "question": question, "tool_result": draft}
            if draft["safety"]["ok"]:
                rows = execute_readonly(database_path(db_id, SPIDER_DIR / "database"),
                                        draft["sql"], timeout_s=5.0, max_rows=10)
                step["agent_run"] = {"status": rows.status, "columns": rows.columns,
                                     "rows": [list(r) for r in rows.rows]}
            steps.append(step)
    return {"generated_at": utc_now(), "tools": [t.name for t in tools], "steps": steps}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="An agent asks the MCP tool for SQL, reads it, and runs it read-only."
    )
    parser.add_argument("--base", action="store_true", help="use the base model, no adapter")
    args = parser.parse_args()
    record = asyncio.run(run(args.base))
    write_json(RESULTS_DIR / "mcp_demo.json", record)
    print(json.dumps(record, indent=2, default=str))


if __name__ == "__main__":
    main()
