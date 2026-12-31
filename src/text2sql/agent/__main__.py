import argparse

from text2sql.agent.graph import SqlAgent
from text2sql.agent.llm import ChatClient
from text2sql.agent.tools import DatabaseTools
from text2sql.config import load_toml
from text2sql.data.spider import load_schemas
from text2sql.paths import CONFIGS_DIR, ROOT
from text2sql.serving.backend import allowed_databases


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the SQL agent one question.")
    parser.add_argument("question")
    parser.add_argument("--db", required=True, help="name of a Spider dev database")
    parser.add_argument("--url", default="http://127.0.0.1:8011/v1", help="vLLM server")
    args = parser.parse_args()
    raw = load_toml(CONFIGS_DIR / "serve.toml")
    paths = allowed_databases(raw, ROOT / raw["db_root"])
    if args.db not in paths:
        parser.error(f"unknown database; choose from {', '.join(paths)}")
    agent = SqlAgent(DatabaseTools(load_schemas(), paths), ChatClient(args.url),
                     planner="base", writer="sql-r16", fixer="base")
    state = agent.run(args.question, args.db)
    for call in state["calls"]:
        print(f"tool   {call['tool']} {call['arguments'].get('tables', '')} {call['error']}")
    for attempt in state["attempts"]:
        print(f"query  {attempt['sql']}")
        if attempt["error"]:
            print(f"error  {attempt['error']}. {attempt['hint']}")
    result = state["result"]
    if result["status"] == "ok":
        print(" | ".join(result["columns"]))
        for row in result["rows"]:
            print(" | ".join(str(value) for value in row))


if __name__ == "__main__":
    main()
