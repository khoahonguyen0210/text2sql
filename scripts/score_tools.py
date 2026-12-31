import argparse
import json
from pathlib import Path

from text2sql.agent.metrics import tool_metrics
from text2sql.data.spider import load_examples
from text2sql.manifest import write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the tool calls of a saved agent run.")
    parser.add_argument("run_dir", type=Path, help="folder with traces.jsonl")
    args = parser.parse_args()
    lines = (args.run_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines()
    gold = {e.id: e.query for e in load_examples("dev")}
    metrics = tool_metrics([json.loads(line) for line in lines], gold)
    write_json(args.run_dir / "tool_metrics.json", metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
