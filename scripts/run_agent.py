import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

from text2sql.agent.graph import FIX_TEMPERATURES, SqlAgent
from text2sql.agent.llm import ChatClient
from text2sql.agent.prompts import prompt_hash
from text2sql.agent.tools import DatabaseTools
from text2sql.config import generation_config
from text2sql.data.spider import database_path, load_questions, load_schemas
from text2sql.evaluation.records import Prediction, append_prediction
from text2sql.manifest import environment, new_run_id, sha256_file, utc_now, write_json
from text2sql.paths import ARTIFACTS_DIR, CONFIGS_DIR, PROCESSED_DIR, SPIDER_DIR


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the SQL agent on the Spider dev questions through a vLLM server."
    )
    parser.add_argument("--url", default="http://127.0.0.1:8011/v1")
    parser.add_argument("--planner", default="base", help="served model that picks the tools")
    parser.add_argument("--writer", default="sql-r16", help="served model that writes the SQL")
    parser.add_argument("--fixer", default="base", help="served model that fixes failed SQL")
    parser.add_argument("--max-fixes", type=int, default=3)
    parser.add_argument("--pick-tables", action="store_true",
                        help="let the planner model choose the tools and the tables")
    parser.add_argument("--limit", type=int, help="first N questions only")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--name", default="agent")
    args = parser.parse_args()

    cfg = generation_config(CONFIGS_DIR / "serve_gpu.toml")
    questions_file = PROCESSED_DIR / "dev_questions.jsonl"
    examples = load_questions(questions_file)[: args.limit]
    paths = {e.db_id: database_path(e.db_id, SPIDER_DIR / "database") for e in examples}
    agent = SqlAgent(DatabaseTools(load_schemas(), paths, max_rows=10), ChatClient(args.url),
                     args.planner, args.writer, args.fixer, args.max_fixes,
                     args.pick_tables)
    run_id = new_run_id(args.name)
    out_dir = ARTIFACTS_DIR / "runs" / run_id
    out_dir.mkdir(parents=True)
    manifest = {
        "run_id": run_id,
        "started_at": utc_now(),
        "task": "agent",
        "split": "dev",
        "subset": f"first {args.limit}" if args.limit else "full",
        "example_count": len(examples),
        "data": {"questions_sha256": sha256_file(questions_file)},
        "model": {"id": cfg.model.id, "revision": cfg.model.revision, "dtype": cfg.model.dtype,
                  "adapter": args.writer},
        "agent": {"planner": args.planner, "writer": args.writer, "fixer": args.fixer,
                  "max_fixes": args.max_fixes,
                  "fix_temperatures": FIX_TEMPERATURES, "pick_tables": args.pick_tables},
        "prompt": asdict(cfg.prompt) | {"hash": cfg.prompt.hash(), "agent_hash": prompt_hash()},
        "decoding": asdict(cfg.decoding),
        "workers": args.workers,
        "environment": environment(),
    }
    write_json(out_dir / "manifest.json", manifest)

    def answer(example):
        began = time.perf_counter()
        state = agent.run(example.question, example.db_id)
        return state, round((time.perf_counter() - began) * 1000, 1)

    started = time.perf_counter()
    with ThreadPoolExecutor(args.workers) as pool, \
            (out_dir / "traces.jsonl").open("w", encoding="utf-8") as traces:
        for example, (state, latency) in zip(examples, pool.map(answer, examples), strict=True):
            append_prediction(out_dir / "predictions.jsonl", Prediction(
                id=example.id, db_id=example.db_id, raw_output=state["sql"], sql=state["sql"],
                extraction_status="ok" if state["sql"] else "no_sql", run_id=run_id,
                model_id=cfg.model.id, prompt_version=cfg.prompt.version, latency_ms=latency,
            ))
            traces.write(json.dumps({
                "id": example.id, "db_id": example.db_id, "calls": state["calls"],
                "described": state["described"], "ready": state["ready"],
                "attempts": state["attempts"],
            }, ensure_ascii=False) + "\n")
            traces.flush()
    manifest |= {"finished_at": utc_now(),
                 "generation_seconds": round(time.perf_counter() - started, 1),
                 "predictions_sha256": sha256_file(out_dir / "predictions.jsonl")}
    write_json(out_dir / "manifest.json", manifest)
    print(json.dumps({"run_id": run_id, "seconds": manifest["generation_seconds"]}))


if __name__ == "__main__":
    main()
