import argparse
import json
from pathlib import Path

from text2sql.data.spider import load_examples
from text2sql.evaluation.extract import extract_sql
from text2sql.evaluation.records import Prediction
from text2sql.evaluation.score import score_predictions
from text2sql.manifest import utc_now, write_json
from text2sql.paths import ARTIFACTS_DIR, RESULTS_DIR, SPIDER_DIR

MAX_EX_GAP_POINTS = 2.0
MIN_AGREEMENT = 0.85
SAVED_RUN = RESULTS_DIR / "runs" / "qlora-r16" / "predictions.jsonl"


def score(run_id: str, name: str, examples: list,
          preds: list[Prediction]) -> tuple[dict, dict]:
    out_dir = ARTIFACTS_DIR / "serving" / run_id / name
    result = score_predictions(examples, preds, SPIDER_DIR / "database",
                               SPIDER_DIR / "tables.json", out_dir)
    rows = [json.loads(line) for line in (out_dir / "per_example.jsonl").open(encoding="utf-8")]
    return result, {r["id"]: r["exec"] for r in rows}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare vLLM answers with the saved Transformers answers on the subset."
    )
    parser.add_argument("run_dir", type=Path, help="Kaggle output folder of a gate run")
    args = parser.parse_args()

    outputs = [json.loads(line) for line in
               (args.run_dir / "gate_outputs.jsonl").open(encoding="utf-8")]
    ids = {o["id"] for o in outputs}
    saved = {row["id"]: row for row in map(json.loads, SAVED_RUN.open(encoding="utf-8"))
             if row["id"] in ids}
    examples = [e for e in load_examples("dev") if e.id in ids]

    vllm_preds = []
    for o in outputs:
        sql, status = extract_sql(o["text"])
        vllm_preds.append(Prediction(o["id"], o["db_id"], o["text"], sql, status, "vllm-gate",
                                     "sql-r16", "v1", completion_tokens=o["completion_tokens"]))
    saved_preds = [Prediction(**{k: saved[i][k] for k in Prediction.__dataclass_fields__})
                   for i in sorted(ids)]

    run_id = args.run_dir.name
    vllm_result, vllm_exec = score(run_id, "vllm", examples, vllm_preds)
    saved_result, saved_exec = score(run_id, "saved", examples, saved_preds)
    vllm_sql = {p.id: p.sql for p in vllm_preds}
    agree = sum(vllm_sql[i].strip() == saved[i]["sql"].strip() for i in ids) / len(ids)
    gap = round((vllm_result["scores"]["EX"] - saved_result["scores"]["EX"]) * 100, 2)
    differing = sorted(i for i in ids if vllm_sql[i].strip() != saved[i]["sql"].strip())
    summary = {
        "checked_at": utc_now(),
        "run_id": run_id,
        "subset": len(ids),
        "rule": {"max_ex_gap_points": MAX_EX_GAP_POINTS, "min_exact_agreement": MIN_AGREEMENT},
        "exact_sql_agreement": round(agree, 4),
        "ex_vllm": vllm_result["scores"]["EX"],
        "ex_saved": saved_result["scores"]["EX"],
        "ex_correct": {"vllm": vllm_result["correct"]["EX"],
                       "saved": saved_result["correct"]["EX"]},
        "ex_gap_points": gap,
        "ex_changed": {"fixed": sum(vllm_exec[i] > saved_exec[i] for i in ids),
                       "broken": sum(vllm_exec[i] < saved_exec[i] for i in ids)},
        "prompt_token_mismatches": sum(o["prompt_tokens"] != o["expected_prompt_tokens"]
                                       for o in outputs),
        "differing_sql": [{"id": i, "saved": saved[i]["sql"], "vllm": vllm_sql[i],
                           "saved_exec": saved_exec[i], "vllm_exec": vllm_exec[i]}
                          for i in differing],
    }
    within = abs(gap) <= MAX_EX_GAP_POINTS
    summary["gate"] = ("passed" if within and agree >= MIN_AGREEMENT
                       else "passed with a note" if within else "failed")
    write_json(RESULTS_DIR / "serving" / f"{run_id}.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "differing_sql"}, indent=2))


if __name__ == "__main__":
    main()
