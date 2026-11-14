"""Estimate the prefix cache hit rate of the load test from the prompts alone.

fresh: a new server, so a prompt can reuse only what earlier prompts share with it.
repeated: every prompt was sent before, as when one server runs every level.
"""

import argparse
import json
import random

from transformers import AutoTokenizer

from text2sql.paths import ARTIFACTS_DIR
from text2sql.serving.loadtest import expected_hits, shared_prefix


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261112)
    args = parser.parse_args()
    folder = ARTIFACTS_DIR / "serving" / "prompts"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (folder / "dev_prompts.jsonl").open(encoding="utf-8")]
    random.Random(args.seed).shuffle(rows)
    tokenizer = AutoTokenizer.from_pretrained(manifest["model"]["id"],
                                              revision=manifest["model"]["revision"])

    def encode(row: dict) -> list[int]:
        tokens = tokenizer(row["prompt"], add_special_tokens=False)["input_ids"]
        if len(tokens) != row["prompt_tokens"]:
            raise SystemExit(f"token count differs from the prompt file for {row['id']}")
        return tokens

    items = [encode(r) for r in rows[:args.requests]]
    warmup = [encode(r) for r in rows[args.requests:args.requests + args.warmup]]
    other_db = next(r for r in rows if r["db_id"] != rows[0]["db_id"])
    result = {**expected_hits(items, warmup),
              "shared_by_every_prompt": shared_prefix(encode(rows[0]), encode(other_db)),
              "databases": len({r["db_id"] for r in rows[:args.requests]}),
              "requests": args.requests, "warmup": args.warmup, "seed": args.seed}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
