import argparse
import json
import random

from text2sql.config import generation_config
from text2sql.data.spider import load_questions, load_schemas
from text2sql.manifest import git_state, sha256_file, utc_now, write_json
from text2sql.models.loading import ModelSpec, load_tokenizer
from text2sql.models.prompt import build_messages
from text2sql.paths import ARTIFACTS_DIR, CONFIGS_DIR, PROCESSED_DIR

OUT_DIR = ARTIFACTS_DIR / "serving" / "prompts"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render the dev prompts once, with the same template as the saved runs."
    )
    parser.add_argument("--config", default=str(CONFIGS_DIR / "base.toml"))
    parser.add_argument("--subset", type=int, default=200, help="size of the correctness subset")
    parser.add_argument("--seed", type=int, default=20261112)
    args = parser.parse_args()

    cfg = generation_config(args.config)
    tokenizer = load_tokenizer(ModelSpec(cfg.model.id, cfg.model.revision))
    schemas = load_schemas()
    rows = []
    for example in load_questions(PROCESSED_DIR / "dev_questions.jsonl"):
        messages = build_messages(example.question, schemas[example.db_id], cfg.prompt)
        text = tokenizer.apply_chat_template(messages, tokenize=False,
                                             add_generation_prompt=True)
        rows.append({"id": example.id, "db_id": example.db_id, "question": example.question,
                     "prompt": text,
                     "prompt_tokens": len(tokenizer(text)["input_ids"])})
    subset = sorted(random.Random(args.seed).sample([r["id"] for r in rows], args.subset))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prompt_file = OUT_DIR / "dev_prompts.jsonl"
    prompt_file.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (OUT_DIR / "subset_ids.json").write_text(json.dumps(subset), encoding="utf-8")
    lengths = sorted(r["prompt_tokens"] for r in rows)
    output_cap = cfg.decoding.max_new_tokens
    manifest = {
        "created_at": utc_now(),
        "code": git_state(),
        "model": {"id": cfg.model.id, "revision": cfg.model.revision},
        "prompt": {"version": cfg.prompt.version, "hash": cfg.prompt.hash()},
        "examples": len(rows),
        "prompt_tokens": {"min": lengths[0], "median": lengths[len(lengths) // 2],
                          "max": lengths[-1]},
        "output_cap": output_cap,
        "max_model_len": lengths[-1] + output_cap,
        "subset": {"size": args.subset, "seed": args.seed},
        "sha256": sha256_file(prompt_file),
    }
    write_json(OUT_DIR / "manifest.json", manifest)
    print(json.dumps({k: manifest[k] for k in ["examples", "prompt_tokens", "max_model_len"]}))


if __name__ == "__main__":
    main()
