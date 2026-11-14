"""Pack code and processed data for Kaggle GPU runs, with one notebook folder per plan.

The bundle holds dev questions without gold SQL. The dataset and notebooks are private.
"""

import argparse
import json
import re
import shutil
from pathlib import Path

from text2sql.manifest import git_state, read_json, sha256_file, write_json
from text2sql.paths import ARTIFACTS_DIR, PROCESSED_DIR, RESULTS_DIR, ROOT, SPIDER_DIR

BUNDLE_DIR = ROOT / "kaggle" / "bundle"
DATASET_SLUG = "text2sql-qlora-bundle"
SERVING_SLUG = "text2sql-serving-bundle"
SERVING_PLANS = {"serve-check": "serve.py", "gate": "serve.py", "perf": "perf.py",
                 "compare": "perf.py", "multi-gpu": "multi_gpu.py", "train-gpus": "multi_gpu.py"}
ADAPTERS = ["qlora-r8", "qlora-r16"]
OUT = "/kaggle/working/artifacts/runs"


def train_and_generate(config: str, run_id: str) -> list[list[str]]:
    return [
        ["scripts/train_qlora.py", "--config", config, "--run-id", run_id],
        ["scripts/generate.py", "--config", "configs/base.toml", "--adapter",
         f"{OUT}/{run_id}/adapter", "--run-id", f"{run_id}-dev"],
    ]


PLANS = {
    "smoke": [
        ["scripts/train_qlora.py", "--config", "configs/qlora.toml", "--max-steps", "10",
         "--limit", "64", "--run-id", "smoke-train"],
        ["scripts/generate.py", "--config", "configs/base.toml", "--limit", "16",
         "--run-id", "smoke-base"],
        ["scripts/generate.py", "--config", "configs/base.toml", "--limit", "16",
         "--adapter", f"{OUT}/smoke-train/adapter", "--run-id", "smoke-tuned"],
    ],
    "base": [
        ["scripts/generate.py", "--config", "configs/base.toml", "--run-id", "base-dev"],
        ["scripts/generate.py", "--config", "configs/base_nofk.toml",
         "--run-id", "base-nofk-dev"],
    ],
    "qlora": train_and_generate("configs/qlora.toml", "qlora-r16"),
    "qlora-r8": train_and_generate("configs/qlora_r8.toml", "qlora-r8"),
}


def copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        skip = shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info")
        shutil.copytree(src, dst, ignore=skip)
    else:
        shutil.copy2(src, dst)


def kernel_metadata(user: str, plan: str, code_file: str, dataset: str) -> dict:
    return {
        "id": f"{user}/text2sql-{plan}",
        "title": f"text2sql {plan}",
        "code_file": code_file,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [f"{user}/{dataset}"],
    }


def check_no_gold(path: Path) -> None:
    for line in path.read_text(encoding="utf-8").splitlines():
        if "query" in json.loads(line):
            raise SystemExit(f"{path.name} must not hold gold SQL")


def serving_bundle(user: str) -> None:
    check_no_gold(PROCESSED_DIR / "dev_questions.jsonl")
    out = BUNDLE_DIR / "serving"
    if out.exists():
        shutil.rmtree(out)
    data_dir = out / "dataset"
    ranks = {}
    for run_id in ADAPTERS:
        saved = read_json(RESULTS_DIR / "runs" / run_id / "train_manifest.json")
        adapter = ARTIFACTS_DIR / "runs" / run_id / "adapter"
        for name, digest in saved["adapter_files_sha256"].items():
            if sha256_file(adapter / name) != digest:
                raise SystemExit(f"{run_id}/{name} does not match its training manifest")
            copy(adapter / name, data_dir / "adapters" / run_id / name)
        ranks[run_id] = saved["lora"]["r"]
    prompts = ARTIFACTS_DIR / "serving" / "prompts"
    for name in ("dev_prompts.jsonl", "subset_ids.json", "manifest.json"):
        copy(prompts / name, data_dir / "prompts" / name)
    copy(ROOT / "src", data_dir / "src")
    for name in ("serve_gpu.toml", "qlora.toml"):
        copy(ROOT / "configs" / name, data_dir / "configs" / name)
    for name in ("train_qlora.py", "ddp_bench.py"):
        copy(ROOT / "scripts" / name, data_dir / "scripts" / name)
    copy(ROOT / "kaggle" / "perf.py", data_dir / "kaggle" / "perf.py")
    copy(PROCESSED_DIR / "train.jsonl", data_dir / "data" / "processed" / "train.jsonl")
    copy(SPIDER_DIR / "tables.json", data_dir / "data" / "spider" / "tables.json")
    copy(PROCESSED_DIR / "dev_questions.jsonl",
         data_dir / "data" / "processed" / "dev_questions.jsonl")
    git = git_state()
    write_json(data_dir / "serving.json", {
        "commit": git["commit"], "dirty": git["dirty"], "plans": list(SERVING_PLANS),
        "kernel_sha256": {name: sha256_file(ROOT / "kaggle" / name)
                          for name in sorted(set(SERVING_PLANS.values()))},
        "adapter_ranks": ranks, "max_lora_rank": max(ranks.values()),
    })
    write_json(data_dir / "dataset-metadata.json", {
        "title": "text2sql serving bundle",
        "id": f"{user}/{SERVING_SLUG}",
        "licenses": [{"name": "CC-BY-SA-4.0"}],
    })
    for plan, file_name in SERVING_PLANS.items():
        template = (ROOT / "kaggle" / file_name).read_text(encoding="utf-8")
        kernel_dir = out / "kernels" / plan
        kernel_dir.mkdir(parents=True)
        code = re.sub(r'^PLAN = "[^"]*"', f'PLAN = "{plan}"', template, count=1, flags=re.M)
        (kernel_dir / file_name).write_text(code, encoding="utf-8")
        write_json(kernel_dir / "kernel-metadata.json",
                   kernel_metadata(user, plan, file_name, SERVING_SLUG))
    print(f"serving bundle ready in {out.relative_to(ROOT).as_posix()}: "
          f"{', '.join(SERVING_PLANS)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user", required=True, help="your Kaggle user name")
    parser.add_argument("--serving", action="store_true",
                        help="pack the adapters and prompts for the serving runs instead")
    args = parser.parse_args()
    if args.serving:
        serving_bundle(args.user)
        return

    questions = PROCESSED_DIR / "dev_questions.jsonl"
    for line in questions.read_text(encoding="utf-8").splitlines():
        if "query" in json.loads(line):
            raise SystemExit("dev_questions.jsonl must not hold gold SQL")

    if BUNDLE_DIR.exists():
        shutil.rmtree(BUNDLE_DIR)
    data_dir = BUNDLE_DIR / "dataset"
    for name in ("src", "scripts", "configs"):
        copy(ROOT / name, data_dir / name)
    for name in ("train.jsonl", "dev_questions.jsonl", "manifest.json"):
        copy(PROCESSED_DIR / name, data_dir / "data" / "processed" / name)
    for name in ("tables.json", "SOURCE.json"):
        if (SPIDER_DIR / name).exists():
            copy(SPIDER_DIR / name, data_dir / "data" / "spider" / name)
    git = git_state()
    write_json(data_dir / "bundle.json",
               {"commit": git["commit"], "dirty": git["dirty"], "plans": PLANS})
    write_json(data_dir / "dataset-metadata.json", {
        "title": "text2sql qlora bundle",
        "id": f"{args.user}/{DATASET_SLUG}",
        "licenses": [{"name": "CC-BY-SA-4.0"}],
    })

    template = (ROOT / "kaggle" / "run.py").read_text(encoding="utf-8")
    for plan in PLANS:
        kernel_dir = BUNDLE_DIR / "kernels" / plan
        kernel_dir.mkdir(parents=True)
        code = template.replace('PLAN = "smoke"', f'PLAN = "{plan}"', 1)
        (kernel_dir / "run.py").write_text(code, encoding="utf-8")
        write_json(kernel_dir / "kernel-metadata.json",
                   kernel_metadata(args.user, plan, "run.py", DATASET_SLUG))
    print(f"bundle ready in {BUNDLE_DIR.relative_to(ROOT).as_posix()}: {', '.join(PLANS)}")


if __name__ == "__main__":
    main()
