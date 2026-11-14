import argparse
import json
import re
from pathlib import Path

from text2sql.manifest import write_json
from text2sql.paths import RESULTS_DIR

PATTERNS = {
    "attention_backend": r"Using (\w+) attention backend",
    "model_load_gib": r"Model loading took ([\d.]+) GiB",
    "model_load_s": r"Model loading took [\d.]+ GiB memory and ([\d.]+) seconds",
    "graph_capture_gib": r"Graph capturing finished in \d+ secs, took ([\d.]+) GiB",
    "kv_cache_gib": r"Available KV cache memory: ([\d.]+) GiB",
    "kv_cache_tokens": r"GPU KV cache size: ([\d,]+) tokens",
    "max_concurrency_at_max_len": r"Maximum concurrency for \d+ tokens per request: ([\d.]+)x",
    "engine_init_s": r"init engine \(profile, create kv cache, warmup model\) took ([\d.]+) s",
    "prefix_caching": r"enable_prefix_caching=(\w+)",
}


SCRUB = [(r"/kaggle/input/datasets/[^/\s\"']+/[^/\s\"']+", "<bundle>"),
         (r"/kaggle/input/[^/\s\"']+", "<bundle>"),
         (r"/kaggle/working", "<work>"),
         (r"\s*\(UUID: GPU-[0-9a-f-]+\)", ""),
         (r"GPU-[0-9a-f]{8}-[0-9a-f-]{27}", "<gpu>")]


def scrub(value):
    if isinstance(value, dict):
        return {k: scrub(v) for k, v in value.items()}
    if isinstance(value, list):
        return [scrub(v) for v in value]
    if isinstance(value, str):
        for pattern, replacement in SCRUB:
            value = re.sub(pattern, replacement, value)
    return value


def from_log(log: str) -> dict:
    found = {}
    for key, pattern in PATTERNS.items():
        values = [v.replace(",", "") for v in re.findall(pattern, log)]
        if not values:
            continue
        numbers = [float(v) if re.fullmatch(r"[\d.]+", v) else v for v in values]
        found[key] = numbers if key == "graph_capture_gib" else numbers[0]
    return found


def serve_check(run_dir: Path) -> dict:
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    attempt = result["attempts"][-1]
    log = (run_dir / f"server_attempt{attempt['attempt']}.log").read_text(errors="replace")
    torch, cuda, vllm, *gpu = result["environment"]["torch_cuda_vllm_gpu_capability"].split(" ")
    driver = re.search(r"Driver Version: ([\d.]+)", result["environment"]["nvidia_smi"])
    flags = [a for a in attempt["args"] if a.startswith("--")]
    values = {a: attempt["args"][i + 1] for i, a in enumerate(attempt["args"][:-1])
              if a.startswith("--") and not attempt["args"][i + 1].startswith("--")}
    return {
        "run_id": result["run_id"],
        "task": "9.1 first server",
        "where": "Kaggle notebook, free GPU session",
        "gpus": [g.split(" (UUID")[0] for g in result["environment"]["gpus"]],
        "gpu_used": " ".join(gpu),
        "driver": driver.group(1) if driver else None,
        "python": result["environment"]["python"],
        "torch": torch,
        "cuda": cuda,
        "vllm": vllm,
        "model": result["model"],
        "flags": flags,
        "settings": {k: values[k] for k in ["--dtype", "--max-model-len", "--max-lora-rank",
                                            "--max-loras", "--gpu-memory-utilization"]},
        "adapters": ["sql-r8", "sql-r16"],
        "attempts": len(result["attempts"]),
        "backend_override": attempt["backend_override"],
        "seconds_to_ready": attempt["seconds_to_ready"],
        "gpu_memory_mib_after_load": attempt["gpu_memory_mib_after_load"],
        "from_server_log": from_log(log),
        "checks": {k: v for k, v in attempt["checks"].items() if k != "smoke_completion"},
        "smoke_completion": {"adapter": "sql-r16", "id": "dev-00000",
                             "text": attempt["checks"]["smoke_completion"]},
    }


def copy_requests(run_dir: Path, dest: Path) -> None:
    for path in sorted(run_dir.glob("*/c*.jsonl")):
        rows = [json.loads(line) for line in path.open(encoding="utf-8")]
        target = dest / path.parent.name / path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("".join(json.dumps({k: v for k, v in r.items() if k != "token_times"})
                                  + "\n" for r in rows), encoding="utf-8")
    for path in sorted(run_dir.glob("*/c*_metrics.csv")):
        target = dest / path.parent.name / path.name
        target.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")


def measured_run(run_dir: Path) -> dict:
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    logs = {path.stem: from_log(path.read_text(errors="replace"))
            for path in sorted(run_dir.glob("*.log"))
            if path.stem.startswith(("vllm", "tp2", "replica"))}
    copy_requests(run_dir, RESULTS_DIR / "serving" / result["run_id"])
    return scrub({**result, "where": "Kaggle notebook, free GPU session",
                  "from_server_logs": logs})


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Copy the parts of a Kaggle serving run worth keeping into results/serving/."
    )
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    plan = json.loads((args.run_dir / "result.json").read_text(encoding="utf-8"))["plan"]
    if plan == "serve-check":
        summary = serve_check(args.run_dir)
        write_json(RESULTS_DIR / "serving" / "serve_check.json", summary)
        print(json.dumps(summary["from_server_log"], indent=2))
        return
    summary = measured_run(args.run_dir)
    write_json(RESULTS_DIR / "serving" / f"{summary['run_id']}.json", summary)
    print(json.dumps(summary["from_server_logs"], indent=2))


if __name__ == "__main__":
    main()
