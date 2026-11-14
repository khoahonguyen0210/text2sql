"""Kaggle entry point for one-GPU tests: load test, the project's API, prefix cache, adapters."""

import asyncio
import csv
import json
import os
import random
import shutil
import socket
import statistics
import subprocess
import sys
import time
import urllib.request
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

PLAN = "perf"
VLLM = "vllm==0.32.0"
PEFT = "peft==0.21.2"
SQLGLOT = "sqlglot==30.23.0"
MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
REVISION = "2e1fd397ee46e1388853d2af2c993145b0f1098a"
LEVELS = [1, 2, 4, 8, 16, 32, 64]
REQUESTS, WARMUP, OUTPUT_CAP, SEED = 200, 8, 256, 20261112
MAX_ERROR_SHARE, MAX_LEVEL_S = 0.10, 20 * 60
WORK = Path("/kaggle/working")


def run(command: list[str], **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(command, capture_output=True, text=True, check=False, **kwargs)


def find_bundle() -> Path:
    for path in Path("/kaggle/input").rglob("serving.json"):
        return path.parent
    sys.exit("serving.json not found; attach the serving dataset")


def get_status(url: str) -> int:
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            return r.status
    except Exception:
        return 0


def wait_ready(process: subprocess.Popen, url: str, timeout_s: float = 1500.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if process.poll() is not None:
            return False
        if get_status(url) == 200:
            return True
        time.sleep(5)
    return False


def stop(process: subprocess.Popen) -> None:
    process.terminate()
    try:
        process.wait(timeout=90)
    except subprocess.TimeoutExpired:
        process.kill()
    time.sleep(10)


def gpu_memory_mib() -> list[int]:
    out = run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
    return [int(x) for x in out.stdout.split()] if out.returncode == 0 else []


def metrics_text(url: str = "http://127.0.0.1:8000") -> str:
    try:
        with urllib.request.urlopen(f"{url}/metrics", timeout=10) as r:
            return r.read().decode()
    except Exception:
        return ""


def stop_early(summary: dict) -> bool:
    return (summary["errors"] > MAX_ERROR_SHARE * summary["requests"]
            or summary["wall_s"] > MAX_LEVEL_S)


class Run:
    def __init__(self, bundle: Path, out: Path):
        self.bundle, self.out = bundle, out
        self.manifest = json.loads((bundle / "prompts" / "manifest.json").read_text())
        rows = [json.loads(line) for line in (bundle / "prompts" / "dev_prompts.jsonl").open()]
        random.Random(SEED).shuffle(rows)
        self.items, self.warmup = rows[:REQUESTS], rows[REQUESTS:REQUESTS + WARMUP]
        self.env = {**os.environ, "HF_HUB_DISABLE_TELEMETRY": "1", "VLLM_NO_USAGE_STATS": "1",
                    "CUDA_VISIBLE_DEVICES": "0"}

    def vllm(self, name: str, model: str, extra: list[str], port: int = 8000,
             memory: str = "0.90") -> tuple[subprocess.Popen | None, dict]:
        args = ["vllm", "serve", model, "--dtype", "half", "--generation-config", "vllm",
                "--max-model-len", str(self.manifest["max_model_len"]),
                "--gpu-memory-utilization", memory, "--host", "127.0.0.1", "--port", str(port),
                *extra]
        log = (self.out / f"{name}.log").open("w")
        started = time.time()
        process = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, env=self.env)
        ready = wait_ready(process, f"http://127.0.0.1:{port}/health")
        record = {"args": args[2:], "ready": ready,
                  "seconds_to_ready": round(time.time() - started, 1),
                  "gpu_memory_mib": gpu_memory_mib()}
        if not ready:
            record["error_tail"] = (self.out / f"{name}.log").read_text(errors="replace")[-4000:]
            stop(process)
            return None, record
        return process, record

    def lora_args(self, adapters: list[str]) -> list[str]:
        paths = [f"{a}={self.bundle / 'adapters' / ('qlora-' + a.split('-')[1])}" for a in adapters]
        return ["--revision", REVISION, "--enable-lora", "--lora-modules", *paths,
                "--max-lora-rank", "16", "--max-loras", str(len(adapters))]

    def level(self, folder: str, model: str, items: list[dict], concurrency: int,
              mode: str = "openai", url: str = "http://127.0.0.1:8000",
              poll: bool = True, warmup: list[dict] | None = None) -> dict:
        from text2sql.serving.loadtest import run_level, summarize

        warmup = self.warmup if warmup is None else warmup
        results, wall, gauges = asyncio.run(run_level(url, model, items, concurrency, OUTPUT_CAP,
                                                      warmup, mode=mode, poll=poll))
        where = self.out / folder
        where.mkdir(parents=True, exist_ok=True)
        with (where / f"c{concurrency}.jsonl").open("w") as f:
            for r in results:
                f.write(json.dumps(asdict(r)) + "\n")
        if gauges:
            with (where / f"c{concurrency}_metrics.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(gauges[0]))
                writer.writeheader()
                writer.writerows(gauges)
        summary = {"concurrency": concurrency, **summarize(results, wall)}
        if gauges:
            summary["peak"] = {k: max(g[k] for g in gauges) for k in gauges[0] if k != "t_s"}
        print(folder, json.dumps({k: summary[k] for k in ["concurrency", "errors",
                                                         "output_tokens_per_s"]}), flush=True)
        return summary

    def sweep(self, folder: str, model: str, mode: str = "openai",
              url: str = "http://127.0.0.1:8000") -> list[dict]:
        levels = []
        for concurrency in LEVELS:
            summary = self.level(folder, model, self.items, concurrency, mode, url,
                                 poll=mode == "openai")
            levels.append(summary)
            if stop_early(summary):
                summary["stopped_sweep"] = True
                break
        return levels

    def cache_level(self, folder: str, concurrency: int) -> dict:
        from text2sql.serving.loadtest import hit_rate, read_prefix_cache, run_level

        asyncio.run(run_level("http://127.0.0.1:8000", "sql-r16", self.warmup, 1, OUTPUT_CAP, [],
                              poll=False))
        before = read_prefix_cache(metrics_text())
        summary = self.level(folder, "sql-r16", self.items, concurrency, warmup=[])
        after = read_prefix_cache(metrics_text())
        counters = {k: v - before.get(k, 0.0) for k, v in after.items()}
        summary["prefix_cache"] = {"counters": counters, "hit_rate": hit_rate(before, after)}
        return summary


def knee(levels: list[dict]) -> int:
    best = max(level["output_tokens_per_s"] for level in levels)
    return min(level["concurrency"] for level in levels
               if level["output_tokens_per_s"] >= 0.9 * best)


def bandwidth() -> dict:
    import torch

    size = 1 << 30
    src = torch.empty(size, dtype=torch.uint8, device="cuda")
    dst = torch.empty_like(src)
    for _ in range(3):
        dst.copy_(src)
    times = []
    for _ in range(20):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        dst.copy_(src)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) / 1000)
    seconds = statistics.median(times)
    del src, dst
    torch.cuda.empty_cache()
    return {"tensor_bytes": size, "bytes_moved": 2 * size, "runs": len(times),
            "median_s": seconds, "gb_per_s": round(2 * size / seconds / 1e9, 1)}


def weight_bytes() -> dict:
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(MODEL, revision=REVISION)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config)
    params = sum(p.numel() for p in model.parameters())
    tied = bool(getattr(config, "tie_word_embeddings", False))
    return {"parameters": params, "tied_embeddings": tied, "dtype": "float16",
            "bytes": params * 2}


def merge_adapter(bundle: Path, target: Path) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float16)
    merged = PeftModel.from_pretrained(base, str(bundle / "adapters" / "qlora-r16"))
    merged.merge_and_unload().save_pretrained(target)
    AutoTokenizer.from_pretrained(MODEL, revision=REVISION).save_pretrained(target)


def m6_server(bundle: Path, out: Path, env: dict) -> subprocess.Popen:
    questions = bundle / "data" / "processed" / "dev_questions.jsonl"
    code = f"""
import uvicorn
from pathlib import Path
from text2sql.config import load_toml
from text2sql.data.spider import load_questions, load_schemas
from text2sql.serving.app import Limits, create_app
from text2sql.serving.backend import ModelBackend
config = Path({str(bundle / "configs" / "serve_gpu.toml")!r})
raw = load_toml(config)
dev = {{e.db_id for e in load_questions(Path({str(questions)!r}))}}
adapter = Path({str(bundle / "adapters" / "qlora-r16")!r})
app = create_app(lambda: ModelBackend(config, adapter), load_schemas(),
                 {{name: Path("unused") for name in dev}}, Limits(**raw["limits"]))
uvicorn.run(app, host="127.0.0.1", port=8100, log_level="warning")
"""
    log = (out / "m6.log").open("w")
    return subprocess.Popen([sys.executable, "-c", code], stdout=log, stderr=subprocess.STDOUT,
                            env=env)


def vllm_part(work: Run, bundle: Path, result: dict, save) -> None:
    server, record = work.vllm("vllm_lora", MODEL, work.lora_args(["sql-r8", "sql-r16"]))
    result["vllm_server"] = record
    if server is None:
        save()
        sys.exit("vLLM did not start; see result.json")
    result["vllm_sweep"] = work.sweep("vllm", "sql-r16")
    chosen = knee(result["vllm_sweep"])
    result["multi_adapter_concurrency"] = chosen
    mixed = [{**item, "model": ("sql-r8", "sql-r16")[i % 2]} for i, item in enumerate(work.items)]
    multi = {"adapter_alone": dict(next(s for s in result["vllm_sweep"]
                                        if s["concurrency"] == chosen)),
             "mixed_adapters": work.level("mixed", "sql-r16", mixed, chosen)}
    multi["adapter_alone"]["gpu_memory_mib"] = record["gpu_memory_mib"]
    multi["mixed_adapters"]["gpu_memory_mib"] = gpu_memory_mib()
    stop(server)
    save()

    merged_dir = WORK / "merged-r16"
    merge_adapter(bundle, merged_dir)
    server, record = work.vllm("vllm_merged", str(merged_dir),
                               ["--served-model-name", "merged-r16"])
    multi["merged_weights"] = {"server": record}
    if server:
        multi["merged_weights"].update(work.level("merged", "merged-r16", work.items, chosen))
        stop(server)
    shutil.rmtree(merged_dir, ignore_errors=True)

    first, record_a = work.vllm("vllm_r8_only", MODEL, work.lora_args(["sql-r8"]), 8000, "0.45")
    second, record_b = (work.vllm("vllm_r16_only", MODEL, work.lora_args(["sql-r16"]), 8001,
                                  "0.45") if first else (None, {"ready": False}))
    multi["one_server_per_adapter"] = {"servers": [record_a, record_b]}
    if first and second:
        def split(items: list[dict]) -> list[dict]:
            return [{**item, "model": ("sql-r8", "sql-r16")[i % 2],
                     "url": ("http://127.0.0.1:8000", "http://127.0.0.1:8001")[i % 2]}
                    for i, item in enumerate(items)]

        multi["one_server_per_adapter"].update(work.level(
            "two_servers", "sql-r16", split(work.items), chosen, poll=False,
            warmup=split(work.warmup)))
        multi["one_server_per_adapter"]["gpu_memory_mib"] = gpu_memory_mib()
    for process in (first, second):
        if process:
            stop(process)
    result["multi_adapter"] = multi
    save()

    weights = weight_bytes()
    measured = bandwidth()
    tpot_s = result["vllm_sweep"][0]["tpot_ms"]["p50"] / 1000
    ceiling = measured["gb_per_s"] * 1e9 / weights["bytes"]
    result["bandwidth"] = {"copy": measured, "weights": weights,
                           "ceiling_tokens_per_s": round(ceiling, 1),
                           "single_stream_tokens_per_s": round(1 / tpot_s, 1),
                           "share_of_ceiling": round(1 / tpot_s / ceiling, 3)}
    save()


def m6_part(work: Run, bundle: Path, out: Path, result: dict, save) -> None:
    env = {**work.env, "PYTHONPATH": str(bundle / "src"), "TEXT2SQL_DATA_DIR": str(bundle / "data")}
    m6 = m6_server(bundle, out, env)
    started = time.time()
    ready = wait_ready(m6, "http://127.0.0.1:8100/ready")
    result["m6_server"] = {"ready": ready, "seconds_to_ready": round(time.time() - started, 1),
                           "config": "configs/serve_gpu.toml", "gpu_memory_mib": gpu_memory_mib()}
    if ready:
        result["m6_sweep"] = work.sweep("m6", "", mode="m6", url="http://127.0.0.1:8100")
    else:
        result["m6_server"]["error_tail"] = (out / "m6.log").read_text(errors="replace")[-4000:]
    stop(m6)
    save()


def prefix_part(work: Run, result: dict, save) -> None:
    lora = work.lora_args(["sql-r8", "sql-r16"])
    tests = result["prefix_cache"] = {}
    server, record = work.vllm("vllm_prefix_repeated", MODEL, lora)
    tests["repeated"] = {"servers": [record], "levels": []}
    if server:
        for concurrency in LEVELS:
            summary = work.cache_level("prefix-repeated", concurrency)
            tests["repeated"]["levels"].append(summary)
            if stop_early(summary):
                break
        stop(server)
    save()
    # A new server for each level, so earlier levels leave nothing in the cache.
    for name, extra in (("fresh", []), ("off", ["--no-enable-prefix-caching"])):
        tests[name] = {"servers": [], "levels": []}
        for concurrency in LEVELS:
            server, record = work.vllm(f"vllm_prefix_{name}_c{concurrency}", MODEL, lora + extra)
            tests[name]["servers"].append(record)
            if server is None:
                break
            summary = work.cache_level(f"prefix-{name}", concurrency)
            stop(server)
            tests[name]["levels"].append(summary)
            save()
            if stop_early(summary):
                break


def main() -> None:
    run_id = f"{PLAN}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    out = WORK / "serving" / run_id
    out.mkdir(parents=True)
    if run(["nvidia-smi", "-L"]).returncode != 0:
        sys.exit("No GPU attached to this session.")
    try:
        socket.create_connection(("pypi.org", 443), timeout=10).close()
    except OSError:
        sys.exit("No internet. Turn it on in the notebook settings.")
    bundle = find_bundle()
    os.environ["TEXT2SQL_DATA_DIR"] = str(bundle / "data")
    sys.path.insert(0, str(bundle / "src"))

    install = run([sys.executable, "-m", "pip", "install", VLLM, PEFT, SQLGLOT, "httpx"])
    (out / "pip.log").write_text(install.stdout + install.stderr)
    if install.returncode != 0:
        sys.exit("vLLM did not install; see pip.log")
    run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"])
    versions = run([sys.executable, "-c", "import importlib.metadata as m, torch; "
                    "print({p: m.version(p) for p in ['torch', 'vllm', 'transformers', 'peft', "
                    "'fastapi', 'uvicorn', 'httpx', 'sqlglot']}, torch.cuda.get_device_name(0))"])
    work = Run(bundle, out)
    result = {"run_id": run_id, "plan": PLAN, "versions": versions.stdout.strip(),
              "gpus": [line.split(" (UUID")[0]
                       for line in run(["nvidia-smi", "-L"]).stdout.splitlines()],
              "model": {"id": MODEL, "revision": REVISION, "dtype": "float16"},
              "max_model_len": work.manifest["max_model_len"], "output_cap": OUTPUT_CAP,
              "prompt_set": {"source": "Spider dev prompts", "seed": SEED,
                             "requests_per_level": REQUESTS, "warmup_per_level": WARMUP},
              "levels": LEVELS}

    def save() -> None:
        (out / "result.json").write_text(json.dumps(result, indent=2))

    if PLAN == "perf":
        vllm_part(work, bundle, result, save)
    m6_part(work, bundle, out, result, save)
    if PLAN == "compare":
        prefix_part(work, result, save)
    print(json.dumps({"run_id": run_id, "plan": PLAN}))


if __name__ == "__main__":
    main()
