"""Kaggle entry point for serving: start vLLM on a T4 with both adapters, then run one plan."""

import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

PLAN = "serve-check"
VLLM = "vllm==0.32.0"
MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
REVISION = "2e1fd397ee46e1388853d2af2c993145b0f1098a"
PORT = 8000
WORK = Path("/kaggle/working")
NEEDED_FLAGS = ["--enable-lora", "--lora-modules", "--max-lora-rank", "--max-loras",
                "--max-model-len", "--dtype", "--gpu-memory-utilization", "--revision",
                "--generation-config"]
NEEDED_METRICS = ["vllm:num_requests_running", "vllm:num_requests_waiting",
                  "vllm:kv_cache_usage_perc"]


def find_bundle() -> Path:
    for path in Path("/kaggle/input").rglob("serving.json"):
        return path.parent
    sys.exit("serving.json not found; attach the serving dataset")


def run(command: list[str], **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(command, capture_output=True, text=True, check=False, **kwargs)


def get(path: str, timeout: float = 10.0) -> tuple[int, str]:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", timeout=timeout) as r:
            return r.status, r.read().decode()
    except Exception as e:
        return 0, type(e).__name__


def post(path: str, body: dict, timeout: float = 120.0) -> dict:
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}",
                                     data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as r:
        return json.loads(r.read().decode())


def gpu_memory_mib() -> list[int]:
    out = run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
    return [int(x) for x in out.stdout.split()] if out.returncode == 0 else []


def environment() -> dict:
    torch_info = run([sys.executable, "-c", "import torch, vllm; print(torch.__version__, "
                      "torch.version.cuda, vllm.__version__, torch.cuda.get_device_name(0), "
                      "torch.cuda.get_device_capability(0))"])
    return {
        "python": sys.version.split()[0],
        "nvidia_smi": run(["nvidia-smi"]).stdout,
        "gpus": run(["nvidia-smi", "-L"]).stdout.strip().splitlines(),
        "torch_cuda_vllm_gpu_capability": torch_info.stdout.strip() or torch_info.stderr[-500:],
    }


def start(args: list[str], env: dict, log_path: Path) -> subprocess.Popen:
    log = log_path.open("w")
    return subprocess.Popen(["vllm", "serve", *args], stdout=log, stderr=subprocess.STDOUT,
                            env=env)


def wait_ready(process: subprocess.Popen, timeout_s: float = 1200.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if process.poll() is not None:
            return False
        if get("/health", timeout=5)[0] == 200:
            return True
        time.sleep(5)
    return False


def stop(process: subprocess.Popen) -> None:
    process.terminate()
    try:
        process.wait(timeout=60)
    except subprocess.TimeoutExpired:
        process.kill()


def checks(first_prompt: str) -> dict:
    health, _ = get("/health")
    status, models = get("/v1/models")
    ids = [m["id"] for m in json.loads(models)["data"]] if status == 200 else []
    metrics_status, metrics = get("/metrics")
    completion = post("/v1/completions", {"model": "sql-r16", "prompt": first_prompt,
                                          "max_tokens": 64, "temperature": 0})
    return {
        "health": health,
        "models_status": status,
        "models": ids,
        "both_adapters_listed": {"sql-r8", "sql-r16"} <= set(ids),
        "metrics_status": metrics_status,
        "metrics_found": {name: name in metrics for name in NEEDED_METRICS},
        "smoke_completion": completion["choices"][0]["text"],
    }


def run_gate(prompts: Path, out: Path) -> dict:
    subset = set(json.loads((prompts / "subset_ids.json").read_text()))
    items = [row for row in map(json.loads, (prompts / "dev_prompts.jsonl").open())
             if row["id"] in subset]
    rows, started = [], time.time()
    for item in items:
        reply = post("/v1/completions", {"model": "sql-r16", "prompt": item["prompt"],
                                         "max_tokens": 256, "temperature": 0})
        choice = reply["choices"][0]
        rows.append({"id": item["id"], "db_id": item["db_id"], "text": choice["text"],
                     "finish_reason": choice["finish_reason"],
                     "prompt_tokens": reply["usage"]["prompt_tokens"],
                     "expected_prompt_tokens": item["prompt_tokens"],
                     "completion_tokens": reply["usage"]["completion_tokens"]})
    (out / "gate_outputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return {"adapter": "sql-r16", "requests": len(rows), "concurrency": 1, "temperature": 0,
            "max_tokens": 256, "seconds": round(time.time() - started, 1),
            "prompt_token_mismatches": sum(r["prompt_tokens"] != r["expected_prompt_tokens"]
                                           for r in rows)}


def main() -> None:
    run_id = f"{PLAN}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    out = WORK / "serving" / run_id
    out.mkdir(parents=True)
    result = {"run_id": run_id, "plan": PLAN, "vllm_pin": VLLM,
              "model": {"id": MODEL, "revision": REVISION}}
    if run(["nvidia-smi", "-L"]).returncode != 0:
        sys.exit("No GPU attached to this session.")
    try:
        socket.create_connection(("pypi.org", 443), timeout=10).close()
    except OSError:
        sys.exit("No internet. Turn it on in the notebook settings.")

    bundle = find_bundle()
    spec = json.loads((bundle / "serving.json").read_text())
    prompts = bundle / "prompts"
    manifest = json.loads((prompts / "manifest.json").read_text())
    first_prompt = json.loads((prompts / "dev_prompts.jsonl").open().readline())["prompt"]

    install = run([sys.executable, "-m", "pip", "install", VLLM])
    (out / "pip.log").write_text(install.stdout + install.stderr)
    result["install_ok"] = install.returncode == 0
    result["environment"] = environment()
    if not result["install_ok"]:
        result["error"] = install.stderr[-3000:]
        (out / "result.json").write_text(json.dumps(result, indent=2))
        sys.exit("vLLM did not install; see pip.log")

    help_text = (run(["vllm", "serve", "--help=all"]).stdout
                 or run(["vllm", "serve", "--help"]).stdout)
    (out / "serve_help.txt").write_text(help_text)
    result["flags_found"] = {flag: flag in help_text for flag in NEEDED_FLAGS}
    if not all(result["flags_found"].values()):
        (out / "result.json").write_text(json.dumps(result, indent=2))
        sys.exit("A needed vllm serve flag is missing; see serve_help.txt")

    adapters = bundle / "adapters"
    args = [MODEL, "--revision", REVISION, "--dtype", "half", "--generation-config", "vllm",
            "--enable-lora",
            "--lora-modules", f"sql-r8={adapters / 'qlora-r8'}",
            f"sql-r16={adapters / 'qlora-r16'}",
            "--max-lora-rank", str(spec["max_lora_rank"]), "--max-loras", "2",
            "--max-model-len", str(manifest["max_model_len"]),
            "--gpu-memory-utilization", "0.90", "--host", "127.0.0.1", "--port", str(PORT)]
    env = {**os.environ, "HF_HUB_DISABLE_TELEMETRY": "1", "VLLM_NO_USAGE_STATS": "1"}
    attempts = []
    for attempt, override in enumerate([None, "TRITON_ATTN"], start=1):
        extra, attempt_env = [], dict(env)
        if override and "--attention-backend" in help_text:
            extra = ["--attention-backend", override]
        elif override:
            attempt_env["VLLM_ATTENTION_BACKEND"] = override
        log_path = out / f"server_attempt{attempt}.log"
        started = time.time()
        process = start(args + extra, attempt_env, log_path)
        ready = wait_ready(process)
        record = {"attempt": attempt, "backend_override": override, "args": args + extra,
                  "ready": ready, "seconds_to_ready": round(time.time() - started, 1)}
        log = log_path.read_text(errors="replace")
        record["backend_lines"] = [line[-200:] for line in log.splitlines()
                                   if re.search(r"backend", line, re.IGNORECASE)][:10]
        record["sampling_default_lines"] = [line[-300:] for line in log.splitlines()
                                            if "generation_config" in line][:5]
        if ready:
            record["gpu_memory_mib_after_load"] = gpu_memory_mib()
            record["checks"] = checks(first_prompt)
            if PLAN == "gate":
                record["gate"] = run_gate(prompts, out)
            record["gpu_memory_mib_after_requests"] = gpu_memory_mib()
        else:
            record["error_tail"] = log[-4000:]
        stop(process)
        attempts.append(record)
        if ready:
            break
    result["attempts"] = attempts
    result["served"] = attempts[-1]["ready"]
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ["run_id", "install_ok", "served"]}, indent=2))
    if not result["served"]:
        sys.exit("vLLM could not serve the model on this GPU; see result.json")


if __name__ == "__main__":
    main()
