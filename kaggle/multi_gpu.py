"""Kaggle entry point for the two-GPU tests: training speed, then two ways to serve."""

import json
import os
import socket
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

PLAN = "multi-gpu"
TRAIN_PACKAGES = ["transformers==5.20.0", "peft==0.21.2", "accelerate==1.15.0",
                  "bitsandbytes==0.50.2", "sqlglot==30.23.0"]
STEPS, WARMUP_STEPS, PROFILE_STEPS = 40, 5, 3
RUNS = {"multi-gpu": (16, [("one_gpu", "1gpu", "0", False), ("two_gpu", "2gpu", "0,1", True)]),
        "train-gpus": (32, [("one_gpu", "1gpu", "0", False),
                            ("data_parallel", "dp", "0,1", False),
                            ("ddp", "ddp", "0,1", True)])}
WORK = Path("/kaggle/working")


def run(command: list[str], **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(command, capture_output=True, text=True, check=False, **kwargs)


def find_bundle() -> Path:
    for path in Path("/kaggle/input").rglob("serving.json"):
        return path.parent
    sys.exit("serving.json not found; attach the serving dataset")


def train(bundle: Path, out: Path, name: str, devices: str, torchrun: bool,
          global_batch: int, env: dict) -> dict:
    folder = out / f"train_{name}"
    count = len(devices.split(","))
    launcher = ([sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", str(count)]
                if torchrun else [sys.executable])
    command = [*launcher, str(bundle / "scripts" / "ddp_bench.py"),
               "--config", str(bundle / "configs" / "qlora.toml"),
               "--train-file", str(bundle / "data" / "processed" / "train.jsonl"),
               "--global-batch", str(global_batch),
               "--steps", str(STEPS), "--warmup-steps", str(WARMUP_STEPS),
               "--profile-steps", str(PROFILE_STEPS), "--out", str(folder)]
    done = run(command, env={**env, "CUDA_VISIBLE_DEVICES": devices}, cwd=WORK)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "log.txt").write_text(done.stdout + done.stderr)
    ranks = [json.loads(p.read_text()) for p in sorted(folder.glob("rank*.json"))]
    return {"ok": done.returncode == 0 and len(ranks) == (count if torchrun else 1),
            "launch": "torchrun" if torchrun else "python", "visible_gpus": devices,
            "ranks": ranks, "error_tail": "" if done.returncode == 0 else done.stderr[-4000:]}


def compare(one: dict, two: dict) -> dict:
    a, b = one["ranks"][0], two["ranks"][0]
    speedup = b["samples_per_s"] / a["samples_per_s"]
    losses_a = {h["step"]: h["loss"] for h in a["loss_history"]}
    losses_b = {h["step"]: h["loss"] for h in b["loss_history"]}
    steps = sorted(set(losses_a) & set(losses_b))
    gaps = [abs(losses_a[s] - losses_b[s]) for s in steps]
    last = steps[-10:]
    return {"one_gpu_samples_per_s": a["samples_per_s"],
            "two_gpu_samples_per_s": b["samples_per_s"],
            "speedup": round(speedup, 3), "scaling_efficiency": round(speedup / 2, 3),
            "loss_steps_compared": len(steps),
            "loss_mean_abs_gap": round(sum(gaps) / len(gaps), 4) if gaps else None,
            "loss_last10_mean": {"one_gpu": round(sum(losses_a[s] for s in last) / len(last), 4),
                                 "two_gpu": round(sum(losses_b[s] for s in last) / len(last), 4)}}


def main() -> None:
    run_id = f"{PLAN}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    out = WORK / "serving" / run_id
    out.mkdir(parents=True)
    gpus = [line.split(" (UUID")[0] for line in run(["nvidia-smi", "-L"]).stdout.splitlines()]
    result = {"run_id": run_id, "plan": PLAN, "gpus": gpus}

    def save() -> None:
        (out / "result.json").write_text(json.dumps(result, indent=2))

    if len(gpus) < 2:
        result["skipped"] = "This session has fewer than two GPUs."
        save()
        sys.exit(result["skipped"])
    try:
        socket.create_connection(("pypi.org", 443), timeout=10).close()
    except OSError:
        sys.exit("No internet. Turn it on in the notebook settings.")
    bundle = find_bundle()
    env = {**os.environ, "PYTHONPATH": str(bundle / "src"),
           "TEXT2SQL_DATA_DIR": str(bundle / "data"),
           "TEXT2SQL_ARTIFACTS_DIR": str(WORK / "artifacts"),
           "HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false"}

    install = run([sys.executable, "-m", "pip", "install", *TRAIN_PACKAGES])
    (out / "pip_train.log").write_text(install.stdout + install.stderr)
    run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"])
    result["train_packages"] = TRAIN_PACKAGES
    global_batch, runs = RUNS[PLAN]
    result["train_settings"] = {"steps_timed": STEPS - WARMUP_STEPS, "warmup_steps": WARMUP_STEPS,
                                "profile_steps": PROFILE_STEPS, "global_batch": global_batch}
    training = {}
    for key, name, devices, torchrun in runs:
        training[key] = train(bundle, out, name, devices, torchrun, global_batch, env)
        if not training[key]["ok"]:
            break
    result["training"] = training
    if training["one_gpu"]["ok"]:
        training["comparison"] = {key: compare(training["one_gpu"], training[key])
                                  for key, *_ in runs[1:] if training.get(key, {}).get("ok")}
    save()
    if PLAN == "train-gpus":
        print(json.dumps(training["comparison"], indent=2))
        return

    sys.path.insert(0, str(bundle / "kaggle"))
    sys.path.insert(0, str(bundle / "src"))
    import perf

    os.environ["TEXT2SQL_DATA_DIR"] = str(bundle / "data")
    install = run([sys.executable, "-m", "pip", "install", perf.VLLM, "httpx"])
    (out / "pip_serve.log").write_text(install.stdout + install.stderr)
    if install.returncode != 0:
        save()
        sys.exit("vLLM did not install; see pip_serve.log")
    work = perf.Run(bundle, out)
    adapters = work.lora_args(["sql-r8", "sql-r16"])

    work.env["CUDA_VISIBLE_DEVICES"] = "0,1"
    attempts, server = [], None
    for extra in ([], ["--enforce-eager", "--disable-custom-all-reduce"]):
        server, record = work.vllm(f"tp2_attempt{len(attempts) + 1}", perf.MODEL,
                                   [*adapters, "--tensor-parallel-size", "2", *extra])
        attempts.append(record)
        if server:
            break
    result["tensor_parallel"] = {"attempts": attempts}
    if server:
        result["tensor_parallel"]["sweep"] = work.sweep("tp2", "sql-r16")
        result["tensor_parallel"]["gpu_memory_mib_after_sweep"] = perf.gpu_memory_mib()
        perf.stop(server)
    save()

    servers, records = [], []
    for gpu, port in ((0, 8000), (1, 8001)):
        work.env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        server, record = work.vllm(f"replica{gpu}", perf.MODEL, adapters, port)
        servers.append(server)
        records.append(record)
        if not server:
            break
    result["replicas"] = {"servers": records}
    if len(servers) == 2 and all(servers):
        urls = ("http://127.0.0.1:8000", "http://127.0.0.1:8001")
        items = [{**item, "url": urls[i % 2]} for i, item in enumerate(work.items)]
        work.warmup = [{**item, "url": urls[i % 2]} for i, item in enumerate(work.warmup)]
        levels = []
        for concurrency in perf.LEVELS:
            summary = work.level("replicas", "sql-r16", items, concurrency, poll=False)
            levels.append(summary)
            if (summary["errors"] > perf.MAX_ERROR_SHARE * summary["requests"]
                    or summary["wall_s"] > perf.MAX_LEVEL_S):
                summary["stopped_sweep"] = True
                break
        result["replicas"]["sweep"] = levels
        result["replicas"]["gpu_memory_mib_after_sweep"] = perf.gpu_memory_mib()
    for server in servers:
        if server:
            perf.stop(server)
    save()
    print(json.dumps({"run_id": run_id, "training": training.get("comparison"),
                      "tp_ready": bool(attempts[-1]["ready"])}, indent=2))


if __name__ == "__main__":
    main()
