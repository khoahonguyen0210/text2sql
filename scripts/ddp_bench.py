"""Time QLoRA training steps on one or two GPUs with the same global batch (Task 9.7).

Run it with torchrun. Each GPU keeps the per-GPU batch from the config, and gradient
accumulation is divided by the number of GPUs, so each optimizer step sees the same rows count.
--smoke runs a few steps on the CPU without 4-bit, to check the code path.
"""

import argparse
import json
import os
import statistics
import time
from dataclasses import asdict
from pathlib import Path

import torch
from train_qlora import build_model, load_records
from transformers import AutoTokenizer, Trainer, TrainerCallback, TrainingArguments

from text2sql.config import load_toml
from text2sql.data.spider import load_schemas
from text2sql.manifest import write_json
from text2sql.models.prompt import PromptConfig
from text2sql.models.train import Collator, LoraSettings, TrainSettings, encode_all
from text2sql.paths import PROCESSED_DIR


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def device_us(event) -> float:
    return (getattr(event, "self_device_time_total", None)
            or getattr(event, "self_cuda_time_total", 0))


def nccl_share(events, wall_s: float, steps: int) -> dict:
    from torch.autograd import DeviceType

    kernels = [e for e in events if e.device_type == DeviceType.CUDA]
    total = sum(device_us(e) for e in kernels) / 1000
    nccl = sum(device_us(e) for e in kernels if "nccl" in e.key.lower()) / 1000
    wall_ms = wall_s * 1000
    return {"steps": steps, "wall_ms": round(wall_ms, 1), "gpu_kernel_ms": round(total, 1),
            "nccl_kernel_ms": round(nccl, 1),
            "nccl_share_of_step_time": round(nccl / wall_ms, 4) if wall_ms else None,
            "nccl_share_of_gpu_kernel_time": round(nccl / total, 4) if total else None,
            "nccl_kernels": sorted({e.key for e in kernels if "nccl" in e.key.lower()})}


class StepClock(TrainerCallback):
    def __init__(self, profile_from: int, profile_steps: int, trace_path: Path):
        self.times: list[float] = []
        self.profile_from, self.profile_steps = profile_from, profile_steps
        self.trace_path = trace_path
        self.profiler = None
        self.profile: dict = {}

    def on_step_begin(self, args, state, control, **kwargs):
        sync()
        if self.profile_steps and state.global_step == self.profile_from:
            activities = [torch.profiler.ProfilerActivity.CPU]
            if torch.cuda.is_available():
                activities.append(torch.profiler.ProfilerActivity.CUDA)
            self.profiler = torch.profiler.profile(activities=activities)
            self.profiler.start()
            self.profile_started = time.perf_counter()
        self.started = time.perf_counter()

    def on_step_end(self, args, state, control, **kwargs):
        sync()
        now = time.perf_counter()
        self.times.append(now - self.started)
        if self.profiler and state.global_step == self.profile_from + self.profile_steps:
            self.profiler.stop()
            events = self.profiler.key_averages()
            self.profile = nccl_share(events, now - self.profile_started, self.profile_steps)
            sort = "self_cuda_time_total" if torch.cuda.is_available() else "self_cpu_time_total"
            self.trace_path.write_text(events.table(sort_by=sort, row_limit=25))
            self.profiler = None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--train-file", type=Path, default=PROCESSED_DIR / "train.jsonl")
    parser.add_argument("--steps", type=int, default=40, help="timed steps, warm-up included")
    parser.add_argument("--warmup-steps", type=int, default=5, help="steps left out of timing")
    parser.add_argument("--profile-steps", type=int, default=3, help="extra profiled steps")
    parser.add_argument("--global-batch", type=int,
                        help="rows per optimizer step; default is batch_size x grad_accum")
    parser.add_argument("--limit", type=int, help="first N training rows only")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local = int(os.environ.get("LOCAL_RANK", 0))
    raw = load_toml(args.config)
    lora = LoraSettings(**{**raw["lora"], "target_modules": tuple(raw["lora"]["target_modules"])})
    settings = TrainSettings(**raw["train"])
    per_process = torch.cuda.device_count() if world == 1 and torch.cuda.is_available() else 1
    batch = 1 if args.smoke else settings.batch_size
    global_batch = args.global_batch or (world * per_process if args.smoke
                                         else batch * settings.grad_accum)
    rows_per_pass = batch * world * per_process
    if global_batch % rows_per_pass:
        raise SystemExit(f"global batch {global_batch} does not split into {rows_per_pass}s")
    accum = global_batch // rows_per_pass
    args.out.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        torch.cuda.set_device(local)

    torch.manual_seed(settings.seed)
    prompt = PromptConfig(**raw["prompt"])
    tok = AutoTokenizer.from_pretrained(raw["model"]["id"], revision=raw["model"]["revision"])
    records = load_records(args.train_file, args.limit)
    encoded = encode_all(tok, records, load_schemas(), prompt, settings.max_seq_len)
    model = build_model(raw["model"], raw["quantization"], lora, args.smoke)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    total_steps = args.steps + args.profile_steps
    clock = StepClock(args.steps, args.profile_steps, args.out / f"profile_rank{rank}.txt")
    targs = TrainingArguments(
        output_dir=str(args.out / "checkpoints"),
        max_steps=total_steps,
        per_device_train_batch_size=batch,
        gradient_accumulation_steps=accum,
        learning_rate=settings.learning_rate,
        lr_scheduler_type=settings.lr_scheduler,
        warmup_steps=settings.warmup_ratio,
        weight_decay=settings.weight_decay,
        logging_steps=1,
        save_strategy="no",
        seed=settings.seed,
        data_seed=settings.seed,
        fp16=not args.smoke and raw["quantization"]["compute_dtype"] == "float16",
        gradient_checkpointing=not args.smoke,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        train_sampling_strategy="group_by_length",
        optim="adamw_torch",
        report_to="none",
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
        use_cpu=args.smoke and not torch.cuda.is_available(),
    )
    trainer = Trainer(model=model, args=targs, train_dataset=encoded.rows,
                      data_collator=Collator(tok.pad_token_id), callbacks=[clock])
    started = time.perf_counter()
    trainer.train()
    train_s = time.perf_counter() - started

    timed = clock.times[args.warmup_steps:args.steps]
    devices = torch.cuda.device_count() if torch.cuda.is_available() else 0
    record = {
        "rank": rank, "world_size": world, "gpus_per_process": per_process,
        "trainer_n_gpu": targs.n_gpu, "wrapper": type(trainer.model_wrapped).__name__,
        "gpu": torch.cuda.get_device_name(local) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__,
        "per_gpu_batch": batch, "grad_accum": accum, "global_batch": global_batch,
        "steps_run": len(clock.times), "steps_timed": len(timed),
        "step_s_median": round(statistics.median(timed), 3),
        "step_s_mean": round(statistics.mean(timed), 3),
        "samples_per_s": round(global_batch * len(timed) / sum(timed), 3),
        "train_s": round(train_s, 1),
        "peak_memory_gb": (round(torch.cuda.max_memory_allocated(local) / 1024**3, 2)
                           if torch.cuda.is_available() else None),
        "peak_memory_gb_per_gpu": [round(torch.cuda.max_memory_allocated(i) / 1024**3, 2)
                                   for i in range(devices)],
        "profile": clock.profile,
        "step_times_s": [round(t, 3) for t in clock.times],
        "train": asdict(settings) | {"max_steps": total_steps},
    }
    if rank == 0:
        record["loss_history"] = [{k: h[k] for k in ("step", "loss", "learning_rate") if k in h}
                                  for h in trainer.state.log_history if "loss" in h]
    write_json(args.out / f"rank{rank}.json", record)
    print(json.dumps({k: record[k] for k in ("rank", "world_size", "step_s_median",
                                             "samples_per_s", "peak_memory_gb")}))


if __name__ == "__main__":
    main()
