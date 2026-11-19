# Serving the model

This page records how the fine-tuned model is served with vLLM on a free Kaggle T4 GPU, and what was measured. Every number here comes from a saved run. Spider dev scores in the README stay as they are. The serving checks use a labeled subset and are never merged into those scores.

## Server setup

*Run `serve-check-20261113T003141Z`, saved in [`serve_check.json`](../results/serving/serve_check.json).*

| Item | Value |
|---|---|
| GPU | Tesla T4, compute capability 7.5. The session had two; this run used one. |
| Driver and CUDA | 580.178.04, CUDA 13.0 |
| Software | Python 3.13, PyTorch 2.13.0, vLLM 0.32.0 |
| Model | Qwen2.5-Coder-1.5B-Instruct at revision `2e1fd39`, float16 |
| Adapters | `sql-r8` (rank 8) and `sql-r16` (rank 16), loaded at start |
| Settings | `--max-model-len 953`, `--max-lora-rank 16`, `--max-loras 2`, `--gpu-memory-utilization 0.90` |
| Attention backend | `TRITON_ATTN`, chosen by vLLM itself. FlashAttention 2 needs a newer GPU. |
| Memory | Model weights 3.05 GiB. CUDA graphs 0.62 GiB, plus 0.33 GiB for LoRA. KV cache 8.53 GiB. |
| KV cache | 316,920 tokens, enough for about 332 requests of 953 tokens at once |
| GPU memory in use | 13,285 MiB of 15,360 MiB after loading |
| Time to ready | 250 seconds, including the model download, compilation and graph capture |
| Sampling defaults | Taken from the model's `generation_config.json` in this run. Later runs use `--generation-config vllm`, as explained in the correctness check below. |
| `/health` | 200 |
| `/v1/models` | Lists the base model, `sql-r8` and `sql-r16` |
| `/metrics` | 200, with `vllm:num_requests_running`, `vllm:num_requests_waiting` and `vllm:kv_cache_usage_perc` |

`--max-model-len` comes from the data. The longest dev prompt has 697 tokens, and the output cap is 256. A single test question, sent to `sql-r16`, returned `SELECT count(*) FROM singer`, the same SQL as the saved prediction.

## Correctness check

*Written before the run.*

Before any speed number is reported, vLLM must give the same answers as the saved predictions. Those predictions came from Transformers and PEFT, with the adapter merged into float16 weights. vLLM applies the adapter separately at run time and uses different GPU kernels. In float16, either difference can change one token in a long answer, so some SQL may differ even when nothing is wrong.

**Setup**

- 200 dev questions, chosen with seed 20261112 (`subset_ids.json`).
- The same prompts as the saved run: the same template, the same tokenizer revision, and the same token count for every prompt.
- Greedy decoding with at most 256 new tokens, sent to the `sql-r16` adapter.

**What is compared**

1. **Exact SQL agreement:** the share of questions where the extracted SQL is the same text as in the saved prediction.
2. **Execution accuracy (EX)** of the vLLM answers and of the saved answers on the same 200 questions, scored by the project's evaluator.

**The check passes when both hold:**

- **EX differs by at most 2 points**, that is, at most 4 of the 200 questions. One question is 0.5 points.
- **Exact SQL agreement is at least 85%.**

If EX is within 2 points but agreement is below 85%, the check is recorded as "passed with a note". The differing examples and their likely cause are written down before any speed number is reported.

If EX differs by more than 2 points, the check fails. No speed number is reported until the cause is found and recorded.

### First run: failed

*Run `gate-20261113T031149Z`, saved in [`gate-20261113T031149Z.json`](../results/serving/gate-20261113T031149Z.json).*

| Check | Result |
|---|---|
| Exact SQL agreement | 52.5% (105 of 200) |
| EX, vLLM | 64.5% (129 of 200) |
| EX, saved answers | 73.5% (147 of 200) |
| EX gap | -9.0 points. 20 questions went from right to wrong, 2 from wrong to right. |
| Prompt token counts | Same as the saved run for all 200 prompts |

**Cause.** vLLM reads default sampling settings from the model's `generation_config.json` unless told not to. The server log shows it:

```
Default vLLM sampling parameters have been overridden by the model's `generation_config.json`:
`{'repetition_penalty': 1.1, 'temperature': 0.7, 'top_k': 20, 'top_p': 0.8}`.
```

The requests set `temperature` to 0, so decoding stayed greedy, but the repetition penalty of 1.1 still applied. The saved run used 1.0. In vLLM, this penalty also counts the prompt tokens. The prompt holds the table and column names, so the model was pushed away from copying them exactly. The answers show this: `Name` became `name`, and `pet_age` became `petage`.

The adapter itself was applied. The vLLM answers match the saved rank-16 answers on 52.5% of the questions, but the saved base-model answers on only 7%.

**Fix.** Every vLLM server now starts with `--generation-config vllm`. vLLM then uses its own defaults, with no repetition penalty. The server log is checked for the line above. The check is run again with no other change.

### Second run: passed

*Run `gate-20261113T054348Z`, saved in [`gate-20261113T054348Z.json`](../results/serving/gate-20261113T054348Z.json). The server log has no line about `generation_config.json` overriding the defaults.*

| Check | Result |
|---|---|
| Exact SQL agreement | 99.0% (198 of 200) |
| EX, vLLM | 73.5% (147 of 200) |
| EX, saved answers | 73.5% (147 of 200) |
| EX gap | 0.0 points. No question changed from right to wrong, or from wrong to right. |
| Prompt token counts | Same as the saved run for all 200 prompts |
| Time | 246 seconds for 200 requests, one at a time |

The two answers that differ are both still correct:

- `dev-00219`: the saved answer finds the airline with a subquery. The vLLM answer joins the `airlines` table instead.
- `dev-00842`: the saved answer groups by `T1.Name`. The vLLM answer groups by `T1.Conductor_ID`.

In each pair, the two answers are the same up to one token and then take a different path. This is the small float16 difference that the setup above expected.

## Load test plan

*Written before the run.*

The same client measures vLLM and the project's own API (FastAPI and Transformers, named `m6` in the notebooks). The client is a small asynchronous program in `src/text2sql/serving/loadtest.py`. `vllm bench serve` cannot call the project's API, and one client keeps the comparison fair.

| Setting | Value |
|---|---|
| Prompts | Spider dev prompts, shuffled once with seed 20261112. The same 200 measured requests at every level, plus 8 different warm-up requests before each level. |
| Output cap | 256 new tokens, greedy. Answers stop early at the end of the SQL, as in normal use. |
| Concurrency | 1, 2, 4, 8, 16, 32 and 64. Each of N workers sends its next request as soon as the last one returns (closed loop). |
| What is timed | From sending the request to receiving the last token, on the client, in the same notebook as the server. |
| Measured | Time to first token (TTFT), time per output token (TPOT), time between tokens, end-to-end p50/p95/p99, requests per second, output tokens per second, errors |
| Server state | `vllm:num_requests_running`, `vllm:num_requests_waiting` and `vllm:kv_cache_usage_perc`, read once per second |
| vLLM | `sql-r16` adapter, with the server settings from the server setup above |
| Project's API | The project's FastAPI service on the same T4, never at the same time as vLLM. It runs in float16 with the adapter merged, as the API loads it. Its rate limit is raised so that it does not reject the test. It does not stream, so its TTFT equals its full response time. |
| Stop early | A level stops the sweep if more than 10% of its requests fail, or if it runs longer than 20 minutes. |

**Choosing the level for the multi-adapter tests:** the lowest concurrency whose output tokens per second reach at least 90% of the best level in the vLLM sweep.

## Load test results

*Run `perf-20261113T062801Z`, saved in [`perf-20261113T062801Z.json`](../results/serving/perf-20261113T062801Z.json). Rows for every request and the server state, read once per second, are in [`perf-20261113T062801Z/vllm/`](../results/serving/perf-20261113T062801Z/vllm/).*

Conditions: one Tesla T4, vLLM 0.32.0, Qwen2.5-Coder-1.5B-Instruct at revision `2e1fd39` in float16 with the `sql-r16` adapter, max model length 953, Spider dev prompts with seed 20261112, output cap 256, warm (8 warm-up requests before each level).

| Requests at once | Requests/s | Output tokens/s | TTFT p50 (ms) | TPOT p50 (ms) | End-to-end p50 / p95 / p99 (ms) | Errors | Peak KV cache use |
|---|---|---|---|---|---|---|---|
| 1 | 0.92 | 25.8 | 87 | 36.7 | 821 / 2,423 / 4,424 | 0 | 0.3% |
| 2 | 1.77 | 50.0 | 117 | 37.0 | 817 / 2,530 / 4,451 | 0 | 0.4% |
| 4 | 3.31 | 93.3 | 122 | 38.2 | 846 / 2,616 / 4,474 | 0 | 0.5% |
| 8 | 5.91 | 166.5 | 128 | 40.7 | 900 / 2,768 / 4,759 | 0 | 0.8% |
| 16 | 9.69 | 272.9 | 146 | 45.3 | 1,023 / 2,989 / 5,268 | 0 | 1.2% |
| 32 | 14.12 | 397.6 | 186 | 57.6 | 1,278 / 3,829 / 6,095 | 0 | 1.6% |
| 64 | 17.76 | 500.3 | 275 | 83.4 | 1,885 / 5,382 / 7,132 | 0 | 2.3% |

- No request failed, and no request ever waited in vLLM's queue (`vllm:num_requests_waiting` stayed at 0).
- Answers are short: 28.2 output tokens on average. The p95 and p99 times come from the longer answers, not from waiting.
- From 1 to 4 requests at once, output tokens per second almost double at each step, and the time per token barely changes (36.7 to 38.2 ms). After that, each step gains less: 64 requests give 1.26x the output of 32.
- There is no clear knee up to 64. Only 64 reached 90% of the best output (500.3 tokens/s), so the multi-adapter tests below use 64. The KV cache was at most 2.3% full, so the server could take more requests at once. This sweep stopped at 64, as planned.

**Repeat run.** The first perf run, `perf-20261113T060339Z`, stopped later at the merge step because the Kaggle image had an old `torchao` that PEFT refuses. Its vLLM sweep had already finished. At every level, its output tokens per second are within 0.8% of the run above ([`perf-20261113T060339Z.json`](../results/serving/perf-20261113T060339Z.json)).

**Note added later: the prefix cache.** vLLM's prefix cache was on in this run, as it is by default. When a new prompt starts with the same tokens as an earlier one, vLLM reuses the stored keys and values for that start instead of computing them again. Prompts for one database share their schema, and every level sent the same 200 prompts to the same server. So after the first level, almost every prompt was already in the cache. The server log shows a hit rate of about 85% near the end of the first level and about 97% near the end of the sweep. Every vLLM sweep on this page used this method, so they can be compared with each other. The project's API has no such cache, so it is compared with vLLM only after the [prefix cache test](#prefix-cache-plan). That test ran later: with a new server for each level, 64 requests gave 418.2 output tokens per second, and the first load test's 500.3 is 21% higher than that ([prefix cache results](#prefix-cache-results)).

## Bandwidth analysis

*Same run, `perf-20261113T062801Z`, same GPU.*

When one request is decoded at a time, each new token needs one full read of the model weights from GPU memory. So memory bandwidth sets an upper limit on single-stream speed.

| Step | Input | Result |
|---|---|---|
| Measured bandwidth | A 1 GiB tensor copied on the GPU 20 times, timed with CUDA events. Median time 8.91 ms. Each copy reads 1 GiB and writes 1 GiB. | 2 x 1,073,741,824 bytes / 0.00891 s = **241 GB/s** |
| Weight bytes | 1,543,714,304 parameters in float16 (the input and output embeddings are shared, so they count once) | 1,543,714,304 x 2 = **3.09 GB** |
| Ceiling | 241 GB/s / 3.09 GB per token | **78.1 tokens/s** |
| Single-stream speed | Median TPOT at 1 request: 36.7 ms | 1 / 0.0367 s = **27.2 tokens/s** |
| Share of ceiling | 27.2 / 78.1 | **34.9%** |

NVIDIA lists the T4 at 320 GB/s, so the copy test reached about 75% of that figure.

Single-stream decoding reaches about a third of the ceiling. This run does not split the rest into causes. One part is the adapter: at 64 requests, the merged model takes 47.5 ms per token and the adapter takes 83.4 ms (next section).

The ceiling also explains the load test curve. With N requests in one batch, one read of the weights produces N tokens. At 64 requests, the server made 500.3 output tokens per second, 6.4 times the single-stream ceiling. This is possible only because the batch shares each weight read. As the batch grows, the work per step grows too, and the time per token rises from 36.7 ms to 83.4 ms. That is why the gains get smaller at 32 and 64.

## Multi-adapter results

*Same run, `perf-20261113T062801Z`, at 64 requests at once.*

| Setup | Output tokens/s | Requests/s | TPOT p50 (ms) | End-to-end p95 (ms) | GPU memory in use |
|---|---|---|---|---|---|
| Adapter alone: all requests to `sql-r16` | 500.3 | 17.76 | 83.4 | 5,382 | 13,285 MiB |
| Merged weights: `sql-r16` merged into the float16 base, no LoRA | 841.3 | 29.87 | 47.5 | 3,378 | 13,303 MiB |
| Mixed traffic: `sql-r8` and `sql-r16` in turn, one server | 373.4 | 13.34 | 95.4 | 6,997 | 13,481 MiB |
| One server per adapter: two servers, each with 45% of GPU memory, same mixed traffic | 222.3 | 7.94 | 150.8 | 12,425 | 13,941 MiB for both |

- **LoRA cost.** At this load, merged weights give 1.68x the output of the adapter (841.3 / 500.3). The adapter is applied at run time on every token. The adapter row comes from the sweep, where the prompts were already cached, and the merged row from a new server. So the cache favors the adapter here, and the real LoRA cost may be a little larger.
- **Mixed traffic.** Two adapters in one batch give 25% less output than one adapter (373.4 / 500.3 = 0.75).
- **One server per adapter.** Both servers fit on the T4, each with a much smaller KV cache: 2.33 GiB and 2.01 GiB, against 8.53 GiB for the one shared server. For the same mixed traffic, one shared server gave 1.68x the output of two servers (373.4 / 222.3), and its p95 time was 44% lower.
- **Why two servers were slower is not known.** Their smaller KV caches were not the limit. On the shared server, the 64 mixed requests filled at most 3.1% of its 316,920 tokens, about 9,800 tokens, and each small server holds 74,619 tokens or more. Three things may play a part, and this run did not separate them. The two servers take turns on one GPU instead of sharing one batch. The shared server had the `sql-r16` prompts in its prefix cache from the sweep, and the two new servers did not. And the 8 warm-up requests all went to the `sql-r8` server under the name `sql-r16`, so they failed, and neither server was warmed up. The warm-up is fixed in the code now, after this run. The prefix cache test later measured the cache part for one adapter: at 64 requests, sending the same prompts again gave 1.21x the output of a new server. So the cache can explain only part of the 1.68x.
- GPU memory in use is read with `nvidia-smi`. vLLM reserves most of its share at start, so these values follow the memory setting more than the real need.

## Two GPUs plan

*Written before the run.*

Kaggle's T4 sessions for this account come with two T4s. Both runs below use the same session.

**Training with DDP**

| Setting | Value |
|---|---|
| Config | `configs/qlora.toml`, the same file as the one-GPU QLoRA run |
| Global batch | 16 rows per optimizer step on both setups. One GPU: 2 rows x 8 accumulation steps. Two GPUs: 2 rows x 4 accumulation steps x 2 GPUs. |
| Steps | 43 optimizer steps on each setup: 5 warm-up steps, 35 timed steps, then 3 steps under `torch.profiler` |
| Same on both | Seed, learning rate, schedule, LoRA settings, 4-bit base and packages |
| Launch | One GPU: plain `python`. Two GPUs: `torchrun --nproc_per_node 2`, one model copy per GPU. |
| Measured | Samples per second, step time, peak memory per GPU, loss at every step, and NCCL kernel time in the profiled steps |

Speedup = two-GPU samples per second / one-GPU samples per second. Scaling efficiency = speedup / 2. NCCL time is GPU kernel time. DDP overlaps it with the backward pass, so its share of step time is an upper bound on the time lost to communication.

**Serving with two GPUs**

| Setup | How it runs |
|---|---|
| Tensor parallel | One vLLM server with `--tensor-parallel-size 2`. If it fails to start, it is tried once more with `--enforce-eager --disable-custom-all-reduce`. |
| Two replicas | Two one-GPU vLLM servers on ports 8000 and 8001. The client sends requests to them in turn. |

Both use the same server settings, prompts, output cap, adapter and concurrency levels as the one-GPU load test.

**Note added after the first two-GPU run.** The plan above assumed that the saved QLoRA runs used one GPU and 16 rows per step. They did not. Both saved runs took 534 optimizer steps for 2 epochs of 8,533 rows, which is 32 rows per step. The Kaggle session had two T4s, and when one Python process sees two GPUs, the Hugging Face `Trainer` splits each batch across both with `torch.nn.DataParallel`. So each step used 2 rows x 2 GPUs x 8 accumulation steps. The learning rate schedule confirms this: it reached zero at step 534.

The first two-GPU run used 16 rows per step, as planned. Its results are below. A second run, the `train-gpus` notebook, measures three setups at 32 rows per step to match the saved runs. It ran later, and it showed that this note is wrong about `DataParallel`: see [training at 32 rows per step](#two-gpus-training-at-32-rows-per-step).

| Setup | Launch | Rows per step |
|---|---|---|
| One GPU | `python`, one GPU visible | 2 rows x 16 accumulation steps |
| DataParallel (how the saved runs trained) | `python`, two GPUs visible | 2 rows x 2 GPUs x 8 accumulation steps |
| DDP | `torchrun --nproc_per_node 2` | 2 rows x 2 GPUs x 8 accumulation steps |

## Two GPUs: serving results

*Run `multi-gpu-20261113T062014Z`, saved in [`multi-gpu-20261113T062014Z.json`](../results/serving/multi-gpu-20261113T062014Z.json), with rows for every request in [`multi-gpu-20261113T062014Z/`](../results/serving/multi-gpu-20261113T062014Z/). The one-GPU column comes from `perf-20261113T062801Z`, a separate session on the same Kaggle machine type.*

Conditions: two Tesla T4s, vLLM 0.32.0, the same model, adapter, prompts, output cap and warm-up as the one-GPU load test.

| Requests at once | One GPU: tokens/s | Tensor parallel: tokens/s | Two replicas: tokens/s | One GPU: p95 (ms) | Tensor parallel: p95 (ms) | Two replicas: p95 (ms) |
|---|---|---|---|---|---|---|
| 1 | 25.8 | 36.0 | 26.0 | 2,423 | 1,740 | 2,505 |
| 2 | 50.0 | 69.0 | 51.2 | 2,530 | 1,811 | 2,505 |
| 4 | 93.3 | 126.4 | 95.3 | 2,616 | 1,898 | 2,530 |
| 8 | 166.5 | 222.4 | 173.2 | 2,768 | 2,114 | 2,630 |
| 16 | 272.9 | 354.4 | 294.0 | 2,989 | 2,360 | 2,809 |
| 32 | 397.6 | 512.9 | 459.9 | 3,829 | 3,130 | 3,178 |
| 64 | 500.3 | 639.5 | 616.2 | 5,382 | 4,198 | 4,074 |

| Setup | Start | Memory after start |
|---|---|---|
| Tensor parallel | Started on the first try, with no extra flags, in 310 s | 13,829 MiB on each GPU |
| Two replicas | 225 s and 185 s | 13,285 MiB and 13,611 MiB |

- **Tensor parallel** splits each layer across both GPUs, so every token is faster. The time per token at 1 request fell from 36.7 ms to 26.3 ms. It gave the most output at every level tested, from 1.40x one GPU at 1 request to 1.28x at 64.
- **Two replicas** do not help a single request: at 1 request, the output is the same as one GPU. They help only when there is enough traffic to share. At 64 requests, they gave 1.23x one GPU and had the lowest p95 (4,074 ms).
- At 64 requests, each replica handles 32 requests. One GPU reached 397.6 tokens/s at 32, so two replicas could reach about 795 tokens/s. They reached 616.2, about 77% of that. The shortfall grows with load: under 1% at 2 requests, 12% at 16, and 23% at 64. This run did not measure CPU use. One possible cause is that both servers and the client share the session's CPU.

**Answer: one server on two GPUs, or two servers?** Up to 64 requests at once, one tensor-parallel server gave more output than two replicas at every level. Its p95 was lower up to 32 requests, and 3% higher at 64.

## Two GPUs: training results

*Same run, `multi-gpu-20261113T062014Z`, at 16 rows per optimizer step, as in the plan. Both setups ran in the same session.*

| Setup | Rows per step | Median step time | Samples/s | Peak memory per GPU |
|---|---|---|---|---|
| One GPU | 2 rows x 8 accumulation steps | 7.55 s | 1.95 | 6.99 GB |
| DDP, two GPUs | 2 rows x 4 accumulation steps x 2 GPUs | 3.83 s | 3.70 | 7.06 GB and 7.00 GB |

| Step | Input | Result |
|---|---|---|
| Speedup | 3.701 / 1.946 samples/s | **1.90x** |
| Scaling efficiency | 1.90 / 2 | **95%** |
| NCCL time, GPU 0 | 685 ms of 14,652 ms in the 3 profiled steps | **4.7%** of step time |
| NCCL time, GPU 1 | 1,792 ms of 14,662 ms in the 3 profiled steps | **12.2%** of step time |

- Samples per second count the 35 timed steps only. The 5 warm-up steps and the 3 profiled steps are left out.
- Peak memory is the most memory PyTorch held on each GPU. Each GPU keeps a full copy of the 4-bit model, so two GPUs do not save memory.
- DDP runs NCCL during the backward pass, at the same time as other work. So these shares are the most time that communication could cost, not the time it did cost.
- **Loss.** Over all 43 steps, the mean loss was 0.298 on one GPU and 0.294 on two. Over the last 10 steps, it was 0.232 and 0.254, with a standard deviation of 0.049 and 0.072 between steps. The gap is smaller than the normal change from step to step. The two setups do not see the rows in the same order, so the loss at any one step is not the same.
- **Row order.** Training groups rows of similar length, so step time follows row length. On one GPU it fell from 23.0 s to 5.5 s during the run. The two setups see the rows in a different order, so some of the speedup may come from different rows. This run did not count tokens per second, which would remove this effect.

**Answer: how much faster is training on two GPUs?** With the same 16 rows per step, DDP on two T4s trained 1.90x as fast as one T4, a scaling efficiency of 95%. NCCL kernels took at most 4.7% to 12.2% of step time.

## Two GPUs: training at 32 rows per step

*Run `train-gpus-20261114T004447Z`, saved in [`train-gpus-20261114T004447Z.json`](../results/serving/train-gpus-20261114T004447Z.json). The three setups ran in the same session, with 43 optimizer steps each: 5 warm-up steps, 35 timed steps, then 3 steps under `torch.profiler`.*

| Setup | What ran | Median step time | Samples/s | Speedup | Peak memory per GPU |
|---|---|---|---|---|---|
| One GPU | 2 rows x 16 accumulation steps on GPU 0 | 15.39 s | 1.92 | 1.00x | 6.99 GB |
| One process, two GPUs visible (how the saved runs trained) | 4 rows x 8 accumulation steps, all on GPU 0 | 14.24 s | 2.15 | 1.12x | 11.96 GB and 0 GB |
| DDP, two GPUs | 2 rows x 8 accumulation steps x 2 GPUs | 7.79 s | 3.77 | **1.96x** | 7.20 GB and 7.05 GB |

- **The `Trainer` did not use `DataParallel`.** With two GPUs visible to one process, it took 2 rows per device for 2 devices, 4 rows per pass, but ran the whole pass on GPU 0. The model it trained was the plain PEFT model, not a `DataParallel` wrapper, and PyTorch reported no memory used on GPU 1. The note in the plan above is wrong on this point.
- **So the saved QLoRA runs trained on one T4**, with 4 rows x 8 accumulation steps = 32 rows per step. Their peak memory, 12.1 GB, matches the 11.96 GB here, and the README's "one T4 GPU" is right. The 1.12x gain comes from the larger pass on one GPU, not from the second GPU.
- **The logged loss is doubled in that setup.** At the first steps, both setups see the same rows with the same weights, and the logged loss is twice the one-GPU loss: 0.5463 against 0.2731 at step 1, and 0.7780 against 0.3890 at step 2. The saved runs used the same setup and the same `transformers` version, so their logged losses are most likely doubled too. The scores in the README come from the saved adapters, measured directly, so they do not depend on the logged loss.
- **DDP** trained 1.96x as fast as one GPU, a scaling efficiency of 98%. Over the last 10 steps, the mean loss was 0.2427 on both.
- **NCCL time** in the 3 profiled steps was 0.4% of step time on GPU 0 and 22.9% on GPU 1. An NCCL kernel also counts the time it waits for the other GPU, so the larger share most likely shows waiting rather than data transfer.
- Training groups rows of similar length, so step time falls during a run. DDP sees the rows in a different order from one GPU, so part of its speedup may come from different rows.

**Answer: how much faster is training on two GPUs at the saved runs' batch size?** With 32 rows per step, DDP on two T4s trained 1.96x as fast as one T4. Running one process with both GPUs visible gave only 1.12x, because the second GPU was never used.

## The project's API against vLLM

*Run `compare-20261114T004434Z`, saved in [`compare-20261114T004434Z.json`](../results/serving/compare-20261114T004434Z.json), with rows for every request in [`compare-20261114T004434Z/`](../results/serving/compare-20261114T004434Z/). The API and vLLM ran in the same session on the same T4, one after the other.*

The first try, in `perf-20261113T062801Z`, failed to start: the Kaggle image had an older `sqlglot`, which lacks the `Attach` expression that the SQL check imports. The `compare` notebook installs `sqlglot==30.23.0`, the version used for training.

Conditions: the same client, prompts, output cap and levels as the load test. The API runs the rank-16 adapter merged into float16 weights, as it loads it, one request at a time. Merged weights are faster than the adapter (see the multi-adapter results), so this favors the API a little. vLLM runs the adapter as LoRA, with a new server for each level: the "fresh" case of the prefix cache test below. Both gave 28.2 output tokens per answer on average, and no request failed.

| Requests at once | API: tokens/s | API: p50 / p95 (ms) | vLLM: tokens/s | vLLM: p50 / p95 (ms) | vLLM / API |
|---|---|---|---|---|---|
| 1 | 26.0 | 774 / 2,487 | 25.9 | 812 / 2,528 | 1.0x |
| 2 | 26.1 | 1,915 / 4,321 | 49.0 | 856 / 2,584 | 1.9x |
| 4 | 26.1 | 3,991 / 7,761 | 90.0 | 894 / 2,708 | 3.4x |
| 8 | 26.3 | 8,255 / 13,946 | 154.2 | 1,004 / 2,990 | 5.9x |
| 16 | 26.2 | 16,626 / 22,453 | 237.4 | 1,205 / 3,792 | 9.1x |
| 32 | 25.9 | 32,103 / 41,947 | 332.9 | 1,718 / 5,006 | 12.9x |
| 64 | 26.1 | 57,790 / 82,600 | 418.2 | 2,698 / 6,736 | **16.0x** |

- **The API does one request at a time.** Its output stays at about 26 tokens per second at every level, and extra requests wait in line. At 64 requests at once, the median request took 57.8 s, and p95 was 82.6 s.
- **vLLM puts the requests into one batch.** At 1 request, both run at the same speed. At 64, vLLM gave 16.0x the output of the API, with a p95 of 6.7 s. With its prefix cache off, it still gave 6.3x (164.4 tokens/s).
- The API started in 60 s and used 3,255 MiB of GPU memory. vLLM reserves most of the GPU at start (13,611 MiB) and took 90 to 155 s to start.

**Answer: vLLM or the project's API?** For one user at a time, they are the same speed on a T4. Under load, the API is saturated from the first request, while vLLM gave 16x its output at 64 requests at once.

## Prefix cache plan

*Written before the run.*

Every prompt starts with the same 46-token instruction, then the schema of its database, and the question comes last. So two prompts for the same database differ only at the end. vLLM stores the keys and values of each prompt in blocks of 16 tokens, and a later prompt can reuse every full block that it shares from the start.

**Expected hit rate, from the prompts alone.** `scripts/prefix_share.py` reads the same 200 prompts and 8 warm-up prompts, in the same order, with the same tokenizer:

| Case | Share of prompt tokens that can come from the cache |
|---|---|
| A new server: a prompt reuses only what earlier prompts share with it | 87.0% |
| Every prompt sent before, as in the load test above | 97.1% |

These assume one request at a time. With many requests at once, two prompts for the same database can start together, before either is cached, so the measured rate may be lower. The server log of the load test already fits these numbers: about 85% during the first level, and about 97% by the end.

**Setup**

| Setting | Value |
|---|---|
| Notebook | `compare`, after the project's API, in the same session on one T4 |
| Server | The same settings as the load test above, with both adapters loaded. Requests go to `sql-r16`. |
| Prompts, output cap, levels | The same as the load test above: 200 prompts, 256 tokens, 1 to 64 requests at once |
| Warm-up | The same 8 warm-up requests before each level. The prefix cache counters in `/metrics` are read after the warm-up and again after the level. |

| Case | How it runs |
|---|---|
| Repeated | One server for all levels, as in the load test above |
| Fresh | A new server for each level, so each level starts with only the warm-up prompts in the cache |
| Off | A new server for each level, started with `--no-enable-prefix-caching` |

**Measured:** the same numbers as the load test, plus the hit rate of each level.

**How the results will be read**

- **Repeated** against the load test above: the same method in a new session, which shows how much the numbers move between sessions.
- **Fresh** against repeated: how much of the speed above came from sending the same prompts again.
- **Off** against fresh: what the cache gives when prompts share only the instruction and the schema, as with real users.
- **The project's API** is compared with the fresh case, the normal way to run vLLM, and with the off case.

## Prefix cache results

*Same run, `compare-20261114T004434Z`, same T4. 15 vLLM servers: one for the repeated case, and a new one for each level in the fresh and off cases. The server logs show `enable_prefix_caching=True` for the repeated and fresh servers, and `False` for all 7 off servers.*

**Hit rate.** Each level sends 60,321 prompt tokens. In the fresh case, 52,480 of them came from the cache at every level, 87.0%. That is the same count, to the token, as the estimate written before the run. The estimate assumed one request at a time, and 64 at once did not change the count. The repeated case had 87.0% at its first level and 97.1% at every later level, again as estimated.

| Requests at once | Repeated: tokens/s | Fresh: tokens/s | Off: tokens/s | Fresh: TTFT p50 (ms) | Off: TTFT p50 (ms) | Fresh: TPOT p50 (ms) | Off: TPOT p50 (ms) | Fresh / off |
|---|---|---|---|---|---|---|---|---|
| 1 | 25.9 | 25.9 | 24.0 | 86.6 | 146.2 | 36.5 | 36.5 | 1.08x |
| 2 | 50.2 | 49.0 | 42.4 | 122.1 | 204.9 | 37.2 | 39.1 | 1.16x |
| 4 | 94.0 | 90.0 | 69.8 | 132.0 | 214.6 | 38.9 | 46.3 | 1.29x |
| 8 | 167.8 | 154.2 | 103.2 | 142.2 | 266.8 | 43.0 | 62.6 | 1.49x |
| 16 | 275.5 | 237.4 | 132.8 | 172.6 | 384.9 | 51.5 | 95.4 | 1.79x |
| 32 | 400.0 | 332.9 | 153.4 | 227.3 | 707.3 | 67.8 | 171.1 | 2.17x |
| 64 | 506.3 | 418.2 | 164.4 | 324.8 | 1,331.4 | 91.0 | 313.4 | **2.54x** |

- **Repeated against the first load test.** In this new session, the repeated case came within 1.2% of `perf-20261113T062801Z` at every level.
- **Fresh against repeated.** At 1 request, they are the same. At 64, repeated gave 1.21x the output of fresh (506.3 against 418.2 tokens/s). So the first load test's numbers at high load are too high for real traffic, and the fresh numbers are the ones to use.
- **Off against fresh.** The cache helps more as load grows: 1.08x the output at 1 request, 2.54x at 64. Without it, the GPU computes all 60,321 prompt tokens of a level. With it, the GPU computes only 7,841. At 64 requests, these prompt tokens share each step with the decoding of the other requests. So without the cache, the time per output token rose to 313.4 ms, against 91.0 ms with it, and up to 51 requests waited in vLLM's queue, against 6.
- **Why it matters here.** A Spider prompt is mostly the schema. Each level has 60,321 prompt tokens and only about 5,640 output tokens. A real text-to-SQL service also gets many questions about the same databases.

**Answer: how much does the prefix cache give?** With a new server and real Spider prompts, 87% of prompt tokens came from the cache. That gave 1.08x the output at 1 request and 2.54x at 64 requests at once.

## Not done

The optional CPU package (the merged adapter converted to GGUF and run with llama.cpp) was not built.

## Running the tests

The README's [Getting Started](../README.md#7-run-the-serving-tests-optional) shows how to build the Kaggle bundle. It has one notebook folder per test in `kaggle/bundle/serving/kernels/`:

| Notebook | What it does | GPUs |
|---|---|---|
| `serve-check` | Starts vLLM with both adapters and checks `/health`, `/v1/models`, and `/metrics` | 1 |
| `gate` | Answers the 200 test questions, to compare with the saved run | 1 |
| `perf` | Load test, two-adapter tests, and memory speed test | 1 |
| `compare` | The same load test on the project's own API, then vLLM with the prefix cache on and off | 1 |
| `multi-gpu` | Training speed with DDP, then one server split across two GPUs against two servers | 2 |
| `train-gpus` | Training speed on one GPU and on two, at 32 rows per step | 2 |

Upload them with the Kaggle CLI, and download each notebook's output. Then score a `gate` run with `scripts/serving_gate.py`, and copy any run into `results/serving/` with `scripts/collect_serving.py`.
