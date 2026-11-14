<div align="center">

# text2sql

**Ask questions about a database in plain English. Get SQL written by a small fine-tuned model, checked for safety before it runs, and scored with the official Spider evaluator.**

[![CI](https://github.com/khoahonguyen0210/text2sql/actions/workflows/ci.yml/badge.svg)](https://github.com/khoahonguyen0210/text2sql/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-FFD21E?logo=huggingface&logoColor=black)
![PEFT](https://img.shields.io/badge/PEFT_QLoRA-FFD21E?logo=huggingface&logoColor=black)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![vLLM](https://img.shields.io/badge/vLLM-30A2FF)
![SQLite](https://img.shields.io/badge/SQLite-003B57?logo=sqlite&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-4169E1?logo=postgresql&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![MCP](https://img.shields.io/badge/MCP_tool-000000)
![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?logo=javascript&logoColor=black)
![Kaggle](https://img.shields.io/badge/Kaggle_T4_GPU-20BEFF?logo=kaggle&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-0A9EDC?logo=pytest&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/CI-GitHub_Actions-2088FF?logo=githubactions&logoColor=white)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

![Text-to-SQL demo page](docs/images/demo.png)

</div>

```text
"Which region is the city Kabul located in?"
"How many models does each car maker produce? List maker full name, id and the number."
"Find the states where both owners and professionals live."
```

## Overview

Most data lives in databases, and getting answers out of a database means writing SQL. Many people who have questions about data cannot write it, and the large AI models that can are expensive to run.

text2sql fine-tunes a small open model, [Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct), to write SQL from a question and a database schema. Training uses QLoRA, so a full run fits on one free Kaggle GPU. Every score comes from the official Spider evaluator, and every run saves the settings, data hashes, and predictions behind it, so each number can be checked again.

The project uses [Spider 1.0](https://yale-lily.github.io/spider), a public benchmark of questions and SQL across 166 databases on topics such as concerts, flights, and pets. The model is trained on 146 of these databases and tested on 20 others that it never saw.

The fine-tuned model is also served with vLLM on free Kaggle T4 GPUs. The project measures how fast it answers many requests at once, why batching helps, how much it saves to reuse the schema part of each prompt, and what it costs to serve two adapters on one GPU.

## Key Features

- **Ask in plain English** — Pick a database, type a question, and get SQL back with a safety check. One window on the demo page holds the question, the SQL, and the rows it returns. Until you use it, the window plays a real example from the fine-tuned model.
- **Fair comparison** — The base model and the fine-tuned model use the same prompt, the same schema text, and the same decoding. Only the weights change.
- **Official scoring** — Scores come from the official Spider evaluator, pinned to one commit. Before any model is scored, the gold SQL itself is scored and must get 100%.
- **A stricter second score** — Each query is also run on many extra copies of each database, which catches queries that are right only by chance.
- **Low-cost training** — The base model is loaded in 4-bit, and only a small adapter is trained, so a full run takes about 2 hours on one T4 GPU.
- **Traceable runs** — Every run saves a manifest with the model revision, prompt hash, data hashes, settings, hardware, and timings.
- **Error analysis** — Wrong answers are labeled by error type, such as a wrong column or a wrong table, and two runs are compared question by question.
- **Safe SQL only** — The API accepts exactly one read-only `SELECT`, opens databases in read-only mode, and stops slow queries.
- **A tool for AI agents** — An MCP tool, `generate_sql`, lets an AI agent ask for SQL. It returns the SQL and its safety check but never runs it, so the agent has to read the SQL first.
- **Safe SQL on PostgreSQL too** — A second check, built on PostgreSQL's own parser, allows only plain `SELECT` statements. It was tested against PostgreSQL itself on 11,312 queries.
- **Serving many requests at once** — vLLM serves the fine-tuned adapter on one free T4 GPU. It first had to give the same answers as the saved run. Then a load test measured its speed from 1 to 64 requests at once. At 64, it gave 16 times the output of the project's own API.

## How It Works

```mermaid
flowchart LR
    S[Spider training data] --> B[Clean the data<br/>and check for leaks]
    B --> T[QLoRA training<br/>on a Kaggle T4]
    T --> A[LoRA adapter]
    A --> G[Write SQL for<br/>1,034 dev questions]
    G --> E[Official evaluator] --> R[Scores + evidence]
    A --> API[API and demo page]
    A --> V[vLLM on a<br/>Kaggle T4]
```

1. **The data is cleaned.** Exact duplicates are removed, and any training example that also appears in the dev set is dropped. Training and testing use different databases.
2. **A small adapter is trained.** The base model is loaded in 4-bit, and a LoRA adapter learns from the question, the schema written as `CREATE TABLE` statements, and the gold SQL.
3. **The model writes SQL.** For each of the 1,034 dev questions, the model writes one query with greedy decoding. If a run stops, it continues where it left off.
4. **The answers are scored.** The official evaluator runs each query and compares its rows with the rows of the gold query. Scoring runs on a CPU, so no GPU is needed.
5. **The errors are studied.** Each wrong answer gets an error label, and the base and fine-tuned runs are compared question by question.

The API uses the same prompt as the evaluation. You pick a database and ask a question, the model writes the SQL, and the SQL is checked before it can run on a read-only copy of the database. AI agents can use the same model through the MCP tool, which only writes SQL. For many requests at once, vLLM serves the same adapter on a GPU.

## Results

<div align="center">

![Measured results](docs/images/results.png)

</div>

The model is scored on the Spider 1.0 dev set: 1,034 questions on 20 databases that it never saw in training. Execution accuracy (EX) checks that a query returns the same rows as the gold query. Test-suite accuracy (TS) runs the same check on many extra copies of each database, so it is stricter. Exact match (EM) checks that the query has the same parts as the gold query.

| Run | Execution (EX) | Test-suite (TS) | Exact match (EM) |
|---|---|---|---|
| Base model, no fine-tuning | 64.2% (664) | 55.1% (570) | 41.7% (431) |
| Base model, no foreign keys in the schema | 63.0% (651) | 54.0% (558) | 39.9% (413) |
| **Fine-tuned, rank 16** | **74.8% (773)** | **68.8% (711)** | **68.0% (703)** |
| Fine-tuned, rank 8 | 74.6% (771) | 69.0% (713) | 68.0% (703) |

| Other results | Value |
|---|---|
| Improvement from fine-tuning | **+10.6** EX points and **+13.7** TS points |
| Questions changed by fine-tuning | **160** fixed, **51** broken |
| Hardest questions (166 "extra hard") | **72** right before, **91** after |
| Rank 8 against rank 16 | Within **2** questions, with half the trained weights (9.2 M vs 18.5 M) |
| Leaving foreign keys out of the schema | **1.3** EX points lower for the base model |
| Training | **2.1 hours** on one T4 GPU, at most **12.1 GB** of GPU memory |
| Scoring check | Gold SQL scored **100%**, and every result matched the official tool |
| API on a laptop CPU | **22.7 s** median and **57.2 s** p95 per request, **0** of 100 failed |
| vLLM against the project's API | **16 times** the output at 64 requests at once on a T4 (418 vs 26 tokens/s) |
| Prefix cache | **87%** of prompt tokens reused, **2.5 times** the output at 64 requests at once |
| PostgreSQL safety check | **11,312** queries tested, **0** writes and **0** unlisted functions allowed |

These are dev scores, because the Spider test set is not public. Each setting was trained once, so small differences, such as rank 8 against rank 16, are not meaningful. The final checkpoint was always used, a rule set before training, so the dev set never chose a model. All predictions, scores, and manifests are in [`results/`](results/).

## Error Analysis

Fine-tuning helped at every difficulty level:

| Difficulty | Questions | Base model right | Fine-tuned right |
|---|---|---|---|
| Easy | 248 | 206 | **225** |
| Medium | 446 | 300 | **348** |
| Hard | 174 | 86 | **109** |
| Extra hard | 166 | 72 | **91** |

Most of the gain came from choosing the right columns and tables. Each wrong answer (by EX) gets one main error label:

| Main error | Base model | Fine-tuned |
|---|---|---|
| Wrong or missing column | 158 | **90** |
| Wrong table | 69 | **55** |
| Wrong filter value | 37 | **27** |
| `UNION`, `INTERSECT`, or `EXCEPT` | 34 | **17** |
| Grouping or aggregation | 25 | 30 |
| Nested query | 22 | 25 |
| Other | 25 | **17** |
| **Total wrong** | **370** | **261** |

Grouping and nested queries got slightly worse. The labels come from simple rules, so they are a guide, not an exact count. A sample of 50 wrong answers is in [`review.csv`](results/error_analysis/review.csv) for checking the labels by hand. The full summary is in [`summary.json`](results/error_analysis/summary.json).

## Serving

The fine-tuned model is also served with [vLLM](https://github.com/vllm-project/vllm), which puts many requests into one batch. Every run used free Kaggle T4 GPUs (16 GB), vLLM 0.32.0, float16 weights, and the rank-16 adapter. The full record, with the plan written before each run, is in [`docs/serving.md`](docs/serving.md). These checks use dev questions, but they are not part of the scores above.

**The same answers first.** Before any speed test, vLLM answered 200 dev questions, and its SQL was compared with the saved run. The first try failed: vLLM took a repetition penalty of 1.1 from the model's settings file, and the penalty changed table and column names. With vLLM's own defaults, 198 of the 200 answers were the same SQL, and EX was the same, 73.5%.

**Load test.** Each level sent the same 200 dev prompts. Each worker sent its next request as soon as the last one returned, and answers were capped at 256 tokens. vLLM and the project's own API (FastAPI and Transformers) ran in the same session on the same T4, and vLLM started a new server for each level.

| Requests at once | vLLM: output tokens/s | vLLM: p95 | Project's API: output tokens/s | Project's API: p95 |
|---|---|---|---|---|
| 1 | 25.9 | 2.5 s | 26.0 | 2.5 s |
| 8 | 154.2 | 3.0 s | 26.3 | 13.9 s |
| 64 | **418.2** | **6.7 s** | 26.1 | 82.6 s |

The API answers one request at a time, so its output stays at 26 tokens/s, and the other requests wait in line. vLLM puts them into one batch: at 64 requests at once, it gave 16 times the output of the API. No request failed.

**Why batching helps.** Each new token needs one full read of the 3.09 GB of weights. The T4 copied memory at 241 GB/s in a test, so one request at a time can reach at most 78 tokens/s. It reached 27.2 tokens/s, 35% of that limit. A batch shares each read of the weights among all its requests, which is how 64 requests reached 418 tokens/s.

**The prefix cache.** Every prompt starts with the same instructions and the schema of its database, and the question comes last. vLLM keeps the computed start of each prompt and reuses it for later prompts that start the same way. On a new server, 87% of the prompt tokens came from this cache, exactly as estimated from the prompts before the run. At 64 requests at once, turning the cache off cut the output from 418.2 to 164.4 tokens/s, because the GPU then computed every prompt token again.

An earlier load test sent the same prompts to one server at every level, so later levels reused whole prompts. It reported 500.3 tokens/s at 64 requests, 21% more than a new server gives. The tables below come from that earlier test, so their numbers can be compared with each other, but not with the table above.

**Two adapters on one GPU** (64 requests at once, earlier load test):

| Setup | Output tokens/s |
|---|---|
| Rank-16 adapter merged into the weights | 841.3 |
| Rank-16 adapter alone | 500.3 |
| Rank-8 and rank-16 adapters, mixed, on one server | 373.4 |
| The same mixed requests, one server for each adapter | 222.3 |

The adapter costs speed: the merged weights gave 1.68 times the output. Still, one shared server for both adapters gave 1.68 times the output of two servers. Memory was not the reason: at 64 requests, the shared server used only 3% of its memory for requests, so each smaller server still had plenty. Part of the gap comes from the cache, because only the shared server had seen the prompts before. The rest was not measured.

**Two GPUs** (two T4s in one Kaggle session, output tokens/s, earlier load test):

| Setup | 1 request | 64 requests |
|---|---|---|
| One GPU | 25.8 | 500.3 |
| One server split across both GPUs (tensor parallel) | **36.0** | **639.5** |
| Two servers, one on each GPU | 26.0 | 616.2 |

Training also ran on both GPUs with PyTorch DDP. At the saved runs' 32 rows per step, it was 1.96 times as fast as one GPU, a scaling efficiency of 98%. The saved runs had two GPUs in their session but used only one: with one process, the trainer ran every row on the first GPU.

## Technology Stack

| Component | Technology | Purpose |
|---|---|---|
| Model | Qwen2.5-Coder-1.5B-Instruct, PyTorch, Transformers | Writes SQL from a question and a schema |
| Fine-tuning | PEFT (LoRA), bitsandbytes (4-bit), Kaggle T4 GPU | Trains a small adapter at low cost |
| Evaluation | Official Spider evaluator, test-suite databases, NLTK | Computes EX, TS, and EM |
| SQL safety | sqlglot, pglast, SQLite (read-only), PostgreSQL 18 in Docker | Allows only one read-only `SELECT` |
| API and demo | FastAPI, Pydantic, Uvicorn, HTML, CSS, JavaScript | Serves the model and the demo page |
| Serving | vLLM, PyTorch DDP, httpx, Kaggle T4 GPUs | Serves many requests at once and measures speed |
| Agent tool | MCP Python SDK | Lets AI agents ask for SQL without running it |
| Quality | GitHub Actions, pytest, Ruff, uv | Tests and linting on every push |

## Data

| Source | What it provides |
|---|---|
| [Spider 1.0](https://yale-lily.github.io/spider) | 8,659 training questions and 1,034 dev questions with gold SQL, across 166 databases |
| [Test-suite databases](https://github.com/taoyds/test-suite-sql-eval) | 695 extra database files for the 20 dev databases, filled with different data |
| [Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct) | The base model, pinned to one revision |

A request names a database and asks a question:

```json
{ "question": "Which region is the city Kabul located in?", "db_id": "world_1" }
```

The answer has the SQL, its safety check, and how long it took (part of a real response):

```json
{
  "db_id": "world_1",
  "sql": "SELECT DISTINCT T1.Region FROM country AS T1 JOIN city AS T2 ON T1.Code = T2.CountryCode WHERE T2.Name = \"Kabul\"",
  "status": "ok",
  "safety": { "ok": true, "reason": "" },
  "latency_ms": 32519.9,
  "prompt_tokens": 243,
  "completion_tokens": 35
}
```

### How the training data is built

| Step | Examples |
|---|---|
| Loaded from Spider | 8,659 |
| Exact duplicates removed | 42 |
| Removed because the same question and SQL are in the dev set | 2 |
| Final training set | 8,615 |
| Left out because they are longer than 1,536 tokens | 82 |
| Used in training | **8,533** |

The leak check also counted 10 training queries and 7 training questions that match a dev query or a dev question. Training and dev use different databases, so a short query such as `SELECT count(*) FROM employee` asks about different data, and these rows were kept. Only the 2 rows where both the question and the SQL match were removed. The full record, with hashes and counts for each step, is in [`data_manifest.json`](results/data_manifest.json).

## SQL Safety

SQL from the model or from a user must pass every check before it runs:

- **One read-only query** — The SQL must parse as exactly one `SELECT`, or a `UNION`, `INTERSECT`, or `EXCEPT` of them. Everything else is rejected.
- **Blocked twice** — Writes, `PRAGMA`, `ATTACH`, and file functions are blocked by the parser check, and again by an SQLite authorizer.
- **Read-only databases** — Database files open in read-only mode, and tests confirm that no file changes after scoring or after a blocked query.
- **Time and size limits** — Queries stop after 5 seconds and return at most 100 rows. Requests are limited in size and rate.
- **Nothing runs by itself** — Writing SQL and running SQL are two separate requests, so you can read the SQL before it runs.

### PostgreSQL

The project also has a safety check for PostgreSQL, built on [pglast](https://github.com/lelit/pglast), which uses PostgreSQL's own parser. It lists what is allowed and rejects everything else:

- **Only plain `SELECT`** — Joins, subqueries, `GROUP BY`, `ORDER BY`, `LIMIT`, `CASE`, and `WITH` without `RECURSIVE`. No `SELECT INTO` and no `FOR UPDATE`.
- **Only listed functions** — 35 common functions, such as `count`, `avg`, `lower`, and `round`.
- **Only this database's tables** — No other schemas and no system tables.
- **Checked again by PostgreSQL** — The query runs in a read-only transaction, as a role that can only read, through a cursor that accepts one query and never a write. It stops after 5 seconds and returns at most 100 rows.

The check was tested against PostgreSQL 18 itself. A test database in Docker holds empty copies of all 166 Spider databases. Every query goes to the check and to PostgreSQL, which runs it in a read-only transaction and reports, through `EXPLAIN`, which functions the query calls.

| Queries | Count | What happened |
|---|---|---|
| Spider gold SQL, translated to PostgreSQL | 5,280 | 4,608 ran and were allowed. None that ran was rejected. |
| SQL from the four saved model runs | 1,547 | 996 ran and were allowed. None that ran was rejected. |
| Gold SQL with other spacing, case, and comments | 1,000 | 877 ran and were allowed. None that ran was rejected. |
| Common statements, such as `INSERT`, `COPY`, and `SET`, on sampled tables | 1,120 | All 460 writes were rejected. |
| Every built-in PostgreSQL function, called once | 2,365 | Only calls to listed functions were allowed. |

The other Spider queries failed in PostgreSQL for reasons that have nothing to do with safety, mostly because SQLite is less strict about `GROUP BY` and types. The full summary is in [`project.json`](results/guardfuzz/project.json).

## Checking the Scores

The saved predictions can be scored again on any computer, without a GPU. This takes about 3 minutes on a laptop CPU:

```bash
uv run python scripts/score.py results/runs/qlora-r16 --out artifacts/rescore/qlora-r16
```

Add `--db-set testsuite` for the TS score. A rescore of the saved fine-tuned run gave the same 773 of 1,034, with the same result for every question.

## Getting Started

### Prerequisites

- Python 3.12, [uv](https://docs.astral.sh/uv/), and Git
- About 10 GB of free disk space for the packages, the data, the test-suite databases, and the model
- About 8 GB of memory to run the model on a CPU
- A free [Kaggle](https://www.kaggle.com/) account, only if you want to train or serve the model on a GPU
- [Docker](https://www.docker.com/), only if you want to test the PostgreSQL check

### 1. Clone the repository

```bash
git clone https://github.com/khoahonguyen0210/text2sql.git
cd text2sql
```

### 2. Install the packages

```bash
uv sync --extra model --extra serve --extra dev --extra postgres --extra mcp
uv run python scripts/fetch_evaluator.py
```

The second command downloads the official Spider evaluator at a pinned commit.

### 3. Download the data

Spider and the test-suite databases must be downloaded by hand, because Google Drive blocks scripted downloads. Get both files from the links in [`scripts/prepare_spider.py`](scripts/prepare_spider.py), and save them in `data/raw/` as `spider_data.zip` and `testsuitedatabases.zip`. Then run:

```bash
uv run python scripts/prepare_spider.py
uv run python scripts/build_data.py
```

### 4. Start the API

```bash
uv run python -m text2sql.serving --base
```

Open http://127.0.0.1:8000. Click the window to stop the example, then type a question, press **Write SQL**, check the SQL, and press **Run query**. You can also edit the SQL, or type your own, before you run it. The first start downloads about 3 GB of model weights from Hugging Face. `--base` serves the model without the adapter, because the adapter weights are not stored in this repository. To serve the fine-tuned model, train the adapter (step 5) and put it in `artifacts/runs/qlora-r16/adapter/`.

### 5. Train the model (optional)

You need a Kaggle API token in `~/.kaggle/kaggle.json`.

```bash
uv run python scripts/kaggle_bundle.py --user <your-kaggle-name>
```

This packs the code and data into a private Kaggle dataset, with one notebook folder per run, in `kaggle/bundle/`. Upload them with the Kaggle CLI, run the `qlora` notebook (about 2 hours), and download its output. Then score the run with `scripts/score.py`, and collect it into `results/` with `scripts/collect_results.py`.

### 6. Test the PostgreSQL check (optional)

```bash
uv run python scripts/pgfuzz_db.py up
uv run python scripts/guard_fuzz.py
uv run python scripts/pgfuzz_db.py down
```

`up` starts PostgreSQL 18 in Docker, reachable only from `127.0.0.1`, with new random passwords and empty copies of the 166 Spider databases. The test takes about 5 minutes and saves its summary in `results/guardfuzz/project.json`. `down` deletes the container and its data.

### 7. Run the serving tests (optional)

These need the trained adapters in `artifacts/runs/` and a Kaggle API token.

```bash
uv run python scripts/serving_prompts.py
uv run python scripts/kaggle_bundle.py --user <your-kaggle-name> --serving
```

The first command writes the 1,034 dev prompts with the same template as the saved runs. The second packs the adapters, prompts, and code into a private Kaggle dataset, with one notebook folder per test in `kaggle/bundle/serving/kernels/`:

| Notebook | What it does | GPUs |
|---|---|---|
| `serve-check` | Starts vLLM with both adapters and checks `/health`, `/v1/models`, and `/metrics` | 1 |
| `gate` | Answers the 200 subset questions, to compare with the saved run | 1 |
| `perf` | Load test, multi-adapter tests, and bandwidth test | 1 |
| `compare` | The same load test on the project's own API, then vLLM with the prefix cache on and off | 1 |
| `multi-gpu` | DDP training speed, then tensor parallel against two servers | 2 |
| `train-gpus` | Training speed on one GPU, DataParallel, and DDP, at 32 rows per step | 2 |

Upload them with the Kaggle CLI, and download each notebook's output. Then score a `gate` run with `scripts/serving_gate.py`, and copy any run into `results/serving/` with `scripts/collect_serving.py`.

## Testing

```bash
uv run ruff check src tests scripts kaggle
uv run pytest -q
uv run python scripts/check_harness.py
uv run python scripts/bench_api.py
```

There are 187 tests. They use small built-in databases, so they need no Spider data and no model. The scoring tests need the evaluator from step 2, and 6 tests of the PostgreSQL query runner run only while the test database from step 6 is up. CI runs Ruff and every test on each push. The scoring check (`check_harness.py`) takes about 25 minutes, and the latency test (`bench_api.py`) needs the trained adapter.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Demo page: pick a database, ask a question, and run the SQL in one window |
| GET | `/health`, `/ready` | Health checks |
| GET | `/v1/databases` | List the 20 dev databases and their tables |
| POST | `/v1/generate-sql` | Write SQL for a question and check it |
| POST | `/v1/run-sql` | Run one read-only `SELECT` and return up to 100 rows |

Full details are at http://127.0.0.1:8000/docs while the API is running.

## MCP Tool

The model is also available to AI agents through the [Model Context Protocol](https://modelcontextprotocol.io/) (MCP). The server has one tool:

| Tool | Input | Output |
|---|---|---|
| `generate_sql` | A question (1 to 500 characters) and the name of one of the 20 dev databases | The SQL, its safety check, the model details, and `"executed": false` |

The tool never runs SQL. It does not import any code that opens a database, and a test checks this. Unknown database names and questions that are too long are rejected before the model loads. To use it, add the server to your MCP client's settings:

```json
{
  "mcpServers": {
    "text2sql": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/text2sql", "python", "-m", "text2sql.serving.mcp_tool"]
    }
  }
}
```

Add `"--base"` to the end of `args` to use the base model. The model loads on the first call, which takes about 40 seconds on a CPU.

`scripts/mcp_demo.py` is a small example agent. It starts the tool, asks two questions, reads each SQL, and runs it itself on a read-only copy of the database. Its record is in [`mcp_demo.json`](results/mcp_demo.json): the tool returned `"executed": false` both times, and the agent's read-only runs returned 6 singers and 10 countries.

## Configuration

Each run reads one settings file, and its manifest records which file it used.

| File | Purpose |
|---|---|
| `configs/base.toml` | The base model with no fine-tuning |
| `configs/base_nofk.toml` | The base model with no foreign keys in the schema |
| `configs/qlora.toml` | QLoRA training with rank 16 |
| `configs/qlora_r8.toml` | QLoRA training with rank 8 |
| `configs/serve.toml` | API settings: model, adapter path, databases, and limits |
| `configs/serve_gpu.toml` | API settings for the GPU load test: float16, and a rate limit high enough for the test |
| `configs/pgfuzz.toml` | PostgreSQL test database: image, port, roles, and limits |

## Project Structure

```text
src/text2sql/data/        Spider loading, schema text, and training data
src/text2sql/models/      Prompt, model loading, training, and generation
src/text2sql/evaluation/  Official evaluator wrapper, SQL extraction, and error labels
src/text2sql/serving/     FastAPI app, demo page, MCP tool, and load-test client
src/text2sql/pgfuzz/      PostgreSQL test database and test queries
scripts/                  Data, training, generation, scoring, and analysis steps
configs/                  Settings for each run and for the API
kaggle/                   Kaggle notebook entry points for training and serving
results/                  Scores, predictions, manifests, error analysis, and serving runs
tests/                    Unit and API tests
docs/                     Serving record and README images
```

## Limitations

- Scores are for the Spider dev set only, with one training run per setting. Other databases and question styles may score lower.
- The model only sees the schema, not the data, so it can guess wrong filter values.
- The API serves one request at a time, so more requests only make it wait longer, even on a GPU. It is slow on a CPU. Its CPU latency was measured on one laptop (Intel i7-1260P, plugged in, Windows power mode "Best performance").
- The vLLM numbers come from short sessions on free Kaggle GPUs, with one run per setup. They are not from a server that stays up.
- The adapter weights are not stored here, so the fine-tuned model must be trained again to serve it.
- The PostgreSQL check was tested on empty tables with one PostgreSQL version (18.6). The API and demo page still use SQLite.

## Security

The API has no user login, so it listens only on `127.0.0.1`. Keep it off the public internet. It collects no personal data, and questions and query results never leave your computer. Its only download is the model weights from Hugging Face, the first time it starts. Kaggle runs use a private dataset and private notebooks, and no keys are stored in this repository. In those notebooks, vLLM listens only on `127.0.0.1`, and the adapters are loaded when it starts, never while it runs. The MCP tool talks only to the program that starts it, through standard input and output, and it never runs SQL. The PostgreSQL test database listens only on `127.0.0.1` and uses new random passwords each time. They are saved in `artifacts/`, which is not stored in Git.

## Author

This is a personal project, built end to end by one person. Issues and suggestions are welcome.

| Name | Role | GitHub |
|---|---|---|
| Khoa Ho Nguyen | Author and maintainer | [@khoahonguyen0210](https://github.com/khoahonguyen0210) |

## License

MIT. See [`LICENSE`](LICENSE).

[`results/`](results/) contains questions and SQL from the Spider dev set, which is shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The base model, Qwen2.5-Coder-1.5B-Instruct, is shared under Apache 2.0.
