<div align="center">

# text2sql

**Ask a question about a database in plain English and get SQL back. A small open model, fine-tuned with QLoRA, writes the query, the official Spider evaluator scores it, and vLLM serves it to many users at once on one free GPU. A safety check makes sure every query can only read data.**

[![CI](https://github.com/khoahonguyen0210/text2sql/actions/workflows/ci.yml/badge.svg)](https://github.com/khoahonguyen0210/text2sql/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-76B900?logo=nvidia&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-FFD21E?logo=huggingface&logoColor=black)
![PEFT](https://img.shields.io/badge/PEFT_QLoRA-FFD21E?logo=huggingface&logoColor=black)
![vLLM](https://img.shields.io/badge/vLLM-30A2FF)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?logo=sqlite&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-4169E1?logo=postgresql&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![MCP](https://img.shields.io/badge/MCP-000000)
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

Most data lives in databases, and getting answers out of a database usually means writing SQL. Many people who have questions about data cannot write SQL, and the large AI models that can are expensive to run.

text2sql fine-tunes a small open model, [Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct), to write SQL from a question and a database schema. Training uses QLoRA, so a full run fits on one free Kaggle GPU. Every score comes from the official Spider evaluator, and every run saves its settings, data hashes, and predictions, so each number can be checked again.

The project uses [Spider 1.0](https://yale-lily.github.io/spider), a public benchmark of questions and SQL queries over 166 databases on topics such as concerts, flights, and pets. The model trains on 146 of these databases and is tested on the other 20, which it never sees during training.

The other half of the project is serving: how fast the model answers many requests at once, and why. On one free T4 GPU, vLLM gives 16 times the output of the project's own API with 64 requests at once. Reusing the part of each prompt that repeats gives 2.5 times more output, and training on two GPUs with PyTorch DDP is 1.96 times as fast as on one. Before any speed test, vLLM's answers are checked against the saved run, and the record says what was expected before each test ran.

## Key Features

- **Plain-English questions** — Pick a database, type a question, and get SQL back with a safety check. The demo page shows the question, the SQL, and the result rows in one window.
- **Fast serving** — vLLM serves the fine-tuned model on one free T4 GPU. With 64 requests at once, it gives 16 times the output of the project's own API, with a p95 of 6.7 s against 82.6 s.
- **Fair comparison** — The base model and the fine-tuned model get the same prompt, the same schema text, and the same decoding settings. Only the weights change.
- **Official scoring** — Scores come from the official Spider evaluator, pinned to one version, and the correct SQL must score 100% first. A stricter second score runs each query on many extra copies of each database, to catch queries that are right only by chance.
- **Low-cost training** — The base model loads in 4-bit, and only a small set of extra weights, a LoRA adapter, is trained. A full run takes about 2 hours on one T4 GPU.
- **Traceable runs** — Every run saves a manifest with the model version, prompt hash, data hashes, settings, hardware, and timings.
- **Error analysis** — Wrong answers are labeled by type, such as a wrong column or a wrong table, and two runs are compared question by question.
- **Read-only SQL** — Only one read-only `SELECT` is accepted. Databases open in read-only mode, and slow queries are stopped. A second version of the check works with PostgreSQL.
- **An agent that fixes its own errors** — A LangGraph agent reads the schema, writes the SQL, runs it, and uses the error message to fix a failed query, up to 3 times.
- **SQL for AI agents** — Through MCP, an AI agent can ask the model for SQL. It gets the SQL and the safety result back, but the query never runs, so the agent has to check it first.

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

1. **Clean the data.** Exact duplicates are removed, and any training example that also appears in the dev set, the questions used for testing, is dropped. Training and testing use different databases.
2. **Train an adapter.** The base model loads in 4-bit, and a LoRA adapter learns from each question, its database schema written as `CREATE TABLE` statements, and the correct SQL.
3. **Write SQL.** For each of the 1,034 dev questions, the model writes one query. If a run stops partway, it continues where it left off.
4. **Score the answers.** The official evaluator runs each query and compares its rows with the rows of the correct query. Scoring runs on a CPU, so no GPU is needed.
5. **Study the errors.** Each wrong answer gets an error label, and the base and fine-tuned runs are compared question by question.

The API uses the same prompt as the evaluation. You pick a database and ask a question, the model writes the SQL, and the SQL is checked before it can run on a read-only copy of the database. AI agents reach the same model through MCP, which only returns SQL. For heavy traffic, vLLM serves the same adapter on a GPU.

## Results

<div align="center">

![Measured results](docs/images/results.png)

</div>

The model is tested on the Spider 1.0 dev set: 1,034 questions about 20 databases it never saw during training.

- **Execution accuracy (EX)** checks that a query returns the same rows as the correct query.
- **Test-suite accuracy (TS)** runs the same check on many extra copies of each database, so it is stricter.
- **Exact match (EM)** checks that the query has the same parts as the correct query.

| Run | Execution (EX) | Test-suite (TS) | Exact match (EM) |
|---|---|---|---|
| Base model, no fine-tuning | 64.2% (664) | 55.1% (570) | 41.7% (431) |
| Base model, no foreign keys in the schema | 63.0% (651) | 54.0% (558) | 39.9% (413) |
| **Fine-tuned, rank 16** | **74.8% (773)** | **68.8% (711)** | **68.0% (703)** |
| Fine-tuned, rank 8 | 74.6% (771) | 69.0% (713) | 68.0% (703) |

| Other results | Value |
|---|---|
| Gain from fine-tuning | **+10.6** EX points and **+13.7** TS points |
| Questions changed by fine-tuning | **160** fixed, **51** broken |
| Hardest questions (166 "extra hard") | **72** right before, **91** after |
| Rank 8 against rank 16 | Within **2** questions, with half the trained weights (9.2 M vs 18.5 M) |
| Leaving foreign keys out of the schema | **1.3** EX points lower for the base model |
| Training | **2.1 hours** on one T4 GPU, at most **12.1 GB** of GPU memory |
| Scoring check | Correct SQL scored **100%**, and every result matched the official evaluator |
| API on a laptop CPU | **22.7 s** median and **57.2 s** p95 per request, **0** of 100 failed |
| vLLM against the project's API | **16 times** the output with 64 requests at once on a T4 (418 vs 26 tokens/s) |
| Reusing repeated prompt text | **87%** of prompt tokens reused, **2.5 times** the output with 64 requests at once |
| PostgreSQL safety check | **11,312** queries tested, **0** writes and **0** unlisted functions allowed |

These are dev-set scores, because the Spider test set is not public. Each setting was trained once, so small differences, such as rank 8 against rank 16, are not meaningful. The final checkpoint was always used, a rule set before training, so the dev set never picked the model. All predictions, scores, and manifests are in [`results/`](results/).

## The Agent

The agent is a small [LangGraph](https://github.com/langchain-ai/langgraph) loop around three read-only tools:

```mermaid
flowchart LR
    Q[Question] --> S[list_tables<br/>describe_schema]
    S --> W[Fine-tuned model<br/>writes the SQL]
    W --> R[run_readonly_query]
    R -->|rows| A[Answer]
    R -->|error, up to 3 times| F[Base model<br/>fixes the SQL]
    F --> R
```

The fine-tuned model only learned to write SQL, so the base model fixes the failed queries. One vLLM server holds both. When a column does not exist, the tool also says which table has it, or which names are close.

All three runs used the 1,034 dev questions, the same vLLM server, and one laptop GPU (RTX 5070, 8 GB):

| Version | Execution (EX) | Test-suite (TS) |
|---|---|---|
| One try, no fixing | 75.0% (775) | 69.0% (713) |
| **Agent** | **76.7% (793)** | **70.3% (727)** |
| Agent, base model picks the tables | 75.0% (776) | 69.3% (717) |

- **Fixing errors helps.** The first query failed on 88 questions. After fixing, 41 ran and 19 were right. Between the two runs, 19 questions became right and 1 became wrong.
- **The limit is wrong answers that still run.** The agent only reacts to errors, and most wrong queries return rows without one.
- **Picking tables does not help.** In the last version, the base model chooses every tool call. It made the right call 97.7% of the time (3,062 of 3,134) and described every table the correct query needs for 97.0% of the questions. It still lost what fixing had gained, so the agent reads every table by default. `--pick-tables` turns this version on.

A call counts as right if it comes in the right order (list, describe, run) and its input is accepted. Its record is in [`agent-pick-tables/`](results/runs/agent-pick-tables/).

The hints, the prompt for fixing, and the retry settings were chosen on training questions. Reading every table was made the default after seeing the dev scores above. A check on 300 training questions with the base model pointed the same way (217 against 211 right).

### Running the agent

Start vLLM on a machine with a GPU, then ask a question:

```bash
vllm serve Qwen/Qwen2.5-Coder-1.5B-Instruct --revision 2e1fd397ee46e1388853d2af2c993145b0f1098a \
  --served-model-name base --dtype half --generation-config vllm --max-model-len 4096 \
  --enable-lora --lora-modules sql-r16=artifacts/runs/qlora-r16/adapter \
  --enable-auto-tool-choice --tool-call-parser hermes --host 127.0.0.1 --port 8011

uv sync --extra serve --extra agent
uv run python -m text2sql.agent "How many dog pets are raised by female students?" --db pets_1
```

To repeat the test, run `scripts/run_agent.py`, then `scripts/score.py` on the folder it makes. Add `--max-fixes 0` for one try. `scripts/score_tools.py` scores the tool calls. Every query, error, and fix is saved in [`results/runs/agent/`](results/runs/agent/).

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

Grouping and nested queries got slightly worse. The labels come from simple rules, so they are a guide, not an exact count. A sample of 50 wrong answers is in [`review.csv`](results/error_analysis/review.csv) for checking the labels by hand, and the full summary is in [`summary.json`](results/error_analysis/summary.json).

## Serving

The fine-tuned model is also served with [vLLM](https://github.com/vllm-project/vllm), a serving engine that groups many requests into one batch. All tests ran on free Kaggle T4 GPUs (16 GB) with vLLM 0.32.0, float16 weights, and the rank-16 adapter. They use dev questions, but they are separate from the scores above. The full record, including what was expected before each test, is in [`docs/serving.md`](docs/serving.md).

**Same answers first.** Before any speed test, vLLM answered 200 dev questions, and its SQL was compared with the saved run. The first try failed: vLLM had picked up a repetition penalty of 1.1 from the model's settings file, and the penalty changed table and column names. With vLLM's own defaults, 198 of the 200 answers were the same SQL, and accuracy was the same, 73.5% EX.

**vLLM against the project's API.** Each test level sends the same 200 dev questions. A fixed number of users each send a new request as soon as their last one returns, and answers are capped at 256 tokens. Both ran in the same session on the same T4.

<div align="center">

![Serving results](docs/images/serving.png)

</div>

| Requests at once | vLLM: output tokens/s | vLLM: first token, p50 | vLLM: each later token, p50 | vLLM: p95 | Project's API: output tokens/s | Project's API: p95 |
|---|---|---|---|---|---|---|
| 1 | 25.9 | 87 ms | 36.5 ms | 2.5 s | 26.0 | 2.5 s |
| 8 | 154.2 | 142 ms | 43.0 ms | 3.0 s | 26.3 | 13.9 s |
| 64 | **418.2** | **325 ms** | **91.0 ms** | **6.7 s** | 26.1 | 82.6 s |

The API answers one request at a time, so its output stays at 26 tokens/s and the other requests wait in line. vLLM groups them into one batch. With 64 requests at once, it produced 16 times as much output, and no request failed.

In a bigger batch, each request gets less of each step, so its tokens come more slowly, 91 ms against 36.5 ms, while the GPU does far more work in total. The API does not stream, so its users see nothing until the whole answer is ready.

**Why batching helps.** To produce each new token, the GPU reads all 3.09 GB of model weights from memory. The T4 copied memory at 241 GB/s in a test, so one request at a time can reach at most 78 tokens/s. It reached 27.2 tokens/s, 35% of that limit. A batch shares each read of the weights among all its requests, which is how 64 requests reached 418 tokens/s.

**Reusing repeated prompt text.** Every prompt starts with the same instructions and the schema of its database. Only the question at the end changes. vLLM keeps the work already done for the start of earlier prompts and reuses it, which is called a prefix cache. On a new server, 87% of prompt tokens came from the cache, exactly as predicted from the prompts before the test. With 64 requests at once, turning the cache off cut output from 418 to 164 tokens/s. Without it, the GPU processed every full prompt again, so each later token took 313 ms instead of 91 ms.

**More tests.** These ran at 64 requests at once, before the prefix cache test. Some of their servers had already seen the same prompts, which adds about 20% at this load, so their numbers are higher than in the table above, and the gaps between them are rough.

- **Two adapters on one GPU** — Merging the rank-16 adapter into the weights gave 1.68 times the output of keeping it separate (841 against 500 tokens/s). For mixed rank-8 and rank-16 requests, one shared server gave 1.68 times the output of one server for each adapter.
- **Two GPUs for serving** — One server split across both T4s (tensor parallel) gave 640 tokens/s, and two servers, one on each GPU, gave 616. With one request, the split server was 1.4 times as fast.
- **Two GPUs for training** — PyTorch DDP was 1.96 times as fast as one GPU, a scaling efficiency of 98%. The saved runs had two GPUs in their session but used only one: with a single process, the trainer ran every row on the first GPU.

Each of these has its full table, its notes, and its NCCL timing in [`docs/serving.md`](docs/serving.md).

## SQL Safety

SQL from the model or from a user must pass every check before it runs:

- **One read-only query** — The SQL must parse as exactly one `SELECT`, or a `UNION`, `INTERSECT`, or `EXCEPT` of them. Everything else is rejected.
- **Two layers of blocking** — Writes, `PRAGMA`, `ATTACH`, and file functions are blocked by the parser check, and again by SQLite itself.
- **Read-only databases** — Database files open in read-only mode, and tests confirm that no file changes after scoring or after a blocked query.
- **Time and size limits** — Queries stop after 5 seconds and return at most 100 rows. Requests are limited in size and rate.
- **You see the SQL first** — Writing SQL and running SQL are two separate requests, so you can read the SQL before it runs.

### PostgreSQL

The project also has a safety check for PostgreSQL, built on [pglast](https://github.com/lelit/pglast), which uses PostgreSQL's own parser. It lists what is allowed and rejects everything else:

- **Only plain `SELECT`** — Joins, subqueries, `GROUP BY`, `ORDER BY`, `LIMIT`, `CASE`, and `WITH` without `RECURSIVE`. No `SELECT INTO` and no `FOR UPDATE`.
- **Only listed functions** — 35 common functions, such as `count`, `avg`, `lower`, and `round`.
- **Only this database's tables** — No other schemas and no system tables.
- **Checked again by PostgreSQL** — The query runs in a read-only transaction, as a role that can only read, through a cursor that accepts one query and never a write. It stops after 5 seconds and returns at most 100 rows.

The check was tested against PostgreSQL 18 itself. A test database in Docker holds empty copies of all 166 Spider databases. Every query goes to the check and to PostgreSQL, which runs it in a read-only transaction and reports, through `EXPLAIN`, which functions the query calls.

| Queries | Count | What happened |
|---|---|---|
| Spider correct SQL, translated to PostgreSQL | 5,280 | 4,608 ran and were allowed. None that ran was rejected. |
| SQL from the four saved model runs | 1,547 | 996 ran and were allowed. None that ran was rejected. |
| Correct SQL with other spacing, case, and comments | 1,000 | 877 ran and were allowed. None that ran was rejected. |
| Common statements, such as `INSERT`, `COPY`, and `SET`, on sampled tables | 1,120 | All 460 writes were rejected. |
| Every built-in PostgreSQL function, called once | 2,365 | Only calls to listed functions were allowed. |

The other Spider queries failed in PostgreSQL for reasons that have nothing to do with safety, mostly because SQLite is less strict about `GROUP BY` and types. The full summary is in [`project.json`](results/guardfuzz/project.json).

## Upstream Work

The same question, "can this SQL only read?", also matters in Amazon's Postgres MCP server, which lets AI agents query a database. Its read-only guard is compared with a real PostgreSQL server, but that comparison never ran one function that PostgreSQL itself allows in a read-only transaction, `gin_clean_pending_list()`. Only the guard blocks it.

| Project | Link | Status |
|---|---|---|
| awslabs/mcp | Pull request [#5170](https://github.com/awslabs/mcp/pull/5170), which adds the missing check and 3 unit tests | Open |

## Technology Stack

| Component | Technology | Purpose |
|---|---|---|
| Model | Qwen2.5-Coder-1.5B-Instruct, PyTorch, Transformers | Writes SQL from a question and a schema |
| Fine-tuning | PEFT (LoRA), bitsandbytes (4-bit), Kaggle T4 GPU | Trains a small adapter at low cost |
| Evaluation | Official Spider evaluator, test-suite databases, NLTK | Computes EX, TS, and EM |
| SQL safety | sqlglot, pglast, SQLite (read-only), PostgreSQL 18 in Docker | Allows only one read-only `SELECT` |
| API and demo | FastAPI, Pydantic, Uvicorn, HTML, CSS, JavaScript | Serves the model and the demo page |
| Serving | vLLM, PyTorch DDP, httpx, Kaggle T4 GPUs | Serves many requests at once and measures speed |
| Agent | LangGraph | Reads the schema, runs the SQL, and fixes errors |
| AI agent access | MCP Python SDK | Offers the model and the read-only database tools to AI agents |
| Quality | GitHub Actions, pytest, Ruff, uv | Tests and linting on every push |

## Data

| Source | What it provides |
|---|---|
| [Spider 1.0](https://yale-lily.github.io/spider) | 8,659 training questions and 1,034 dev questions with the correct SQL, across 166 databases |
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

Of the 8,659 Spider training examples, 42 exact duplicates and 2 examples with the same question and SQL as a dev example were removed. Another 82 were left out because they are longer than 1,536 tokens, so **8,533** were used in training. Some short training queries, such as `SELECT count(*) FROM employee`, also appear in the dev set, but they were kept, because training and dev use different databases. The full record, with hashes and counts for each step, is in [`data_manifest.json`](results/data_manifest.json).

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
uv sync --extra model --extra serve --extra dev --extra postgres --extra mcp --extra agent
uv run python scripts/fetch_evaluator.py
```

The second command downloads the official Spider evaluator at a pinned version.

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

Open http://127.0.0.1:8000. When the page opens, the window plays a real example from the fine-tuned model. Click the window to stop it, type a question, press **Write SQL**, check the SQL, and press **Run query**. You can also edit the SQL, or type your own, before you run it.

The first start downloads about 3 GB of model weights from Hugging Face. `--base` serves the model without the adapter, because the adapter weights are not stored in this repository. To serve the fine-tuned model, train the adapter (step 5) and put it in `artifacts/runs/qlora-r16/adapter/`.

### 5. Train the model (optional)

You need a Kaggle API token in `~/.kaggle/kaggle.json`.

```bash
uv run python scripts/kaggle_bundle.py --user <your-kaggle-name>
```

This packs the code and data into a private Kaggle dataset, with one notebook folder per run, in `kaggle/bundle/`. Upload them with the Kaggle CLI, run the `qlora` notebook (about 2 hours), and download its output. Then score the run with `scripts/score.py`, and copy it into `results/` with `scripts/collect_results.py`.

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

The first command writes the 1,034 dev prompts with the same template as the saved runs. The second packs the adapters, prompts, and code into a private Kaggle dataset, with one notebook per test. What each notebook does, and how to collect its results, is in [`docs/serving.md`](docs/serving.md#running-the-tests).

## Checking the Scores

The saved predictions can be scored again on any computer, without a GPU. This takes about 3 minutes on a laptop CPU:

```bash
uv run python scripts/score.py results/runs/qlora-r16 --out artifacts/rescore/qlora-r16
```

Add `--db-set testsuite` for the TS score. A rescore of the saved fine-tuned run gave the same 773 of 1,034, with the same result for every question.

## Testing

```bash
uv run ruff check src tests scripts kaggle
uv run pytest -q
uv run python scripts/check_harness.py
uv run python scripts/bench_api.py
```

There are 231 tests. They use small built-in databases, so they need no Spider data and no model. The scoring tests need the evaluator from step 2, and 6 tests of the PostgreSQL query runner run only while the test database from step 6 is up. CI runs Ruff and every test on each push. The scoring check (`check_harness.py`) takes about 25 minutes, and the latency test (`bench_api.py`) needs the trained adapter.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Demo page: pick a database, ask a question, and run the SQL in one window |
| GET | `/health`, `/ready` | Health checks |
| GET | `/v1/databases` | List the 20 dev databases and their tables |
| POST | `/v1/generate-sql` | Write SQL for a question and check it |
| POST | `/v1/run-sql` | Run one read-only `SELECT` and return up to 100 rows |

Full details are at http://127.0.0.1:8000/docs while the API is running.

## Using It from an AI Agent

[Model Context Protocol](https://modelcontextprotocol.io/) (MCP) is a standard way for AI agents to call outside programs. This project includes two small MCP servers. The first one writes SQL:

| Function | Input | Output |
|---|---|---|
| `generate_sql` | A question (1 to 500 characters) and the name of one of the 20 dev databases | The SQL, its safety check, the model details, and `"executed": false` |

The server never runs SQL. It does not even load the code that opens a database, and a test checks this. Unknown database names and questions that are too long are rejected before the model loads. To use it, add the server to your MCP client's settings:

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

`scripts/mcp_demo.py` is a small example agent. It starts the server, asks two questions, reads each SQL, and runs it itself on a read-only copy of the database. Its record is in [`mcp_demo.json`](results/mcp_demo.json): the server returned `"executed": false` both times, and the agent's own read-only runs returned 6 singers and 10 countries.

### Database tools

A second MCP server gives any MCP client the same tools the project's own agent uses. It needs no model and no GPU:

| Function | Input | Output |
|---|---|---|
| `list_tables` | A database name | Its tables |
| `describe_schema` | A database name and table names | Columns, types, and keys as `CREATE TABLE` statements |
| `run_readonly_query` | A database name and one `SELECT` | Up to 100 rows, or the error and a hint for fixing it |

This server does run SQL, but only after the safety check above, over a read-only connection, with a 5-second limit. Only the 20 dev databases can be used.

```json
{
  "mcpServers": {
    "text2sql-database": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/text2sql", "--extra", "serve", "--extra", "mcp",
               "python", "-m", "text2sql.serving.mcp_database"]
    }
  }
}
```

## Project Structure

```text
src/text2sql/data/        Spider loading, schema text, and training data
src/text2sql/models/      Prompt, model loading, training, and generation
src/text2sql/evaluation/  Official evaluator wrapper, SQL extraction, and error labels
src/text2sql/agent/       LangGraph agent, database tools, error hints, and tool-call scores
src/text2sql/serving/     FastAPI app, demo page, MCP servers, and load-test client
src/text2sql/pgfuzz/      PostgreSQL test database and test queries
scripts/                  Data, training, generation, scoring, and analysis steps
configs/                  Settings for each run and for the API
kaggle/                   Kaggle notebook entry points for training and serving
results/                  Scores, predictions, manifests, error analysis, and serving runs
tests/                    Unit and API tests
docs/                     Serving record and README images
```

Each run reads one settings file from `configs/`, such as `qlora.toml` for rank-16 training or `serve.toml` for the API, and its manifest records which file it used.

## Roadmap

The project was built step by step, from a trusted way to score SQL to a model served under load.

- [x] **Scoring setup** — Run the official Spider evaluator, and check it by scoring the correct SQL.
- [x] **Base model** — Score the model before any fine-tuning.
- [x] **Training data** — Clean the data, check for leaks, and save a manifest.
- [x] **QLoRA training** — Train rank-16 and rank-8 adapters on a free Kaggle GPU.
- [x] **Error analysis** — Label wrong answers and compare runs question by question.
- [x] **API and demo page** — Write SQL, check it, and run it read-only.
- [x] **PostgreSQL safety check** — Test a second safety check against PostgreSQL itself.
- [x] **AI agent access** — Offer the model to AI agents through MCP, without running SQL.
- [x] **Agent** — Read the schema, run the SQL, and fix errors, with tools offered over MCP.
- [x] **Serving** — Serve with vLLM, test under load, and compare with the project's API.
- [ ] **CPU version** — Convert the model for llama.cpp, so it runs without a GPU.

Possible next steps:

- Test on [BIRD](https://bird-bench.github.io/), a harder benchmark with larger databases.
- Measure a server that stays up for hours, not only short Kaggle sessions.
- Compare serving speed and accuracy with 4-bit weights and with speculative decoding.
- Let the API and demo page use PostgreSQL, not only SQLite.

## Limitations

- Scores are for the Spider dev set only, with one training run per setting. Other databases and question styles may score lower.
- The model only sees the schema, not the data, so it can guess wrong filter values.
- The API serves one request at a time, so more requests only make it wait longer, even on a GPU. It is also slow on a CPU. Its CPU latency was measured on one laptop (Intel i7-1260P, plugged in, Windows power mode "Best performance").
- The vLLM numbers come from short sessions on free Kaggle GPUs, with one run per setup. They are not from a server that stays up.
- The adapter weights are not stored here, so the fine-tuned model must be trained again to serve it.
- The PostgreSQL check was tested on empty tables with one PostgreSQL version (18.6). The API and demo page still use SQLite.

## Security

The API has no login, so it listens only on `127.0.0.1`. Keep it off the public internet. It collects no personal data, and questions and query results never leave your computer. Its only download is the model weights from Hugging Face, the first time it starts.

Kaggle runs use a private dataset and private notebooks, and no keys are stored in this repository. In those notebooks, vLLM listens only on `127.0.0.1`, and the adapters are loaded when it starts, never while it runs. The MCP servers talk only to the program that starts them, through standard input and output. The model server never runs SQL, and the database server runs only a `SELECT` that passes the safety check. An AI agent that uses it sends the rows it reads to its own model provider. The PostgreSQL test database listens only on `127.0.0.1` and uses new random passwords each time. They are saved in `artifacts/`, which is not stored in Git.

## Author

This is a personal project, built end to end by one person. Issues and suggestions are welcome.

| Name | Role | GitHub |
|---|---|---|
| Khoa Ho Nguyen | Author and maintainer | [@khoahonguyen0210](https://github.com/khoahonguyen0210) |

## License

MIT. See [`LICENSE`](LICENSE).

[`results/`](results/) contains questions and SQL from the Spider dev set, which is shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The base model, Qwen2.5-Coder-1.5B-Instruct, is shared under Apache 2.0.

---

Built to learn how a small language model is trained, scored, made safe, and served, from start to finish.
