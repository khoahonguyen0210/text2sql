import asyncio
import json

import httpx
import pytest

from text2sql.serving import loadtest
from text2sql.serving.loadtest import (
    Result,
    expected_hits,
    hit_rate,
    percentiles,
    read_gauges,
    read_prefix_cache,
    summarize,
)

METRICS = """# HELP vllm:num_requests_running running
vllm:num_requests_running{model_name="base"} 3.0
vllm:num_requests_waiting{model_name="base"} 1.0
vllm:kv_cache_usage_perc{model_name="base"} 0.25
vllm:prompt_tokens_total{model_name="base"} 900.0
"""


def sse(*texts: str) -> bytes:
    events = [{"choices": [{"text": t}]} for t in texts]
    events.append({"choices": [], "usage": {"completion_tokens": len(texts)}})
    return "".join(f"data: {json.dumps(e)}\n\n" for e in events).encode() + b"data: [DONE]\n\n"


seen: list[tuple[str, str]] = []


def handler(request: httpx.Request) -> httpx.Response:
    if request.url.path == "/metrics":
        return httpx.Response(200, text=METRICS)
    if request.url.path == "/v1/generate-sql":
        return httpx.Response(200, json={"sql": "SELECT 1", "completion_tokens": 7})
    body = json.loads(request.content)
    seen.append((request.url.host, body["model"]))
    if "fail" in body["prompt"]:
        return httpx.Response(500, text="boom")
    return httpx.Response(200, content=sse("SELECT", " count(*)", " FROM t"))


@pytest.fixture
def mock_client(monkeypatch):
    real = httpx.AsyncClient

    def client(*args, **kwargs):
        return real(transport=httpx.MockTransport(handler), base_url="http://test")

    monkeypatch.setattr(loadtest.httpx, "AsyncClient", client)


def test_streaming_requests_are_timed_and_counted(mock_client):
    items = [{"id": str(i), "prompt": "q"} for i in range(6)] + [{"id": "x", "prompt": "fail"}]
    results, wall, gauges = asyncio.run(
        loadtest.run_level("http://test", "sql-r16", items, concurrency=3, max_tokens=16,
                           warmup=items[:1]))
    assert len(results) == 7
    good = [r for r in results if r.ok]
    assert len(good) == 6 and all(r.output_tokens == 3 for r in good)
    assert all(r.ttft_s is not None and r.ttft_s <= r.e2e_s for r in good)
    assert [r.error for r in results if not r.ok] == ["HTTP 500"]
    assert gauges and gauges[0]["vllm:num_requests_running"] == 3.0


def test_m6_mode_uses_the_project_api(mock_client):
    items = [{"id": "1", "question": "How many?", "db_id": "toy"}]
    results, _, _ = asyncio.run(
        loadtest.run_level("http://test", "", items, 1, 256, [], mode="m6", poll=False))
    assert results[0].ok and results[0].output_tokens == 7
    assert results[0].ttft_s == results[0].e2e_s
    assert summarize(results, 1.0)["tpot_ms"]["p50"] is None


def test_gauges_add_up_across_labels():
    text = METRICS + 'vllm:num_requests_running{model_name="sql-r16"} 2.0\n'
    gauges = read_gauges(text)
    assert gauges["vllm:num_requests_running"] == 5.0
    assert gauges["vllm:kv_cache_usage_perc"] == 0.25


def test_summary_math():
    results = [Result("a", True, 0.1, 1.1, 11, [0.1, 0.2, 0.4]),
               Result("b", True, 0.3, 2.3, 21, [0.3, 0.5]),
               Result("c", False, None, 0.5, 0, error="HTTP 500")]
    summary = summarize(results, wall_s=4.0)
    assert summary["errors"] == 1
    assert summary["requests_per_s"] == 0.5
    assert summary["output_tokens_per_s"] == 8.0
    assert summary["tpot_ms"]["p50"] == 100.0
    assert summary["ttft_ms"]["mean"] == 200.0
    assert percentiles([]) == {"p50": None, "p95": None, "p99": None, "mean": None}


def test_each_request_can_pick_its_adapter_and_server(mock_client):
    seen.clear()
    items = [{"id": "1", "prompt": "q", "model": "sql-r8", "url": "http://one"},
             {"id": "2", "prompt": "q", "model": "sql-r16", "url": "http://two"}]
    asyncio.run(loadtest.run_level("http://test", "base", items, 1, 16, [], poll=False))
    assert seen == [("one", "sql-r8"), ("two", "sql-r16")]


def test_prefix_cache_counters_give_the_hit_rate():
    before = read_prefix_cache(
        'vllm:prefix_cache_queries_total{model_name="base"} 100.0\n'
        'vllm:prefix_cache_queries_created{model_name="base"} 1763000000.0\n'
        'vllm:prefix_cache_hits_total{model_name="base"} 20.0\n')
    after = read_prefix_cache(
        'vllm:prefix_cache_queries_total{model_name="base"} 300.0\n'
        'vllm:prefix_cache_hits_total{model_name="base"} 170.0\n' + METRICS)
    assert set(after) == {"vllm:prefix_cache_queries_total", "vllm:prefix_cache_hits_total"}
    assert hit_rate(before, after) == 0.75
    assert hit_rate({}, {}) is None


def test_expected_hits_count_only_full_blocks():
    schema = list(range(40))
    first, second = schema + [100, 101], schema + [200, 201, 202]
    result = expected_hits([first, second], warmup=[], block=16)
    assert result["prompt_tokens"] == 85
    assert result["fresh"] == round(32 / 85, 4)
    assert result["repeated"] == round((32 + 32) / 85, 4)
