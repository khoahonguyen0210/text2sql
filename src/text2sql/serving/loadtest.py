import asyncio
import contextlib
import json
import time
from dataclasses import dataclass, field

import httpx

GAUGES = ("vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:kv_cache_usage_perc")


@dataclass
class Result:
    id: str
    ok: bool
    ttft_s: float | None
    e2e_s: float
    output_tokens: int
    token_times: list[float] = field(default_factory=list)
    error: str = ""


def parse_events(lines: list[str]) -> list[dict]:
    events = []
    for line in lines:
        if line.startswith("data: ") and line[6:].strip() != "[DONE]":
            events.append(json.loads(line[6:]))
    return events


async def openai_request(client: httpx.AsyncClient, url: str, model: str, item: dict,
                         max_tokens: int) -> Result:
    body = {"model": item.get("model", model), "prompt": item["prompt"],
            "max_tokens": max_tokens, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}}
    start = time.perf_counter()
    first, times, usage = None, [], None
    try:
        async with client.stream("POST", f"{item.get('url', url)}/v1/completions",
                                 json=body) as response:
            if response.status_code != 200:
                await response.aread()
                return Result(item["id"], False, None, time.perf_counter() - start, 0,
                              error=f"HTTP {response.status_code}")
            async for line in response.aiter_lines():
                for event in parse_events([line]):
                    if event.get("usage"):
                        usage = event["usage"].get("completion_tokens")
                    if any(c.get("text") for c in event.get("choices") or []):
                        now = time.perf_counter() - start
                        first = now if first is None else first
                        times.append(now)
    except Exception as e:
        return Result(item["id"], False, first, time.perf_counter() - start, 0,
                      error=type(e).__name__)
    tokens = usage if usage is not None else len(times)
    return Result(item["id"], True, first, time.perf_counter() - start, tokens, times)


async def m6_request(client: httpx.AsyncClient, url: str, model: str, item: dict,
                     max_tokens: int) -> Result:
    start = time.perf_counter()
    try:
        response = await client.post(f"{url}/v1/generate-sql",
                                     json={"question": item["question"], "db_id": item["db_id"]})
    except Exception as e:
        return Result(item["id"], False, None, time.perf_counter() - start, 0,
                      error=type(e).__name__)
    elapsed = time.perf_counter() - start
    if response.status_code != 200:
        return Result(item["id"], False, None, elapsed, 0, error=f"HTTP {response.status_code}")
    return Result(item["id"], True, elapsed, elapsed, response.json()["completion_tokens"])


async def poll_metrics(client: httpx.AsyncClient, url: str, stop: asyncio.Event,
                       rows: list[dict], every_s: float = 1.0) -> None:
    started = time.perf_counter()
    while not stop.is_set():
        try:
            text = (await client.get(f"{url}/metrics")).text
            rows.append({"t_s": round(time.perf_counter() - started, 2), **read_gauges(text)})
        except httpx.HTTPError:
            pass
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stop.wait(), every_s)


def read_gauges(text: str) -> dict[str, float]:
    totals = dict.fromkeys(GAUGES, 0.0)
    for line in text.splitlines():
        name = line.split("{")[0].split(" ")[0]
        if name in totals:
            totals[name] += float(line.rsplit(" ", 1)[-1])
    return totals


def read_prefix_cache(text: str) -> dict[str, float]:
    totals: dict[str, float] = {}
    for line in text.splitlines():
        name = line.split("{")[0].split(" ")[0]
        if name.startswith("vllm:prefix_cache") and not name.endswith("_created"):
            totals[name] = totals.get(name, 0.0) + float(line.rsplit(" ", 1)[-1])
    return totals


def hit_rate(before: dict[str, float], after: dict[str, float]) -> float | None:
    delta = {k: v - before.get(k, 0.0) for k, v in after.items()}
    hits = [v for k, v in delta.items() if "hits" in k]
    queries = [v for k, v in delta.items() if "queries" in k]
    if len(hits) != 1 or len(queries) != 1 or not queries[0]:
        return None
    return round(hits[0] / queries[0], 4)


def shared_prefix(a: list[int], b: list[int]) -> int:
    n = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        n += 1
    return n


def expected_hits(items: list[list[int]], warmup: list[list[int]], block: int = 16) -> dict:
    """Cached prompt tokens if requests run one at a time. Only full blocks are reused."""
    def cached(tokens: list[int], seen: list[list[int]]) -> int:
        best = max((shared_prefix(tokens, s) for s in seen), default=0)
        return min(best, len(tokens) - 1) // block * block

    seen, fresh = list(warmup), 0
    for tokens in items:
        fresh += cached(tokens, seen)
        seen.append(tokens)
    total = sum(len(t) for t in items)
    repeated = sum(cached(t, [t]) for t in items)
    return {"prompt_tokens": total, "fresh": round(fresh / total, 4),
            "repeated": round(repeated / total, 4)}


async def run_level(url: str, model: str, items: list[dict], concurrency: int, max_tokens: int,
                    warmup: list[dict], mode: str = "openai", timeout_s: float = 600.0,
                    poll: bool = True) -> tuple[list[Result], float, list[dict]]:
    send = openai_request if mode == "openai" else m6_request
    limits = httpx.Limits(max_connections=concurrency + 2)
    async with httpx.AsyncClient(timeout=timeout_s, limits=limits) as client:
        for item in warmup:
            await send(client, url, model, item, max_tokens)
        queue: asyncio.Queue = asyncio.Queue()
        for item in items:
            queue.put_nowait(item)
        results: list[Result] = []

        async def worker() -> None:
            while not queue.empty():
                results.append(await send(client, url, model, queue.get_nowait(), max_tokens))

        stop, gauges = asyncio.Event(), []
        poller = asyncio.create_task(poll_metrics(client, url, stop, gauges)) if poll else None
        started = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(concurrency)))
        wall = time.perf_counter() - started
        stop.set()
        if poller:
            await poller
    return results, wall, gauges


def percentiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"p50": None, "p95": None, "p99": None, "mean": None}
    ordered = sorted(values)

    def at(p: float) -> float:
        return round(ordered[min(len(ordered) - 1, round(p * (len(ordered) - 1)))] * 1000, 1)

    return {"p50": at(0.50), "p95": at(0.95), "p99": at(0.99),
            "mean": round(sum(ordered) / len(ordered) * 1000, 1)}


def summarize(results: list[Result], wall_s: float) -> dict:
    ok = [r for r in results if r.ok]
    timed = [r for r in ok if r.ttft_s is not None]
    tpot = [(r.e2e_s - r.ttft_s) / (r.output_tokens - 1) for r in timed
            if r.output_tokens > 1 and r.token_times]
    itl = [b - a for r in ok for a, b in zip(r.token_times, r.token_times[1:], strict=False)]
    tokens = sum(r.output_tokens for r in ok)
    return {
        "requests": len(results),
        "errors": len(results) - len(ok),
        "wall_s": round(wall_s, 2),
        "requests_per_s": round(len(ok) / wall_s, 3) if wall_s else None,
        "output_tokens_per_s": round(tokens / wall_s, 1) if wall_s else None,
        "output_tokens_mean": round(tokens / len(ok), 1) if ok else None,
        "ttft_ms": percentiles([r.ttft_s for r in timed]),
        "tpot_ms": percentiles(tpot),
        "itl_ms": percentiles(itl),
        "e2e_ms": percentiles([r.e2e_s for r in ok]),
    }
