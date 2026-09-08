# SPDX-License-Identifier: Apache-2.0
"""Closed-loop HTTP throughput benchmark with server-reported integer token IDs.

Reports end-to-end throughput including prefill, queueing, and fill/drain.
Client-side semaphore wait is excluded from per-request latency. Each profile
warms its input length before measurement unless --skip-warmup is explicit.
"""

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

import aiohttp
from transformers import AutoTokenizer


def percentile(values, q):
    values = sorted(values)
    position = (len(values) - 1) * q
    low = int(position)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (position - low)


def save(path, value):
    path.write_text(json.dumps(value, indent=2))


async def request(session, url, model, prompt, output_len, index):
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": output_len,
        "temperature": 0,
        "ignore_eos": True,
        "stream": True,
        "return_token_ids": True,
        "stream_options": {"include_usage": True},
    }
    start = time.perf_counter()
    first = last = usage = finish = None
    ids, events = [], []
    async with session.post(url + "/v1/completions", json=payload) as response:
        if response.status != 200:
            raise RuntimeError((response.status, await response.text()))
        while raw := await response.content.readline():
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            data = json.loads(line[6:])
            if data.get("error"):
                raise RuntimeError(data["error"])
            if data.get("usage"):
                usage = data["usage"]
            for choice in data.get("choices", []):
                chunk_ids = choice.get("token_ids") or []
                if choice.get("text") and not chunk_ids:
                    raise RuntimeError("text without token IDs")
                if any(type(i) is not int for i in chunk_ids):
                    raise RuntimeError("non-integer token IDs")
                if chunk_ids:
                    stamp = time.perf_counter()
                    if first is None:
                        first = stamp
                    last = stamp
                    ids.extend(chunk_ids)
                    events.append({"seconds": stamp - start, "tokens": len(chunk_ids)})
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
    end = time.perf_counter()
    if len(ids) != output_len:
        raise RuntimeError(("incorrect output length", index, len(ids), finish))
    if (
        usage is None
        or usage["completion_tokens"] != len(ids)
        or usage["prompt_tokens"] != len(prompt)
    ):
        raise RuntimeError(("usage mismatch", usage, len(prompt), len(ids)))
    return {
        "request": index,
        "start_monotonic_s": start,
        "input_tokens": len(prompt),
        "output_tokens": len(ids),
        "token_ids": ids,
        "ttft_s": first - start,
        "e2e_s": end - start,
        "tpot_s": (last - first) / (len(ids) - 1),
        "events": events,
        "finish_reason": finish,
        "usage": usage,
    }


async def run(args):
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError(f"Result directory must be empty: {root}")
    if args.output_len < 2 or args.requests < 1 or min(args.concurrency) < 1:
        raise ValueError("Need >=2 output tokens, >=1 request, and positive concurrency")
    save(root / "run_config.json", vars(args))
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prefix = tokenizer.encode(
        (
            "Reference notes: Paris is the capital of France. Berlin is the capital of Germany. "
            "Rome is the capital of Italy. Rivers, mountains, and oceans shape the geography of the world.\n"
        ) * 100,
        add_special_tokens=False,
    )

    def prompt(n, index):
        suffix = tokenizer.encode(
            f"\nQuestion {index}: Explain the geography of Europe in detail.\nAnswer:",
            add_special_tokens=False,
        )
        needed = n - len(suffix)
        if needed < 0:
            raise ValueError(f"Input length {n} is shorter than the question suffix")
        return (prefix * ((needed + len(prefix) - 1) // len(prefix)))[:needed] + suffix

    observations = []

    async def monitor(session):
        while True:
            async with session.get(args.url + "/metrics") as response:
                response.raise_for_status()
                metrics = await response.text()
            counts = {}
            for line in metrics.splitlines():
                for kind in ("running", "waiting"):
                    if line.startswith("vllm:num_requests_" + kind + "{"):
                        counts[kind] = counts.get(kind, 0) + float(line.rsplit(" ", 1)[1])
            observations.append({"time": time.time(), **counts})
            if len(observations) % 20 == 0:
                save(root / "scheduler_observations.json", observations)
            await asyncio.sleep(0.5)

    timeout = aiohttp.ClientTimeout(total=7200, sock_read=3600)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.get(args.url + "/metrics") as response:
            response.raise_for_status()
            (root / "metrics_before.txt").write_text(await response.text())
        monitor_task = asyncio.create_task(monitor(session))
        profiles = [(n, c, args.requests) for n in args.input_lens for c in args.concurrency]
        if args.length_sweep:
            profiles += [(128, 4, 4), (1536, 4, 4)]
        summaries = []
        try:
            for input_len, concurrency, count in profiles:
                if not args.skip_warmup:
                    warm = await request(
                        session, args.url, args.model,
                        prompt(input_len, 9999), args.output_len, -1,
                    )
                    save(root / f"warmup_in{input_len}_c{concurrency}.json", warm)
                semaphore = asyncio.Semaphore(concurrency)

                async def one(index):
                    async with semaphore:
                        row = await request(
                            session, args.url, args.model,
                            prompt(input_len, index), args.output_len, index,
                        )
                        save(root / f"in{input_len}_c{concurrency}_request{index}.json", row)
                        return row

                start = time.perf_counter()
                rows = await asyncio.gather(*(one(i) for i in range(count)))
                elapsed = time.perf_counter() - start
                output_tokens = sum(r["output_tokens"] for r in rows)
                input_tokens = sum(r["input_tokens"] for r in rows)
                summary = {
                    "input_tokens_per_request": input_len,
                    "output_tokens_per_request": args.output_len,
                    "client_concurrency": concurrency,
                    "requests": count,
                    "duration_s": elapsed,
                    "input_tokens_per_s": input_tokens / elapsed,
                    "output_tokens_per_s": output_tokens / elapsed,
                    "total_tokens_per_s": (input_tokens + output_tokens) / elapsed,
                    "requests_per_s": len(rows) / elapsed,
                    "ttft_p50_s": percentile([r["ttft_s"] for r in rows], 0.5),
                    "ttft_p95_s": percentile([r["ttft_s"] for r in rows], 0.95),
                    "e2e_p50_s": percentile([r["e2e_s"] for r in rows], 0.5),
                    "tpot_mean_ms": statistics.mean(r["tpot_s"] for r in rows) * 1000,
                    "failed_requests": 0,
                }
                if all(e["tokens"] == 1 for r in rows for e in r["events"]):
                    intervals = [
                        1000 * (b["seconds"] - a["seconds"])
                        for r in rows
                        for a, b in zip(r["events"], r["events"][1:])
                    ]
                    summary["inter_token_p50_ms"] = percentile(intervals, 0.5)
                    summary["inter_token_p95_ms"] = percentile(intervals, 0.95)
                name = f"in{input_len}_out{args.output_len}_c{concurrency}"
                save(root / f"{name}.json", {"summary": summary, "requests": rows})
                summaries.append(summary)
                save(root / "summary.json", summaries)
                print(json.dumps(summary), flush=True)
        finally:
            monitor_task.cancel()
            monitor_results = await asyncio.gather(monitor_task, return_exceptions=True)
            save(root / "scheduler_observations.json", observations)
        if isinstance(monitor_results[0], Exception):
            raise monitor_results[0]
        async with session.get(args.url + "/metrics") as response:
            response.raise_for_status()
            (root / "metrics_after.txt").write_text(await response.text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8500")
    parser.add_argument("--model", default="/mnt/s3/fs2/weights/Qwen3.8-27B-FP8")
    parser.add_argument("--output", required=True)
    parser.add_argument("--output-len", type=int, default=64)
    parser.add_argument("--requests", type=int, default=8)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument(
        "--skip-warmup", action="store_true",
        help="Use only after the same compiled graphs have already executed successfully.",
    )
    parser.add_argument("--input-lens", type=int, nargs="+", default=[512])
    parser.add_argument("--length-sweep", action="store_true")
    asyncio.run(run(parser.parse_args()))
