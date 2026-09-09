#!/usr/bin/env python3
"""Capture one-token SSE boundaries for a warmed decode profile interval."""

import argparse
import json
import time
import urllib.request
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt", default="The capital of France is")
    args = parser.parse_args()

    with urllib.request.urlopen(
        f"http://127.0.0.1:{args.port}/v1/models", timeout=30
    ) as response:
        model = json.load(response)["data"][0]["id"]

    payload = {
        "model": model,
        "prompt": args.prompt,
        "max_tokens": args.tokens,
        "temperature": 0.0,
        "stream": True,
        "return_token_ids": True,
    }
    request = urllib.request.Request(
        f"http://127.0.0.1:{args.port}/v1/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    start_wall_ns = time.time_ns()
    start_mono_ns = time.monotonic_ns()
    events = []
    with urllib.request.urlopen(request, timeout=900) as response:
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            for choice in chunk.get("choices", []):
                ids = choice.get("token_ids")
                if not choice.get("text") and not ids:
                    continue
                if not isinstance(ids, list) or len(ids) != 1 or type(ids[0]) is not int:
                    raise RuntimeError(f"expected exactly one integer token ID: {ids!r}")
                events.append(
                    {
                        "index": len(events),
                        "token_id": ids[0],
                        "text": choice.get("text", ""),
                        "wall_ns": time.time_ns(),
                        "monotonic_ns": time.monotonic_ns(),
                    }
                )
    end_wall_ns = time.time_ns()
    end_mono_ns = time.monotonic_ns()
    if len(events) != args.tokens:
        raise RuntimeError(f"expected {args.tokens} token events, got {len(events)}")

    intervals_ms = [
        (right["monotonic_ns"] - left["monotonic_ns"]) / 1e6
        for left, right in zip(events, events[1:])
    ]
    result = {
        "model": model,
        "prompt": args.prompt,
        "requested_tokens": args.tokens,
        "request_start_wall_ns": start_wall_ns,
        "request_end_wall_ns": end_wall_ns,
        "request_start_monotonic_ns": start_mono_ns,
        "request_end_monotonic_ns": end_mono_ns,
        "first_token_ms": (events[0]["monotonic_ns"] - start_mono_ns) / 1e6,
        "mean_inter_token_ms": sum(intervals_ms) / len(intervals_ms),
        "min_inter_token_ms": min(intervals_ms),
        "max_inter_token_ms": max(intervals_ms),
        "events": events,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "events"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
