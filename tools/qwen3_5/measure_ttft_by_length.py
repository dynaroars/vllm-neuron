#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""TTFT against prompt length, to expose prefill bucket padding.

A prompt is padded up to the smallest compiled ``num_batched_tokens`` bucket
and the graph then computes the whole bucket. The symptom is a **step
function**: TTFT is flat across every length inside one bucket and jumps at the
boundary. A server whose prefill cost tracked the prompt would instead show a
line through the origin.

Reads TTFT from the stream itself (time to the first token event) rather than
from a server metric, so it measures what a client would see. One warm-up
request per length is discarded: the first request against a fresh bucket pays
its graph load.

Example::

  python tools/qwen3_5/measure_ttft_by_length.py --url http://127.0.0.1:8315 \
      --lengths 128 512 1024 1536 2048 3072 4000
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import requests


def ttft_once(url: str, model: str, prompt_tokens: int, timeout: float) -> float:
    # "word " is a single token for most BPE vocabularies; the exact count does
    # not need to be perfect, only monotone in the requested length, because
    # what is being looked for is a step rather than an absolute.
    prompt = "word " * prompt_tokens
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": 2,
        "temperature": 0,
        "ignore_eos": True,
        "stream": True,
    }
    start = time.perf_counter()
    with requests.post(
        f"{url}/v1/completions", json=payload, stream=True, timeout=timeout
    ) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            text = line.decode()
            if text.startswith("data: ") and not text.endswith("[DONE]"):
                return time.perf_counter() - start
    raise RuntimeError("no token event received")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:8315")
    ap.add_argument("--model", default="/mnt/s3/fs2/weights/Qwen3.8-27B-FP8")
    ap.add_argument(
        "--lengths", type=int, nargs="+",
        default=[128, 512, 1024, 1536, 2048, 3072, 4000],
    )
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()

    rows = []
    print(f"{'prompt':>8}{'ttft_ms':>12}{'eff tok/s':>12}")
    for n in args.lengths:
        ttft_once(args.url, args.model, n, args.timeout)  # warm the bucket
        samples = [
            ttft_once(args.url, args.model, n, args.timeout) * 1000
            for _ in range(args.repeats)
        ]
        med = statistics.median(samples)
        rows.append({"prompt_tokens": n, "ttft_ms": med, "samples_ms": samples,
                     "effective_tok_s": n / (med / 1000)})
        print(f"{n:>8}{med:>12.1f}{n / (med / 1000):>12.1f}", flush=True)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(rows, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
