#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Decode-step benchmark for Qwen3.8-27B on CPU, through HuggingFace.

This is the CPU *serving* baseline, deliberately not this repository's CPU
fallback path. The fallback dequantizes FP8 weights on every forward and
spends ~92% of its time doing so (see
``docs/model-dev/qwen3-8-27b-cpu-fallback-vs-cpu-serving.md``); transformers
converts once at load, which is what a CPU deployment would actually do.

It reports the decode **step** time at a given batch, which is the quantity
comparable to a vLLM server's inter-token interval at the same concurrency:
one step advances every sequence in the batch by one token.

Prefill is measured but reported separately -- mixing a 1024-token prefill
into a per-token decode average is how a batch benchmark ends up describing
neither.

Example::

  python tools/qwen3_5/bench_cpu_serving.py --batches 1 8 --prompt 1024 --new 8
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CHECKPOINT = "/mnt/s3/fs2/weights/Qwen3.8-27B-FP8"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", default=CHECKPOINT)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--prompt", type=int, default=1024, help="prompt tokens")
    ap.add_argument("--new", type=int, default=8, help="tokens to decode")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    print(
        f"threads={torch.get_num_threads()} batches={args.batches} "
        f"prompt={args.prompt} new={args.new}",
        flush=True,
    )

    AutoTokenizer.from_pretrained(args.checkpoint)
    t0 = time.perf_counter()
    # bfloat16 makes the one-time FP8 -> bf16 conversion explicit; transformers
    # does it anyway on a host with no GPU, and says so in its own log line.
    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
    )
    model.eval()
    print(f"loaded in {(time.perf_counter() - t0) / 60:.1f} min", flush=True)

    results = []
    for batch in args.batches:
        ids = torch.randint(100, 60000, (batch, args.prompt), dtype=torch.long)
        mask = torch.ones_like(ids)

        with torch.inference_mode():
            t0 = time.perf_counter()
            out = model(input_ids=ids, attention_mask=mask, use_cache=True)
            prefill_s = time.perf_counter() - t0

            past = out.past_key_values
            nxt = out.logits[:, -1:].argmax(dim=-1)
            steps = []
            for _ in range(args.new):
                mask = torch.cat(
                    [mask, torch.ones((batch, 1), dtype=mask.dtype)], dim=1
                )
                t0 = time.perf_counter()
                out = model(
                    input_ids=nxt,
                    attention_mask=mask,
                    past_key_values=past,
                    use_cache=True,
                )
                steps.append((time.perf_counter() - t0) * 1000)
                past = out.past_key_values
                nxt = out.logits[:, -1:].argmax(dim=-1)

        # Drop the first step: it pays the cache-layout costs of the transition
        # out of prefill, which no steady-state step pays.
        steady = steps[1:] or steps
        step_ms = statistics.median(steady)
        rec = {
            "batch": batch,
            "prompt": args.prompt,
            "new": args.new,
            "threads": torch.get_num_threads(),
            "prefill_s": prefill_s,
            "prefill_tok_s": batch * args.prompt / prefill_s,
            "step_ms_median": step_ms,
            "step_ms_all": steps,
            "tok_s_aggregate": batch * 1000.0 / step_ms,
            "tok_s_per_request": 1000.0 / step_ms,
        }
        results.append(rec)
        print(
            f"batch {batch:2d}: step {step_ms:7.0f} ms -> "
            f"{rec['tok_s_aggregate']:5.2f} tok/s aggregate, "
            f"{rec['tok_s_per_request']:5.2f} tok/s per request | "
            f"prefill {rec['prefill_tok_s']:6.1f} tok/s",
            flush=True,
        )

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
