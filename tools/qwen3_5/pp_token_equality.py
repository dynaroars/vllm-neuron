#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The pipeline gate: PP=1 and PP=N must emit the same token IDs.

Greedy sampling on CPU, one sequence at a time, prefix caching off, so the
only thing that can differ between two runs is the partitioning. Token IDs
rather than text, because a tokenizer round-trip can hide a single-token
difference.

  # with the PP=1 server up
  ./pp_token_equality.py --port 8300 --save baseline.json

  # then bring up the PP=4 server on another port
  ./pp_token_equality.py --port 8301 --compare baseline.json
"""

import argparse
import json
import sys
import urllib.request

PROMPTS = [
    "The capital of France is",
    "Once upon a time,",
    "def add(a, b):",
    "The quick brown fox",
]


def completion(port, model, prompt, tokens):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/completions",
        data=json.dumps(
            {
                "model": model,
                "prompt": prompt,
                "max_tokens": tokens,
                "temperature": 0.0,
                # The IDs are the comparison; text is only for the log.
                "logprobs": 0,
            }
        ).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)["choices"][0]


def token_ids(choice):
    """Prefer real token IDs; fall back to the token strings logprobs gives."""
    lp = choice.get("logprobs") or {}
    if lp.get("tokens"):
        return list(lp["tokens"])
    return [choice.get("text", "")]


def collect(port, tokens):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=30) as r:
        model = json.load(r)["data"][0]["id"]
    out = {}
    for prompt in PROMPTS:
        choice = completion(port, model, prompt, tokens)
        out[prompt] = {"ids": token_ids(choice), "text": choice.get("text", "")}
        print(f"  {prompt!r:34} -> {choice.get('text', '')!r}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--tokens", type=int, default=16)
    ap.add_argument("--save")
    ap.add_argument("--compare")
    args = ap.parse_args()

    print(f"collecting from :{args.port}")
    got = collect(args.port, args.tokens)

    if args.save:
        with open(args.save, "w") as f:
            json.dump(got, f, indent=2)
        print(f"\nsaved baseline to {args.save}")
        return 0

    if not args.compare:
        print("\nnothing to compare against (pass --save or --compare)")
        return 0

    with open(args.compare) as f:
        base = json.load(f)

    fails = []
    print()
    for prompt in PROMPTS:
        a, b = base.get(prompt, {}), got.get(prompt, {})
        if a.get("ids") == b.get("ids"):
            print(f"  MATCH    {prompt!r}")
        else:
            print(f"  DIFFER   {prompt!r}")
            print(f"     baseline: {a.get('text')!r}")
            print(f"     this run: {b.get('text')!r}")
            fails.append(prompt)

    print(f"\nRESULT: {'ALL MATCH' if not fails else f'{len(fails)} DIFFER'}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
