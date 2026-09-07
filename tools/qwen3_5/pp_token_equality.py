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
                # vLLM extension: the *integer* token IDs, not decoded strings.
                "return_token_ids": True,
            }
        ).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)["choices"][0]


class MissingTokenIds(RuntimeError):
    pass


def token_ids(choice):
    """The integer token IDs, or refuse to compare.

    An earlier revision preferred ``logprobs.tokens`` and fell back to the
    whole completion text. Both are *decoded strings*, which is precisely what
    this comparison is supposed to avoid: two different IDs can decode to the
    same string, and the text fallback collapses a 16-token sequence into one
    element, so a single-token divergence inside an otherwise identical
    completion would compare equal. It reported "token equality" while
    comparing neither tokens nor IDs.

    So there is no fallback now. If the server does not return
    ``token_ids``, the comparison is not being made and saying so is the only
    honest option.
    """
    ids = choice.get("token_ids")
    if not ids:
        raise MissingTokenIds(
            "the server returned no 'token_ids'. This comparison is only "
            "meaningful on integer IDs -- decoded strings can hide a "
            "divergence -- so it is refused rather than silently weakened. "
            "Check that the server accepts the 'return_token_ids' extension."
        )
    if not all(isinstance(i, int) for i in ids):
        raise MissingTokenIds(f"expected integer token IDs, got {ids[:4]!r}")
    return list(ids)


def collect(port, tokens):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=30) as r:
        model = json.load(r)["data"][0]["id"]
    out = {}
    for prompt in PROMPTS:
        choice = completion(port, model, prompt, tokens)
        ids = token_ids(choice)
        out[prompt] = {"ids": ids, "text": choice.get("text", "")}
        print(f"  {prompt!r:34} -> {len(ids)} ids {ids[:6]}...")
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

    # A baseline written by the earlier revision holds decoded strings, and
    # comparing those against integer IDs would report every prompt as
    # differing -- or, worse, a strings-vs-strings comparison would silently
    # pass while proving less than it claims. Refuse it by name.
    stale = [
        p
        for p, v in base.items()
        if not all(isinstance(i, int) for i in v.get("ids", []))
    ]
    if stale:
        print(
            f"\nthe baseline in {args.compare} holds decoded strings, not "
            "integer token IDs -- it was written before this script required "
            "them. Re-record it against the PP=1 server."
        )
        return 2

    fails = []
    print()
    for prompt in PROMPTS:
        a, b = base.get(prompt, {}), got.get(prompt, {})
        if a.get("ids") and a.get("ids") == b.get("ids"):
            print(f"  MATCH    {prompt!r}  ({len(b['ids'])} ids)")
        else:
            print(f"  DIFFER   {prompt!r}")
            print(f"     baseline ids: {a.get('ids')}")
            print(f"     this run ids: {b.get('ids')}")
            print(f"     baseline: {a.get('text')!r}")
            print(f"     this run: {b.get('text')!r}")
            fails.append(prompt)

    print(f"\nRESULT: {'ALL MATCH' if not fails else f'{len(fails)} DIFFER'}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
