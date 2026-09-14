#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The concurrency gate: a request's tokens must not depend on its neighbours.

Greedy sampling, so one request's output is a function of its own prompt
alone. Every concurrent continuation must therefore match the serial control
taken on the same compiled server, token ID for token ID. Anything less --
an HTTP 200, plausible-looking prose, matching text after a tokenizer
round-trip -- can hide a cache-lifetime bug that swaps one request's KV pages
under another, so this compares integer IDs and reports the first index where
two runs part company.

  # serial control plus concurrency 1/2/4/8 against one server
  ./concurrent_token_equality.py --port 8300 --tokens 64

  # eight identical 1,024-token prompts, then prompts spanning the 4,096
  # prefill boundary, with staggered arrivals and a second wave for slot reuse
  ./concurrent_token_equality.py --port 8300 --prompt-tokens 1024 \
      --requests 8 --stagger-ms 250 --waves 2
  ./concurrent_token_equality.py --port 8300 --prompt-tokens 4000,4096,4200

Exit status is 0 only if every comparison was actually made and matched.
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

# A fixed word pool: prompts must be reproducible across runs and hosts, and
# long enough that a 4,096-token prompt is not one word repeated (which can
# make a corrupted continuation look plausible).
WORDS = (
    "harbour lantern gravel meridian thistle cobalt furrow parchment "
    "quarry ember lattice sable tundra vellum cinder marlin fathom "
    "juniper obsidian plinth rivulet saffron tempest umber vesper "
    "wicker yarrow zenith alcove bramble citadel dovetail estuary"
).split()


class MissingTokenIds(RuntimeError):
    """The server did not return integer token IDs, so nothing was compared."""


def _post(port, path, payload, timeout=1800):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def model_name(port):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=60) as r:
        return json.load(r)["data"][0]["id"]


def count_tokens(port, model, text):
    """Prompt length in tokens, or None when the server has no /tokenize."""
    try:
        return int(_post(port, "/tokenize", {"model": model, "prompt": text})["count"])
    except (urllib.error.HTTPError, urllib.error.URLError, KeyError, ValueError):
        return None


def make_prompt(port, model, target_tokens, index):
    """A deterministic prompt of about ``target_tokens`` tokens.

    Uses the server's own tokenizer when it exposes /tokenize, so "1,024
    tokens" and "spanning the 4,096-token prefill boundary" mean what they
    say instead of being a word count.
    """
    stride = 1 + index  # a different phase per request, same pool
    words = [WORDS[(i * stride + index) % len(WORDS)] for i in range(target_tokens * 2)]
    prefix = f"Note {index}: "

    def build(n_words):
        return prefix + " ".join(words[: max(1, min(len(words), n_words))])

    text = build(target_tokens)
    measured = count_tokens(port, model, text)
    if measured is None:
        return text, None

    # These words run well over one token each, so step proportionally on the
    # measured tokens-per-word rather than treating a token shortfall as a
    # word shortfall (which zig-zags and lands a hundred tokens out).
    n_words = target_tokens
    best = (abs(measured - target_tokens), text, measured)
    for _ in range(10):
        if measured == target_tokens:
            return text, measured
        per_word = max(measured / max(n_words, 1), 1e-6)
        step = max(1, round(abs(target_tokens - measured) / per_word))
        n_words += step if measured < target_tokens else -step
        n_words = max(1, min(len(words), n_words))
        text = build(n_words)
        measured = count_tokens(port, model, text)
        best = min(best, (abs(measured - target_tokens), text, measured))
        if best[0] <= 1:
            break
    # A whole word is more than one token, so the exact target may not be
    # reachable; the caller prints what was actually measured.
    return best[1], best[2]


def completion(port, model, prompt, tokens):
    choice = _post(
        port,
        "/v1/completions",
        {
            "model": model,
            "prompt": prompt,
            "max_tokens": tokens,
            "temperature": 0.0,
            # vLLM extension: the *integer* token IDs, not decoded strings.
            "return_token_ids": True,
        },
    )["choices"][0]
    ids = choice.get("token_ids")
    if not ids:
        raise MissingTokenIds(
            "the server returned no 'token_ids'. This gate is only meaningful "
            "on integer IDs -- decoded strings can hide a divergence -- so it "
            "is refused rather than silently weakened. Check that the server "
            "accepts the 'return_token_ids' extension."
        )
    if not all(type(i) is int for i in ids):
        raise MissingTokenIds(f"expected integer token IDs, got {ids[:4]!r}")
    return list(ids), choice.get("text", "")


def run_wave(port, model, prompts, tokens, concurrency, stagger_ms):
    """Submit ``prompts`` at ``concurrency``, returning ids/text per index.

    A failed request is recorded as an error rather than dropped: a missing
    request ID is a failure of the gate, not an absence of evidence.
    """
    results: dict[int, dict] = {}

    def one(index):
        if stagger_ms:
            time.sleep(index * stagger_ms / 1000.0)
        started = time.monotonic()
        try:
            ids, text = completion(port, model, prompts[index], tokens)
            return index, {"ids": ids, "text": text, "s": time.monotonic() - started}
        except Exception as exc:  # noqa: BLE001 - reported, not swallowed
            return index, {"error": f"{type(exc).__name__}: {exc}"}

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        for index, result in pool.map(one, range(len(prompts))):
            results[index] = result
    return results


def compare(label, control, got, num_prompts):
    """Report per-request equality; return the list of failures."""
    fails = []
    for index in range(num_prompts):
        base = control.get(index, {})
        this = got.get(index, {})
        if "error" in this:
            print(f"  FAIL   req {index}: {this['error']}")
            fails.append(index)
            continue
        if "ids" not in base:
            print(f"  FAIL   req {index}: no control token IDs to compare against")
            fails.append(index)
            continue
        a, b = base["ids"], this["ids"]
        if a == b:
            print(f"  match  req {index}: {len(b)} ids")
            continue
        first = next(
            (i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b))
        )
        print(f"  DIFFER req {index}: first divergence at generated token {first}")
        print(f"     control : {a[max(0, first - 3):first + 4]}")
        print(f"     {label:<8}: {b[max(0, first - 3):first + 4]}")
        print(f"     control len {len(a)}, this run len {len(b)}")
        print(f"     control text : {base.get('text', '')[:160]!r}")
        print(f"     this run text: {this.get('text', '')[:160]!r}")
        fails.append(index)
    return fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--tokens", type=int, default=64, help="greedy tokens to generate")
    ap.add_argument(
        "--prompt-tokens",
        default="1024",
        help="comma-separated prompt lengths in tokens; each is a separate case",
    )
    ap.add_argument("--requests", type=int, default=8)
    ap.add_argument(
        "--concurrency",
        default="1,2,4,8",
        help="comma-separated concurrency levels to check against the control",
    )
    ap.add_argument(
        "--identical",
        action="store_true",
        help="send the same prompt for every request (all outputs must agree too)",
    )
    ap.add_argument(
        "--stagger-ms",
        type=int,
        default=0,
        help="delay between arrivals, to land requests mid-decode",
    )
    ap.add_argument(
        "--waves",
        type=int,
        default=1,
        help="repeat each concurrency level N times, to reuse freed slots",
    )
    ap.add_argument("--save", help="write the control and results to this JSON file")
    args = ap.parse_args()

    try:
        model = model_name(args.port)
    except (urllib.error.URLError, OSError) as exc:
        print(f"no server answering on :{args.port} ({exc}); nothing was compared")
        return 2
    lengths = [int(v) for v in args.prompt_tokens.split(",") if v.strip()]
    levels = [int(v) for v in args.concurrency.split(",") if v.strip()]
    print(f"server :{args.port} model {model}")

    report = {"model": model, "tokens": args.tokens, "cases": []}
    failures = []

    for target in lengths:
        print(f"\n=== prompt length ~{target} tokens, {args.requests} requests ===")
        prompts, measured = [], []
        for index in range(args.requests):
            text, count = make_prompt(args.port, model, target, 0 if args.identical else index)
            prompts.append(text)
            measured.append(count)
        print(f"  measured prompt tokens: {measured}")

        print("  serial control (concurrency 1, no stagger)")
        control = run_wave(args.port, model, prompts, args.tokens, 1, 0)
        missing = [i for i in range(args.requests) if "ids" not in control.get(i, {})]
        if missing:
            for i in missing:
                print(f"  FAIL   control req {i}: {control.get(i, {}).get('error')}")
            failures.append((target, "control", missing))
            continue
        for index in range(args.requests):
            print(f"    req {index}: {len(control[index]['ids'])} ids")

        if args.identical:
            # Identical prompts under greedy sampling must give identical
            # continuations even in the control; if not, nothing below means
            # anything.
            distinct = {tuple(control[i]["ids"]) for i in range(args.requests)}
            if len(distinct) != 1:
                print(f"  FAIL   control: identical prompts gave {len(distinct)} "
                      "distinct continuations")
                failures.append((target, "control-identical", []))

        case = {"prompt_tokens": target, "measured": measured, "runs": {}}
        case["control"] = {i: control[i]["ids"] for i in control if "ids" in control[i]}

        for level in levels:
            for wave in range(args.waves):
                label = f"c{level}" + (f"/w{wave + 1}" if args.waves > 1 else "")
                stagger = args.stagger_ms
                print(
                    f"  {label}: concurrency {level}, wave {wave + 1}, "
                    f"stagger {stagger}ms"
                )
                got = run_wave(
                    args.port, model, prompts, args.tokens, level, stagger
                )
                fails = compare(label, control, got, args.requests)
                case["runs"][label] = {
                    i: got[i].get("ids", got[i].get("error"))
                    for i in sorted(got)
                }
                if fails:
                    failures.append((target, label, fails))

        report["cases"].append(case)

    if args.save:
        with open(args.save, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nwrote {args.save}")

    print()
    if failures:
        for target, label, fails in failures:
            print(f"RESULT: FAIL prompt~{target} {label} requests {fails}")
        return 1
    print(
        f"RESULT: PASS -- concurrency {levels} match the serial control on "
        f"prompt lengths {lengths} ({args.requests} requests, {args.tokens} "
        f"greedy tokens, {args.waves} wave(s))"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
