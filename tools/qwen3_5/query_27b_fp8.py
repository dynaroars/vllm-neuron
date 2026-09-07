#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Acceptance query for the FP8 27B server: does it generate, and how fast?

Checks what the plan's acceptance step asks for and can be checked from
outside the server: correct *multi-step* generation (not just one token), TTFT
and per-token decode latency, and determinism across two identical greedy
requests. FP8 weight residency and the absence of cross-host collectives are
properties of the server process and are read from its log, not from here.

Multi-step matters on its own: a decode path that is subtly wrong often still
emits a plausible first token, because that one comes from the prefill graph.

  ./query_27b_fp8.py [--port 8200] [--tokens 32]
"""

import argparse
import json
import time
import urllib.error
import urllib.request


def _is_degenerate(text, min_len=8, distinct_ratio=0.2):
    """True when the output is one character (or a couple) repeated.

    Deliberately crude: this is not a quality metric, it is a check that the
    numerics are not broken. ``' 999999999999...'`` is what a wrong
    quantization path produces, and it passes every structural check --
    right token count, deterministic, plausible latency.
    """
    stripped = "".join(text.split())
    if len(stripped) < min_len:
        return False
    return len(set(stripped)) <= max(1, int(len(stripped) * distinct_ratio))


def post(port, path, payload, timeout=600):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def get(port, path, timeout=30):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout) as r:
        return json.load(r)


def completion(port, model, prompt, tokens, stream=False):
    return post(
        port,
        "/v1/completions",
        {
            "model": model,
            "prompt": prompt,
            "max_tokens": tokens,
            "temperature": 0.0,
            "stream": stream,
        },
    )


def measure_stream(port, model, prompt, tokens):
    """TTFT and decode latency, from a streamed completion."""
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/completions",
        data=json.dumps(
            {
                "model": model,
                "prompt": prompt,
                "max_tokens": tokens,
                "temperature": 0.0,
                "stream": True,
                "return_token_ids": True,
            }
        ).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    ttft = None
    stamps = []
    text = []
    streamed_ids = 0
    chunks = 0
    with urllib.request.urlopen(req, timeout=900) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            # Usage-only chunks contain no choices.
            for choice in chunk.get("choices", []):
                piece = choice.get("text", "")
                ids = choice.get("token_ids")
                if not piece and not ids:
                    continue  # role/finish marker, not a generated token
                if not isinstance(ids, list) or not ids or any(
                    type(i) is not int for i in ids
                ):
                    raise ValueError("Cannot measure token latency: missing integer token IDs")
                # Check each event, not aggregate counts: a two-token event
                # and a text-only event can otherwise cancel each other out.
                if len(ids) != 1:
                    raise ValueError("Cannot measure inter-token latency: multiple tokens in one event")
                now = time.perf_counter()
                if ttft is None:
                    ttft = now - start
                stamps.append(now)
                text.append(piece)
                chunks += 1
                streamed_ids += len(ids)
    if streamed_ids < 2:
        raise ValueError("Cannot measure decode latency: fewer than two token IDs")
    decode = (stamps[-1] - stamps[0]) / (streamed_ids - 1)
    return "".join(text), ttft, decode, chunks, streamed_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8200)
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--prompt", default="The capital of France is")
    args = ap.parse_args()

    models = get(args.port, "/v1/models")
    model = models["data"][0]["id"]
    print(f"model: {model}")

    fails = []

    print("\n== multi-step greedy generation ==")
    out = completion(args.port, model, args.prompt, args.tokens)
    text = out["choices"][0]["text"]
    ntok = out.get("usage", {}).get("completion_tokens")
    print(f"  prompt : {args.prompt!r}")
    print(f"  output : {text!r}")
    print(f"  tokens : {ntok}")
    if not text.strip():
        print("  -> FAIL: empty output")
        fails.append("empty")
    elif ntok is not None and ntok < 2:
        print("  -> FAIL: only one token, decode never ran")
        fails.append("single-token")
    elif _is_degenerate(text):
        # A broken numeric path reaches here, not the branches above: it
        # generates the requested number of tokens, deterministically, at a
        # plausible latency, and they are all the same character. An earlier
        # revision of this script called that a pass.
        print("  -> FAIL: degenerate output (near-single-character repetition)")
        fails.append("degenerate")
    else:
        print("  -> OK")

    print("\n== determinism: two identical greedy requests ==")
    a = completion(args.port, model, args.prompt, args.tokens)["choices"][0]["text"]
    b = completion(args.port, model, args.prompt, args.tokens)["choices"][0]["text"]
    if a == b:
        print("  -> OK (identical)")
    else:
        print(f"  -> FAIL: diverged\n     a={a!r}\n     b={b!r}")
        fails.append("nondeterministic")

    print("\n== latency ==")
    try:
        streamed, ttft, decode, n_chunks, n_ids = measure_stream(
            args.port, model, args.prompt, args.tokens
        )
    except ValueError as exc:
        print(f"  -> FAIL: {exc}")
        fails.append("invalid-token-timing")
    else:
        print(f"  streaming chunks: {n_chunks}")
        print(f"  token ids seen  : {n_ids}")
        print(f"  TTFT            : {ttft * 1000:.0f} ms")
        print(f"  decode/token    : {decode * 1000:.1f} ms  ({1 / decode:.1f} tok/s)")
        print(f"                    (verified: 1 token per event over {n_chunks})")

    print(f"\nRESULT: {'ALL PASS' if not fails else 'FAILURES: ' + ', '.join(fails)}")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
