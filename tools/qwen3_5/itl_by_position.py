#!/usr/bin/env python
"""Per-token generation time as a function of how far into the sequence it is.

The aggregate ``tpot_mean_ms`` hides the only thing that matters over a long
decode: whether the cost per token is flat in KV length or grows with it. And
for a speculative run it hides a second thing -- accepted draft tokens arrive
in the same streamed chunk, so a chunk of three tokens is one decode step,
not three token-times.

Both are handled by reading the per-request ``events`` the benchmark saves:
each event is a chunk with a timestamp and a token count. The interval before
a chunk is one *step*; dividing it by the chunk's token count gives the
amortized per-token time, which is the number to compare against a
non-speculative run's per-token time.
"""

import argparse
import json
import statistics
from pathlib import Path


def load_requests(run_dir: Path) -> list[dict]:
    """Per-request rows, from the per-request files the harness writes."""
    rows = []
    for path in sorted(run_dir.glob("in*_c*_request*.json")):
        rows.append(json.loads(path.read_text()))
    if not rows:
        raise SystemExit(f"no per-request files under {run_dir}")
    return rows


def per_token_times(row: dict) -> list[tuple[int, float]]:
    """``(position, ms)`` for every generated token after the first.

    The first token's time is TTFT, a prefill measurement, so it is excluded:
    mixing it in would charge prefill to the decode curve.
    """
    events = row["events"]
    out: list[tuple[int, float]] = []
    position = events[0]["tokens"]  # tokens already emitted by the first chunk
    for previous, current in zip(events, events[1:]):
        step_ms = 1000.0 * (current["seconds"] - previous["seconds"])
        count = current["tokens"]
        for offset in range(count):
            out.append((position + offset, step_ms / count))
        position += count
    return out


def bucketize(
    samples: list[tuple[int, float]], width: int
) -> list[tuple[int, int, float, float]]:
    """``(start, n, mean_ms, p50_ms)`` per position bucket."""
    buckets: dict[int, list[float]] = {}
    for position, ms in samples:
        buckets.setdefault(position // width * width, []).append(ms)
    rows = []
    for start in sorted(buckets):
        values = sorted(buckets[start])
        rows.append(
            (
                start,
                len(values),
                statistics.mean(values),
                values[len(values) // 2],
            )
        )
    return rows


def steps_and_acceptance(rows: list[dict]) -> tuple[int, int, float]:
    """Decode steps, tokens, and tokens per step -- measured, not derived.

    Counting chunks is what makes the acceptance length here independent of
    the server's own metrics: a step is a chunk.
    """
    steps = sum(len(r["events"]) - 1 for r in rows)
    tokens = sum(sum(e["tokens"] for e in r["events"][1:]) for r in rows)
    return steps, tokens, (tokens / steps if steps else float("nan"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", help="label=path/to/run directories")
    parser.add_argument("--bucket", type=int, default=1024)
    args = parser.parse_args()

    for spec in args.runs:
        label, _, path = spec.partition("=")
        rows = load_requests(Path(path or label))
        samples = [s for r in rows for s in per_token_times(r)]
        steps, tokens, per_step = steps_and_acceptance(rows)
        all_ms = sorted(ms for _, ms in samples)

        print(f"\n=== {label} ===")
        print(
            f"requests {len(rows)}, decode steps {steps}, tokens {tokens}, "
            f"tokens/step {per_step:.3f}"
        )
        print(
            f"per-token ms: mean {statistics.mean(all_ms):.2f}  "
            f"p50 {all_ms[len(all_ms) // 2]:.2f}  "
            f"p95 {all_ms[int(len(all_ms) * 0.95)]:.2f}"
        )
        print(f"  ms/step mean {statistics.mean(all_ms) * per_step:.2f}")
        print(f"  {'position':>10} {'n':>6} {'mean ms':>9} {'p50 ms':>9}")
        for start, count, mean_ms, p50 in bucketize(samples, args.bucket):
            print(f"  {start:>10} {count:>6} {mean_ms:>9.2f} {p50:>9.2f}")


if __name__ == "__main__":
    main()
