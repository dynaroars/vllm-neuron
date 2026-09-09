# SPDX-License-Identifier: Apache-2.0
"""Compare an MTP run against the same workload without MTP.

The acceptance criterion for speculative decoding is not a throughput number.
It is that the throughput number came for free: under greedy sampling the
speculative run must emit **the same tokens** as the non-speculative one,
because rejection sampling makes the target the arbiter of every token it
emits. A faster run that drifts is not a faster run, it is a broken one -- and
for this hybrid target the most likely way to break it (leaving recurrent state
conditioned on rejected tokens) produces fluent output rather than an error.

So this reports two things side by side, and refuses to call a benchmark a
success on the strength of the second alone:

1. **token identity**, per request, from the ``token_ids`` that
   ``benchmark_throughput.py`` records;
2. **the deltas** in TTFT, inter-token latency, output throughput, and the
   MTP acceptance rate read out of the server's own metrics.

Usage::

    python tools/qwen3_5/compare_mtp_runs.py \\
      --mtp results/k2 --baseline results/k0 --output results/comparison.json
"""

import argparse
import json
import pathlib
import sys


def _load(root: pathlib.Path) -> dict:
    summary = json.loads((root / "summary.json").read_text())
    requests = {}
    for path in sorted(root.glob("in*_c*_request*.json")):
        row = json.loads(path.read_text())
        requests[(row["input_tokens"], row["request"])] = row
    return {"root": str(root), "summary": summary, "requests": requests}


def _spec_metrics(root: pathlib.Path) -> dict:
    """Acceptance counters from the server's Prometheus text, if present.

    vLLM exposes ``vllm:spec_decode_num_drafts`` /
    ``num_draft_tokens`` / ``num_accepted_tokens``. Absent counters are
    reported as absent rather than as zero: "no acceptance data" and "nothing
    was accepted" are very different findings, and conflating them would let a
    completely non-functional draft look like a poor one.
    """
    path = root / "metrics_after.txt"
    if not path.exists():
        return {"available": False, "reason": "metrics_after.txt missing"}
    wanted = {
        "vllm:spec_decode_num_drafts": "drafts",
        "vllm:spec_decode_num_draft_tokens": "draft_tokens",
        "vllm:spec_decode_num_accepted_tokens": "accepted_tokens",
    }
    found = {}
    for line in path.read_text().splitlines():
        if line.startswith("#"):
            continue
        for prefix, key in wanted.items():
            if line.startswith(prefix + "{") or line.startswith(prefix + " "):
                try:
                    found[key] = found.get(key, 0.0) + float(line.rsplit(" ", 1)[1])
                except ValueError:
                    pass
    if not found:
        return {"available": False, "reason": "no spec_decode counters exported"}
    out = {"available": True, **found}
    if found.get("draft_tokens"):
        out["acceptance_rate"] = found.get("accepted_tokens", 0.0) / found["draft_tokens"]
    if found.get("drafts"):
        out["accepted_per_draft_step"] = (
            found.get("accepted_tokens", 0.0) / found["drafts"]
        )
    return out


def _compare_tokens(mtp: dict, base: dict) -> dict:
    """Per-request token identity, and where the first divergence is.

    Reporting the *index* of a divergence matters: a mismatch at token 0 is a
    different prompt or sampling setting, while a mismatch deep in the stream
    is the state-commit failure this whole mechanism exists to prevent.
    """
    shared = sorted(set(mtp["requests"]) & set(base["requests"]))
    only_mtp = sorted(set(mtp["requests"]) - set(base["requests"]))
    only_base = sorted(set(base["requests"]) - set(mtp["requests"]))
    rows = []
    for key in shared:
        a = mtp["requests"][key]["token_ids"]
        b = base["requests"][key]["token_ids"]
        first = next(
            (i for i, (x, y) in enumerate(zip(a, b)) if x != y),
            None if len(a) == len(b) else min(len(a), len(b)),
        )
        rows.append(
            {
                "input_tokens": key[0],
                "request": key[1],
                "mtp_tokens": len(a),
                "baseline_tokens": len(b),
                "identical": first is None,
                "first_divergence_index": first,
            }
        )
    return {
        "compared_requests": len(rows),
        "unmatched_mtp_requests": [list(k) for k in only_mtp],
        "unmatched_baseline_requests": [list(k) for k in only_base],
        "all_identical": bool(rows) and all(r["identical"] for r in rows),
        "requests": rows,
    }


def _compare_summaries(mtp: dict, base: dict) -> list[dict]:
    def key(row):
        return (row["input_tokens_per_request"], row["client_concurrency"])

    baseline = {key(r): r for r in base["summary"]}
    out = []
    for row in mtp["summary"]:
        other = baseline.get(key(row))
        if other is None:
            continue

        def ratio(field, lower_is_better):
            a, b = row.get(field), other.get(field)
            if a is None or b is None or not b:
                return None
            change = a / b
            return {
                "mtp": a,
                "baseline": b,
                "ratio": change,
                "better": (change < 1) if lower_is_better else (change > 1),
            }

        out.append(
            {
                "input_tokens": row["input_tokens_per_request"],
                "concurrency": row["client_concurrency"],
                "output_tokens_per_s": ratio("output_tokens_per_s", False),
                "tpot_mean_ms": ratio("tpot_mean_ms", True),
                "ttft_p50_s": ratio("ttft_p50_s", True),
                "e2e_p50_s": ratio("e2e_p50_s", True),
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mtp", required=True, help="result dir of the K>0 run")
    parser.add_argument("--baseline", required=True, help="result dir of the K=0 run")
    parser.add_argument("--output")
    args = parser.parse_args()

    mtp = _load(pathlib.Path(args.mtp))
    base = _load(pathlib.Path(args.baseline))

    report = {
        "mtp_run": mtp["root"],
        "baseline_run": base["root"],
        "token_identity": _compare_tokens(mtp, base),
        "performance": _compare_summaries(mtp, base),
        "mtp_spec_metrics": _spec_metrics(pathlib.Path(args.mtp)),
        "baseline_spec_metrics": _spec_metrics(pathlib.Path(args.baseline)),
    }

    text = json.dumps(report, indent=2)
    if args.output:
        pathlib.Path(args.output).write_text(text)
    print(text)

    identity = report["token_identity"]
    if not identity["all_identical"]:
        bad = [r for r in identity["requests"] if not r["identical"]]
        print(
            f"\nFAIL: {len(bad)} of {identity['compared_requests']} requests "
            "diverged under greedy sampling. MTP must not change the output.",
            file=sys.stderr,
        )
        for row in bad[:5]:
            print(
                f"  in{row['input_tokens']} request {row['request']}: first "
                f"difference at token {row['first_divergence_index']}",
                file=sys.stderr,
            )
        raise SystemExit(1)
    print(
        f"\nPASS: {identity['compared_requests']} requests token-identical "
        "between MTP and no-MTP."
    )


if __name__ == "__main__":
    main()
