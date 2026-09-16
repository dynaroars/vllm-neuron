# Qwen3.8-27B FP8: which deployment topology, and what actually costs tokens

## Question

A user reported ~1 token/s. The deployment in front of them was PP=4 x TP=4
across four hosts at a 65,536-token context with eight slots. Is that a
regression, and is PP=4 the right topology?

## Result

Not a regression: 1 tok/s is what a *single* request has always got on that
build. The recorded 5.23 tok/s was aggregate across eight concurrent
requests; per request the same run reports 0.759 tok/s (TPOT 1,318 ms), and
the pre-fix and post-fix runs agree to three decimals.

The pipeline topology turned out not to be the lever. The **context window**
is, and per-host efficiency separates the two topologies far more than
latency does.

## Measurements

Identical workload throughout: 1,024-token prompts, 64 greedy output tokens,
8 requests per point, `tools/qwen3_5/benchmark_throughput.py`.

| Topology | Context | Hosts | Conc | Aggregate tok/s | ms/token | TTFT p50 | tok/s per host |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PP=4 x TP=4 | 65,536 | 4 | 1 | 0.922 | 1,002 | 6.3 s | 0.231 |
| PP=4 x TP=4 | 65,536 | 4 | 8 | 5.226 | 1,319 | 15.0 s | 1.307 |
| PP=1, TP=4 | 16,384 | 1 | 1 | 1.134 | 845 | 3.2 s | 1.134 |
| PP=1, TP=4 | 16,384 | 1 | 2 | 2.144 | 871 | 4.8 s | 2.144 |
| PP=1, TP=4 | 16,384 | 1 | 4 | 3.864 | 924 | 8.0 s | 3.864 |
| PP=1, TP=4 | 16,384 | 1 | 8 | 6.457 | 1,029 | 14.4 s | **6.457** |
| PP=4 x TP=4 | 16,384 | 4 | 1 | 1.150 | 827 | 3.6 s | 0.288 |
| PP=4 x TP=4 | 16,384 | 4 | 2 | 2.187 | 845 | 4.3 s | 0.547 |
| PP=4 x TP=4 | 16,384 | 4 | 4 | 4.322 | 858 | 4.8 s | 1.081 |
| PP=4 x TP=4 | 16,384 | 4 | 8 | **8.060** | 894 | 6.7 s | 2.015 |

Every run used eight scheduler slots and a block pool sized to the window
(681 blocks at 65K, 193 at 16K), so the two context rows differ in window and
pool together — that pair is the knob an operator actually turns.

## What the numbers say

**The context window is the expensive choice, not the pipeline.** Holding
PP=4 fixed and dropping the window from 65K to 16K took per-token latency
from 1,319 ms to 894 and lifted aggregate throughput 54%. The window is a
global decode tax: the decode graph and its block pool are sized for the
window, so every token of every request pays for a 65K window even when the
request is 1K long.

**PP is close to free, and close to pointless, for latency.** At the same
16K window, PP=1 and PP=4 land within ~2% per token (845 vs 827 ms). The
cross-host pipeline hops cost almost nothing. The prediction going in — that
PP=4's four sequential stage hops were responsible for the slow tokens — was
wrong.

**Per host, PP=1 wins by ~3x.** At concurrency 8, PP=4 delivers 8.06 tok/s
using four machines (2.02 each); PP=1 delivers 6.46 on one. Four independent
PP=1 servers behind a load balancer give roughly 25.8 tok/s from the same
hardware, against 8.06 for a single PP=4 deployment.

**PP=4 does scale better within one endpoint.** At concurrency 8 it is 25%
ahead of a single PP=1 server (8.06 vs 6.46) and holds TTFT far better
(6.7 s vs 14.4 s) because four hosts share the prefill. If what matters is
one endpoint under load rather than total cluster output, that is PP=4's
case — along with contexts that do not fit on one host at all.

## Choosing

- **Maximum cluster throughput, context <= 16K:** four PP=1 servers, one per
  host, load-balanced. ~3x the tokens per machine, and one crash takes out
  one server rather than sixteen ranks.
- **One endpoint, heavy concurrency, or a window beyond a single host:**
  PP=4. Use the smallest window the workload truly needs — 16K over 65K was
  worth 32% per token here.
- **Latency for a lone user:** neither topology helps much; see below.

## Untested: the slot count

Every row above is a batch-8 build, and the decode graph computes all eight
rows whether or not they are occupied. That is why one request alone still
sees ~1 tok/s at either topology, and why aggregate scales almost linearly
with concurrency (1.13 -> 6.46 tok/s for 8x the requests) while per-token
latency barely moves. An earlier measurement of this model at *batch 1*
recorded 231 ms/token, so for traffic that is mostly one or two requests at
a time, `SEQS` looks like a larger lever than anything in the PP dimension.
Not measured here.

Artifacts: `/mnt/s3/fs2/data/qwen38-16k-pp1/bench/`,
`/mnt/s3/fs2/data/qwen38-16k-pp4/bench/`,
`/mnt/s3/fs2/data/qwen38-pp4-tp4-65k-b8-fix/bench/`.
