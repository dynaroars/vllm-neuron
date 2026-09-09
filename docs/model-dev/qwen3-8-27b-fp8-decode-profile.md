# Where the 231 ms decode step goes — Qwen3.8-27B FP8, TP=4, PP=1, batch 1, 32K

Measured 2026-09-09 on one `trn2.3xlarge`, continuing from
`qwen3-8-27b-fp8-tp4-pp1-long-context.md`. Raw data under
`/mnt/s3/fs2/data/qwen38-decode-profile/`.

**Headline: the decode step is device-execution bound. The device is busy for
~92% of the inter-token interval, so host work and gaps together can account
for at most ~18 ms of the 231 ms.** The next change belongs in kernels and
graph shape, not in sampling, collectives or scheduling — even removing *all*
host-side work caps the win at 8%.

## The key measurement, and how not to get it wrong

`neuron-monitor`'s per-core `neuroncore_utilization` is the instrument. Two
traps, both hit here:

**Do not average the per-runtime core dictionaries.** Each TP worker is a
separate NRT runtime that reports a dict for all four cores but fills in only
the one it owns; the other three read 0. Averaging the 4x4 grid gives ~22%,
which is exactly `88 / 4` and looks like a plausible "device mostly idle"
answer. It is an artefact. The raw values during steady decode:

```
pid 2621477 cores={'0': 0,     '1': 0,     '2': 88.38, '3': 0}
pid 2621478 cores={'0': 0,     '1': 0,     '2': 0,     '3': 88.33}
pid 2621479 cores={'0': 0,     '1': 88.56, '2': 0,     '3': 0}
pid 2621480 cores={'0': 88.15, '1': 0,     '2': 0,     '3': 0}
```

All four cores are busy. Steady-decode samples alternate between ~88% and
100%, mean ~92%. The counter is trustworthy at the ends: an idle sample reads
0.02%, and it reaches 100% under load.

**Do not use `latency_stats.device_latency`.** It reports p50 ~82 us per
execution, which disagrees with the utilisation figure by nearly two orders of
magnitude and cannot be reconciled with the execution counts below. Whatever
it measures, it is not per-execution wall time on this stack.

## The accounting

At batch 1, 32768-token window, 1024-token prompt, warm, greedy:

| | ms | share | how it was obtained |
|---|---:|---:|---|
| **Device execution** | **~213** | **~92%** | mean per-core utilisation x 231 ms |
| — full-window attention | ~52 | ~23% | window-scaling fit, below |
| — context-independent work | ~161 | ~70% | remainder: weights, MLP, GDN, local collectives |
| **Host + gaps** | **~18** | **~8%** | 231 ms minus device-busy |
| **Total** | **231.0** | | measured TPOT, +-0.5 ms over 4 runs |

Host + gaps is the *ceiling* for everything the question listed on the host
side — input preparation, dispatch, device synchronisation, the 248320-wide
logits transfer, and CPU sampling — taken together. It is not a breakdown of
them, and it does not need to be: no rearrangement of an 18 ms budget changes
a 231 ms step.

### Splitting device time by context

Two independent measurements pin the attention share.

1. **TPOT is identical at 1K and 16K of real KV** — 231.0 ms both, to three
   significant figures (`decode/summary.json`). Decode does not get slower as
   the cache fills, because the graph is compiled once at `max_model_len` and
   every step computes the full window regardless of how much of it is live.
2. **TPOT vs the compiled window**: 181.9 ms at a 2048 window against 231.0 ms
   at 32768. Fitting `cost = a + b*W` gives b ~ 1.6 us per token of window and
   a ~ 179 ms, so the window costs ~52 ms at 32768 and ~3 ms at 2048.

The 2048 point comes from an earlier run at a different context rather than a
controlled A/B, so treat ~52 ms as an estimate with the sign and order right,
not a precise figure. Measurement 1 needs no such caveat and is the one that
matters: **the step pays for the whole window even when the sequence is
short.**

### Shape of the device work

From NRT's own per-second counters (`period` is 1.0 s, `completed` is
per-period, verified rather than assumed):

- steady decode completes **136-170 model executions per second per core**
- at 4.33 tokens/s that is **~34 NEFF executions per token**, averaging
  **~6.8 ms** each
- the model compiles to **112 distinct NEFFs**; the decode step is not one
  fused graph

Self-consistency check: 136 executions x 6.8 ms = 925 ms per second of wall
clock, i.e. ~92% busy — which is what the utilisation counter independently
reports.

## Batch 8: the device was already saturated

Measured at batch 8 / 4096 window (`mon_b8/`):

| | batch 1 (32K) | batch 8 (4K) |
|---|---:|---:|
| decode step | 231 ms | 868 ms |
| per sequence-token | 231 ms | 108 ms |
| executions per step per core | ~34 | ~30 |
| core utilisation | ~92% | ~100% |

Batching 8x costs 3.8x the step time, so per-sequence cost improves **2.1x**,
not 8x. The reason is visible in the utilisation column: **there was no idle
to fill.** Batching helps only by amortising the context-independent work
(weight streaming) across eight sequences; the per-sequence work still scales,
and the device was busy to begin with. Note the two rows differ in window as
well as batch, so 2.1x is the measured end-to-end ratio rather than a clean
batch-only effect.

This also settles the open question left by the throughput benchmark: the
weak batching gain is not a scheduling or bubble problem, it is what
saturation looks like.

## The targeted optimisation: `decode_context_length_buckets`

**Evidence.** Decode always computes the compiled window: identical TPOT at 1K
and 16K of live KV, and ~52 ms of the step attributable to a 32768-token
window that a short conversation never uses. Every request pays it, including
the short ones.

**The change.** Set `decode_context_length_buckets` so short sequences execute
a smaller decode graph. It is deliberately unset in the current script because
it compiles the cartesian product of batch buckets x (context buckets + the
`max_model_len` fallback) — that is a compile-time cost, and with the NEFF
cache warm a restart is now ~12 minutes rather than ~43, which makes a two- or
three-bucket ladder affordable to try.

**Expected win, stated honestly.** Up to ~20% of the step for sequences well
below the window, nothing for sequences near it, and it does not touch the
~161 ms of context-independent work that is the larger share. It is the one
change with direct measured evidence behind it; reducing the 161 ms means
kernel work on the MLP/GDN path and wants its own profile.

**What not to do first.** On-device sampling looks attractive — it would
remove a 248320-wide logits transfer and a host sync per token — but the host
budget is only ~18 ms total, so it cannot pay for more than 8%. It is also
currently broken on this build: `on_device_sampling_config={"all_greedy":true}`
fails graph extraction with
`Dynamo failed to run FX node with fake tensors: _maybe_view_chunk_cat` on the
4096 prefill bucket.

## Profiling method and its overhead

**Overhead is 0.2%**: 231.16 ms with NRT capture active vs 230.71 ms without.
The trace does not distort what it measures.

Getting a real capture needed two fixes, both silent failures:

1. **The in-repo `/start_profile` hook does not work here.** `NeuronProfiler`
   calls `torch.classes.neuron.Runtime()`, which torch-neuronx 2.34 does not
   register (`torch.classes.neuron` exposes only `name`). The worker logs
   `Failed to start profiler: Tried to instantiate class 'neuron.Runtime'`,
   **the endpoint still returns 200 OK**, and the output directory stays
   empty. An overhead number taken this way compares two unprofiled runs — as
   an earlier revision of this measurement did.
2. **Do not set `NEURON_RT_INSPECT_EVENT_FILTER_NC`.** Each TP worker sees one
   core in its own numbering, so pinning it to 0 is valid only in rank 0 and
   kills the others at startup with
   `Requested capture for NC 0, but it is not visible`.

The working path is `PROFILE=2` in `serve_27b_fp8_tp4_65k.sh`, which sets the
`NEURON_RT_INSPECT_*` family directly. It yields per-NEFF device profiles
(readable with `neuron-explorer view --output-format=summary-json`) but no
system-level trace, so the per-execution timeline above comes from
`neuron-monitor` counters rather than from the NTFF.

## Reproducing

```bash
CTX=32768 SEQS=1 GMU=0.41 ./tools/qwen3_5/serve_27b_fp8_tp4_65k.sh 8300
# warm first, then measure with neuron-monitor alongside:
#   neuron-monitor -c <1s config> > nmon.jsonl &
#   benchmark_throughput.py --input-lens 1024 --concurrency 1 \
#     --output-len 128 --requests 1 --skip-warmup
# read the RAW per-runtime core dicts, not their mean.
```
