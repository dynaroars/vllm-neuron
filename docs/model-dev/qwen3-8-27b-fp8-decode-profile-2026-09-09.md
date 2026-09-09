# Qwen3.8-27B FP8 warmed decode profile: TP4, PP1, batch 1

Measured 2026-09-09 on `trn2.3xlarge` with the real
`/mnt/s3/fs2/weights/Qwen3.8-27B-FP8` checkpoint, a 32768-token compiled
window, TP=4, PP=1, batch=1, BF16 activations, FP8 MLP/QKV weights, synchronous
scheduling, and the TorchNeuron Native stack. Raw data is in
`/mnt/s3/fs2/data/qwen38-decode-profile-next/`.

## Selected interval and profiler overhead

The selected request produced exactly 64 one-token SSE events. The 63 complete
inter-token intervals ran from wall timestamp `1788927213326778513` through
`1788927227854174048` ns. Mean TPOT was 230.594 ms (min 228.987, max
235.305 ms). Prefill, graph extraction, compilation, and warmup precede this
interval and are excluded.

System-only NRT tracing measured 231.0 ms/token in the immediately preceding
warmed numerical/determinism check, versus 230.7--231.0 ms without profiling.
Its overhead is below measurement noise. Enabling device and system tracing
together is not usable: it changes the cache key, requires profile-specific
prefill and decode compilation, reserves about 2.55 GiB of profiler buffers per
core, then failed a 64-token request with `NRT_RESOURCE` followed by the
60-second execution timeout. That failed run is retained under `run1/`.

## Critical-path breakdown

Durations below collapse the two LNC2 physical-core records for each logical
execution and take the maximum across the four TP ranks. They therefore do not
sum overlapping engine records.

| Region | Per token | Interpretation |
| --- | ---: | --- |
| Main decode NEFF `module.neff_51fe02ba3952eb876127490b89c460af` | 221.229 ms mean, 222.813 ms max | The full 64-layer decode graph and its nested kernels/collectives |
| Remaining 16 logical NEFF submissions | <0.2 ms combined device work | Small runtime/helper graphs; none is individually material |
| Host work and gaps | about 9.365 ms | TPOT minus the cross-rank main-NEFF critical path |
| End-to-end TPOT | 230.594 ms | 63 measured inter-token intervals |

The main NEFF starts differ across ranks by 1.516 ms on average, but their ends
differ by only 0.002 ms on average (0.009 ms worst). The later ranks do less
elapsed work and converge at the same completion boundary. There is no
persistent slow rank.

## NEFF identity and invocation count

Each token has 17 logical NRT model submissions per rank: one main decode NEFF,
four helper identities invoked once, and four helper identities invoked three
times. LNC2 reports every logical submission on two physical cores, yielding
34 physical `nc_exec_running` records per token.

This reconciles the earlier `34 x 6.8 ms` discrepancy. The arithmetic average
mixed one roughly 220.5 ms execution with 32 executions lasting only about
7--36 microseconds, and counted every logical invocation twice. It did not
describe 34 serial regions of similar duration. In the same measured interval,
the main NEFF alone accounts for about 221.2 ms of the 230.6 ms critical path.

The rank-level identity, count, and duration table is retained as
`run2-system/neff-by-rank.json`.

## Operation and layer mapping

The dominant NEFF is the outer, complete decode graph: all 64 decoder layers,
including 48 GDN layers, 16 full-attention layers, FP8 MLP paths, projections,
and the TP collectives. It is one runtime identity rather than one NEFF per
layer. The compiler command linked five subgraphs per LNC half (`sg00` through
`sg04`), but NRT exposes them as the one dominant model identity.

A retained matching-shape Native StableHLO graph contains 4221 `dot_general`,
483 conversions, 1837 transposes, 20750 reshapes, 5567 dynamic slices, 80
custom calls, 32 all-gathers, and 33 reduce-scatters. These counts establish
that projections/MLPs, GDN and attention custom calls, layout operations, and
collectives coexist inside the dominant boundary. They do not assign elapsed
time to those operations. Device instruction tracing could have supplied that
mapping, but its buffer reservation and runtime timeout invalidate the
combined capture on this 24-GiB/core configuration.

Consequently, the trace supports component probes inside the dominant NEFF;
it does not support attributing the 221 ms to MLP versus GDN versus attention
from system events alone.

## DMA and output traffic

Per rank and per token, NRT records about 170 KiB of host-to-device control and
metadata copy-ins across roughly 230 small transfers. Their summed duration is
about 0.22 ms. Each rank copies out exactly 496640 bytes per token, the full
248320-element BF16 logits row, in about 0.07 ms of DMA time. These events are
small and overlap the main device region; they are not the bottleneck.

The system trace does not expose internal HBM weight reads, layout copies, or
spill/reload bytes. The failed device trace cannot be used to quantify them.
`run2-system/dma-by-rank.json` contains the exact external DMA counts, sizes,
and durations.

## Collectives and rank arrival

The main graph emits 130 `cc_running` events per rank per token. Summed duration
is 1.84--2.64 ms/rank/token, already included in the 221.229 ms main-NEFF
critical path. Across 8190 matched collective instances, rank start skew is
0.012 ms mean, 0.024 ms p95, and 0.047 ms maximum. The critical collective
duration is 0.022 ms mean, 0.034 ms p95, and 0.059 ms maximum.

Communication is therefore a small nested cost, and rank arrival is tightly
aligned. Collective optimization cannot explain or remove the bulk of TPOT.
Exact per-op and cross-rank data is in `collectives-by-rank.json` and
`rank-critical-path.json`.

## Graph boundaries, layouts, and next probes

The important graph-boundary result is that the costly work is already inside
one 221-ms outer NEFF. Runtime fragmentation among the 16 helper submissions is
negligible. Optimization should target operation fusion, layout conversion,
and intermediate materialization *within* the main graph, rather than merging
the small NRT submissions.

The next probes should use the deployed batch-one BF16/FP8 shapes and TP=4
sharding:

1. A complete GDN layer, separating projection, convolution, recurrent update,
   gated normalization, output projection, and reductions. Test fused
   recurrence only after the unfused split identifies recurrence as material.
2. A complete full-attention layer at compiled windows 2048 and 32768, with
   projections and collectives separated from attention. This directly tests
   the earlier approximately 52-ms full-model window estimate.
3. The MLP path with FP8 matmul, activation quantization/scaling, conversions,
   layout changes, and reduction separated, plus a BF16 control if it fits.
4. Four consecutive layers compared with the same layers in the full outer
   graph, to detect internal boundary/layout materialization costs.

Every probe must compare output to the existing BF16/portable oracle, measure
after warmup, and then repeat full-model TPOT after integration. The selected
full-model run passed the existing multi-step, non-degenerate output and greedy
determinism checks before the 64-token capture.

## Reproduction artifacts

- `run2-system/requests/system-profiled-64.json`: token IDs and exact wall and
  monotonic timestamps.
- `run2-system/system.json`: decoded four-rank NRT trace.
- `run2-system/selected-events.json`: events clipped to the selected interval.
- `run2-system/neff-by-rank.json`, `dma-by-rank.json`,
  `collectives-by-rank.json`, and `rank-critical-path.json`: reduced tables.
- `run1/`: failed combined device/system capture, including all four rank
  traces, NEFF copies, runtime errors, and profiler-buffer evidence.
