# Qwen3.8-27B FP8 compact-cache diagnostic (2026-09-09)

## Scope

This follows the NEFF comparison in
`qwen3-8-27b-fp8-neff-comparison-2026-09-09.md`. The deployed configuration is
fixed at TP=4, PP=1, batch one, 32K context, FP8 weights, BF16 activations and
the production cache layouts.

The scheduler can address `[1, 1, 1, 41]` cache blocks per request across the
four hybrid groups. vLLM permanently removes block 0 from the free list as the
null block. The bounded control therefore uses 45 allocator blocks: 44 live
request blocks plus the null block. An override of 44 would provide only 43
live blocks and cannot safely reach the configured maximum sequence length.

## Experiments

| Variant | Scheduler pool | Per-layer physical extents | Purpose |
|---|---:|---|---|
| deployed baseline | 92 | every layer receives all 92 pages | retained reference |
| bounded control | 45 | every layer receives all 45 pages | test whether latency follows alias extent |
| compact allocation | 92 | `[2, 2, 2, 42]` pages by group | retain scheduler headroom while removing per-layer full-pool aliases |

The compact path maintains a stable mapping from scheduler block IDs to each
group's physical pages. Host block tables remain scheduler-owned. Only the
device block table and write slot mapping are translated. A mapping survives
request-row movement while its scheduler block is live and is recycled only
after that block disappears. Physical block 0 remains the padding/null page.
Prefix caching is rejected for this path because cached blocks can remain live
after disappearing from the worker's active block tables; the production run
already disables prefix caching.

## Results

The completed measurements are recorded below.

### Latency and NEFF footprint

| Measurement | 92-page baseline | 45-page control | compact, 92 scheduler IDs | reproduction |
|---|---:|---:|---:|---:|
| warmed serving TPOT | 230.594 ms | 233.276 ms | **143.485 ms** | n/a |
| incremental standalone NEFF time | 242.05 ms | 232.56 ms | **100.00 ms** | 173.08 ms |
| NEFF file size | 64.71 MB | 65.85 MB | **57.70 MB** | 48.18 MB |
| input bytes/rank | 14.183 GB | 11.719 GB | **9.989 GB** | 9.300 GB |
| output bytes/rank | 4.824 GB | 2.360 GB | **0.630 GB** | 0.577 GB |

The standalone values are `(40-execution wall - one-execution wall) / 39`
from `neuron-explorer --disable-profile`. They include explorer/runtime
overhead and are useful as an A/B, not as an absolute device duration.

The 45-page control reduces NEFF IO and improves the standalone estimate by
9.49 ms, but serving TPOT is 2.68 ms (1.16%) slower. Pool extent alone is not
causal. Compact per-group backing changes the compiler plan materially and
reduces serving TPOT by **87.11 ms (37.78%)**. This recovers most of the
previously unexplained 116.5 ms.

### Alias extents

| Alias output (each layer) | baseline | 45-page control | compact | reproduction |
|---|---:|---:|---:|---:|
| GDN raw state, 48 outputs | 75.366 MB | 36.864 MB | **1.638 MB** | 0.817 MB in two logical outputs |
| attention K or V, 32 outputs | 37.683 MB | 18.432 MB | **17.203 MB** | 16.777 MB |

The compact GDN extent is two 819,200-byte pages: one live page and one null
page. Each attention alias is 42 409,600-byte pages: 41 live pages and one
null page. These are the required batch-one extents rather than copies of the
92-page allocator pool.

### Compiler partition and spill plan

| Per-LNC-half metric | baseline | 45-page control | compact |
|---|---:|---:|---:|
| model code | 78.286 / 94.124 MB | 74.537 / 100.952 MB | **70.760 / 83.432 MB** |
| total NEFF runtime allocation | 179.296 / 278.951 MB | 166.319 / 231.155 MB | **154.940 / 212.616 MB** |
| shared scratch | 0 / 256 MB | 0 / 192 MB | **0 / 64 MB** |
| spill-ring transfer bytes | 86.9 MB / 17.91 GB | 19.0 MB / 0.895 GB | **20.5 MB / 0.341 GB** |

The compact plan cuts the heavy-half spill transfer plan by 98.1%, shared
scratch by 75%, and the code imbalance from 15.84 MB to 12.67 MB. Spill-ring
descriptor counts remain high (about 2.16/2.33 million on one half and
3.63/3.79 million on the other), but their encoded transfers are much smaller.

The low-overhead `neuron-monitor` repeat measured 143.530 ms TPOT, only
0.045 ms (0.032%) above the mean unmonitored result. System monitoring does
not materially perturb this comparison. The known full-model device-profile
capture was not repeated.

## Correctness and acceptance checks

The focused mapper and heterogeneous cache-geometry suite passes 19 tests. It
covers stable identity, block reuse, padded/null slots, distinct pages for
concurrent request rows, capacity failure, and the existing per-group shape
calculations. Device acceptance results:

- A short prompt, padded through the 4096-token prefill bucket, completed and
  transitioned into 64 decode steps twice.
- All 64 greedy token IDs match the 45-page control in both runs. The two
  compact runs also match each other exactly.
- The second fresh request ran after the first was freed, exercising scheduler
  block reuse without state leakage.
- `neuron-monitor` reports 13.25 GiB used on each 24 GiB core after all serving
  graphs are loaded, leaving about 10.75 GiB headroom.
- The emitted aliases have the exact compact extents shown above.
- Spill traffic, LNC imbalance, standalone latency and serving TPOT all improve.

Runtime concurrency cannot be exercised while keeping the required batch-one
compile fixed. The mapper test covers two simultaneous request rows and proves
that their scheduler IDs map to distinct physical pages. A batch-two device
run remains necessary before enabling this path in a batch-two deployment.

## Artifacts

- `/mnt/s3/fs2/data/qwen38-block45/`: two token captures and the bounded NEFF,
  IO manifest, load log, and one/forty execution timings.
- `/mnt/s3/fs2/data/qwen38-compact92/`: two token captures, idle memory sample,
  compact NEFF, IO manifest, load log, and one/forty execution timings.
