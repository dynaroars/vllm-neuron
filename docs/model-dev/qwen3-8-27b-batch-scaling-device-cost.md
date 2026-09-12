# Where batch 8 loses its 662 ms: GDN fragments its DMA

Measured 2026-09-12 on one `trn2.3xlarge`, TP=4, PP=1, 4096-token window. Raw
data under `/mnt/s3/fs2/data/qwen38-batch-device/` (latency) and
`/mnt/s3/fs2/data/qwen38-batch-traffic/` (NEFF/NTFF profiles).

**Headline: the batch-8 penalty is ~97% Gated DeltaNet, it is intrinsic to the
kernels rather than to serving, and it is not a bandwidth problem. Weight reads
are properly shared (1.10x for 8x the rows) and total DMA bytes barely move
(1.02x) — but the *number* of DMA transfers grows 7.8x while average transfer
size collapses from 12.8 KB to 1.7 KB. GDN's decode path serializes over batch
rows into tiny transfers and becomes issue-bound, not bandwidth-bound.**

## Controls

Every run allocates its KV pool and GDN state caches for `capacity_rows=8`
regardless of the active batch, and uses the same 4096-token context. **A
batch-1 and batch-8 pair therefore differ only in how many rows are live** —
not in cache capacity, block count, or window. The serving numbers they are
compared against came from one server with `num_seqs_buckets:[1,8]`, so those
two configurations shared a KV pool as well.

## 1-3. Traffic: weights are shared, and traffic is not the problem

Per TP rank, from `neuron-explorer view --output-format summary-json`
(captured without `--enable-dge-notifs`: at batch 8 the DGE buffer overflows
and the view fails with "DGE packet count exceeds number of DMA trace
entries"):

| | GDN b1 | GDN b8 | ratio | | attention b1 | attention b8 | ratio |
|---|---:|---:|---:|---|---:|---:|---:|
| **device exec time** | 1.82 ms | 15.16 ms | **8.33x** | | 0.51 ms | 0.67 ms | **1.32x** |
| **HBM read bytes** | 126.9 MB | 140.1 MB | **1.10x** | | 130.0 MB | 175.1 MB | 1.35x |
| **HBM write bytes** | 0.88 MB | 7.07 MB | **8.00x** | | 20.3 MB | 20.7 MB | 1.02x |
| **spill/reload bytes** | 41.0 KB | 368.6 KB | **9.00x** | | 11.1 MB | 11.3 MB | 1.02x |
| **DMA transfer count** | 5,255 | 41,090 | **7.82x** | | 153 | 143 | **0.93x** |
| **DMA total bytes** | 67.1 MB | 68.6 MB | **1.02x** | | 67.3 MB | 70.1 MB | 1.04x |
| **avg DMA transfer** | 12,764 B | **1,670 B** | **0.13x** | | 439.8 KB | 490.3 KB | 1.11x |
| **memory-bandwidth util** | 9.7% | **1.35%** | 0.14x | | 39.2% | 39.3% | 1.00x |

Taking the three questions in order:

**Do eight rows share weight reads? Yes.** GDN HBM reads rise only **1.10x**
for 8x the rows, and `inputs_and_weights_size_bytes` is identical to four
significant figures (1.385e8 both). Weight streaming is amortised exactly as
intended. **This is not the cause.**

**Does cache movement explain the increase? No.** GDN HBM writes scale
**8.00x** — precisely linear, which is what a per-row recurrent state
writeback should do, so the state path is behaving correctly. But the absolute
increase is **6.2 MB**. Against the ~1.3 TB/s this part has available that is
microseconds of work, and the step grew by **13.3 ms**. Correct scaling, three
orders of magnitude too small to matter.

**Does batch 8 get a worse compiler memory plan? Marginally, and irrelevantly.**
Spill/reload grows **9.0x** and spill/save **9.07x** — slightly faster than
batch, so the plan does degrade a little. But 41 KB becomes 369 KB. The entire
spill increase is 0.33 MB. **Not the cause.** (Note attention spills 11 MB,
30x more than GDN, and scales fine — spill volume alone predicts nothing.)

### What it actually is

The pair that matters is **DMA transfer count 7.82x against DMA total bytes
1.02x**. GDN at batch 8 moves the same bytes in **7.8x as many transfers**,
each **1,670 bytes** instead of 12,764. Memory-bandwidth utilisation collapses
from 9.7% to 1.35%: the device is not moving more data, it is spending its time
on transfer overhead for descriptors far too small to amortise it.

Attention is the control, and it is unambiguous: its transfer count *falls*
slightly (0.93x), its average transfer stays near half a megabyte, its
bandwidth utilisation is unchanged at 39%, and its time grows only 1.32x.

**So the GDN decode path is serializing over batch rows** — issuing per-sequence
work at per-sequence granularity rather than batching eight rows into one
transfer. It is issue/latency-bound on tiny DMAs. That is a kernel structure
problem, and it is fixable in principle without touching bandwidth, cache
capacity, or the compiler's memory plan.

## 4. Which component accounts for the extra 662 ms

Probe wall-clock latency, same controls:

| probe | batch 1 | batch 8 | ratio |
|---|---:|---:|---:|
| GDN layer | 6.65 ms | 20.71 ms | **3.11x** |
| attention layer | 5.41 ms | 6.67 ms | **1.23x** |

Wall clock carries ~5-6 ms of fixed per-call harness overhead (dispatch, IPC to
four workers, I/O), which the device-time column above strips out. Using
measured **device** time over the real architecture (48 GDN + 16 attention):

| | batch 1 | batch 8 | increase |
|---|---:|---:|---:|
| 48 GDN layers | 87.4 ms | 727.7 ms | **+640 ms** |
| 16 attention layers | 8.2 ms | 10.7 ms | +3 ms |
| **model device total** | **95.6 ms** | **738.6 ms** | +643 ms |
| serving, measured | 153.4 ms | 815.3 ms | +662 ms |

**GDN accounts for 99.6% of the device-time increase, and 640 of the 662 ms
the real server loses.** Attention contributes 3 ms. The MLP is inside both
layer types and is not isolated separately, but it cannot be the culprit: the
two layer types carry identical MLPs and only one of them degrades.

## 5. Probe versus serving: the defect is in the kernels

| | batch 1 | batch 8 | ratio |
|---|---:|---:|---:|
| probe device sum | 95.6 ms | 738.6 ms | **7.73x** |
| serving, measured | 153.4 ms | 815.3 ms | **5.31x** |
| difference (serving overhead) | 57.8 ms | 76.7 ms | |

The probe runs bare layers with no scheduler, no sampling, no paged-cache
bookkeeping and one NEFF per probe — and it reproduces the collapse. **The
scaling defect is intrinsic to the kernels; serving integration did not
introduce it.** Serving adds a roughly constant 58-77 ms of its own (it runs
~112 distinct NEFFs and ~34 executions per token), which *dilutes* the ratio
from 7.73x to 5.31x rather than causing it.

That constant is itself worth noting: serving overhead grows only 19 ms from
batch 1 to batch 8, so the scheduler and sampler are not where batching hurts.

## What to do with this

The optimisation target is now specific: **batch the GDN decode path's memory
access so eight rows issue one transfer instead of eight.** The evidence that
this is the right target, rather than bandwidth or capacity:

* weights already amortise correctly (1.10x), so there is nothing to win there;
* the state writeback is already exactly linear (8.00x) and tiny in absolute
  terms;
* spill is 0.33 MB of the 13.3 ms;
* and the one metric that moves with the damage is average DMA transfer size,
  down 7.6x, with bandwidth utilisation down to 1.35%.

Until that is fixed, **batch 8 buys 1.51x aggregate throughput on Neuron where
a CPU gets 7.25x** (see `qwen3-8-27b-serving-b1-b8-cpu-vs-neuron.md`), and the
Neuron-vs-CPU advantage falls from 9.0x at batch 1 to 1.9x at batch 8. The
batching weakness, not raw speed, is what closes that gap.

## Reproducing

```bash
# Latency sweep: 4 configurations, identical cache capacity and context
tools/qwen3_5/sweep_batch_device.sh 4096 /mnt/s3/fs2/data/qwen38-batch-device

# Traffic: emit NEFF/NTFF via the NRT inspect path, one per probe+batch
tools/qwen3_5/profile_batch_traffic.sh gdn 1 4096
tools/qwen3_5/profile_batch_traffic.sh gdn 8 4096

# The model NEFF is the largest in the inspect tree; it contains TP=4
# collectives, so a standalone capture needs the collectives options or it
# exits 0 and silently writes nothing.
neuron-explorer capture -n <model.neff> -s out.ntff \
  --collectives-worker-start-id=0 --collectives-worker-count=4 -r 4 -i 0
neuron-explorer view --output-format summary-json -n <model.neff> -s out_rank_0.ntff
```

Two traps worth keeping:

* **`--enable-dge-notifs` breaks the batch-8 view.** The DGE buffer overflows
  and `view` emits "DGE packet count exceeds number of DMA trace entries"
  instead of JSON. Capture without it when comparing batches, and capture
  *both* sides the same way.
* **The NRT inspect dump does not trace the model graph.** It wrote an NTFF for
  a 2.7 KB auxiliary graph while the 1.1 MB model NEFF got none. Use
  `neuron-explorer capture` against the model NEFF explicitly rather than
  trusting whichever trace the ring buffer happens to keep.
