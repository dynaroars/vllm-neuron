# Where the decode step goes: model, layer, kernel, ceiling

Measured 2026-09-12 on one `trn2.3xlarge`, TP=4, PP=1, block-FP8 checkpoint,
after the GDN decode-conv fix and the prefill bucket fix. Raw data under
`/mnt/s3/fs2/data/qwen38-tier1-depth/` and
`/mnt/s3/fs2/data/qwen38-tier23/`.

Three gaps, each a different question:

| gap | question | what it is not |
|---|---|---|
| full model -> complete layers | scheduling, memory placement, inter-layer copies, synchronisation | not a kernel problem |
| layer -> best matching kernel | the operations around the kernel: norms, projections, layouts, cache handling | not purely a kernel optimisation gap |
| kernel -> hardware ceiling | shape, precision, bandwidth, dependencies, achievable parallelism | not all of it recoverable |

## Instruments

Three, because no single one spans the three gaps.

* **A depth ladder.** A layer probe's cost is not proportional to its depth --
  building inputs, dispatching to four ranks and collecting costs the same for
  4 layers as for 64 -- so a shallow probe divided by its depth badly overstates
  a layer. Fitting `latency(L) = fixed + per_layer * L` across depths separates
  the two; only the slope is a layer. `tools/qwen3_5/fit_depth_ladder.py`.
* **Source attribution inside one NEFF.**
  `tools/qwen3_5/attribute_layer_profile.py` groups profiled instructions by
  the framework line the compiler recorded. Roughly a quarter of instruction
  time carries no source at all, so the tool reports a directly attributed
  column and a temporally assigned one side by side, and every conclusion below
  rests on the first.
* **Re-read counting.** `tools/qwen3_5/check_weight_reread.py` groups DMA
  transfers by the HBM region they read. Total bytes, transfer count and
  average transfer size all look merely large when a region is fetched twice;
  multiplicity is the only aggregate that shows it.

## The hardware ceiling, derived rather than asserted

Achieved bandwidth divided by the profiler's reported utilisation gives the
peak it measured against: **722 GB/s per core, 2.89 TB/s across four**. That is
Trainium2's published HBM bandwidth, so the derivation is checkable rather than
taken on faith. The same constant puts peak compute at ~79 TFLOP/s per core.

Both ceilings matter, but only one is reachable at decode. The profiler's
`mfu_max_achievable` -- the best this *shape* could do, not this code -- is
**3.5%** for the GDN layer and **3.9%** for the attention layer. One token per
row has no arithmetic intensity to offer; a decode step is a bandwidth problem
and the compute roof is unreachable by construction. Every figure below is
therefore read against bandwidth.

## Gap 1: serving step against the model it runs

The depth ladder, at context 2048, capacity 8 rows:

| depth | batch 1 | batch 8 |
|---:|---:|---:|
| 4 | 6.594 ms | 9.045 ms |
| 16 | - | 19.105 ms |
| 32 | - | 32.915 ms |
| 64 | 32.096 ms | 60.452 ms |
| **fit** | 4.894 + **0.4250**/layer | 5.496 + **0.8580**/layer (R^2 0.99998) |

The intercept is why a single-layer probe cannot be multiplied up: 5.5 ms of a
9.0 ms four-layer probe does not repeat per layer. Extrapolating the 4-layer
number to 64 would claim 144.7 ms against the fit's 54.9 -- **2.6x too high**.

Adding the embedding, final norm and lm_head (measured with `--reduce-output`;
see the warning below) gives the model's device cost, against the serving step
measured on the same build at 1024-token prompts:

| | batch 1 | batch 8 |
|---|---:|---:|
| 64 layers (fit slope x 64) | 27.20 ms | 54.91 ms |
| embedding + norm + lm_head | 0.91 ms | 0.81 ms |
| model, device (estimated) | 28.11 ms | 55.72 ms |

The layers scale 2.02x for eight times the rows, which is good batching. The
head is flat at ~0.85 ms, which is what it should be: it streams 636 MB of
weights per core, and 636 MB at the measured 722 GB/s is 0.88 ms. Measurement
and roofline agreeing to 5% is a check on both.

### The estimate, checked against the real graph

A fitted slope is an estimate of incremental layer cost, not a measurement of
what serving executes, and two probe-side estimates of the same quantity
disagreed badly at batch 8:

| estimate of the batch-8 model, device | value |
|---|---:|
| sum of isolated layer NEFFs (48 x 0.552 + 16 x 0.684) | 37.44 ms |
| depth-ladder slope x 64, plus head | 55.72 ms |

So before comparing anything to serving, there was an 18.3 ms disagreement
*within* the probe data. `capture_serving_neff.sh` settles it without either
estimate: it runs the real server under NRT inspect and replays the decode NEFF
the runtime actually loaded.

**Identify each graph from its tensors, not from arithmetic.** A decode graph
carries exactly one logits output, and its shape names the batch: `[1 248320]`
or `[8 248320]`. The rest of the outputs confirm the model -- 48 tensors
carrying the GDN layers' state, 32 carrying the 16 attention layers' K and V at
`[49 1 800 256]`. This matters because the first replay came back at 54.42 ms,
which fits *both* a batch-8 step of 78.35 ms and a batch-1 step of 65.33 ms
once a plausible host cost is allowed; inferring the batch from that arithmetic
assigned it wrongly, and the tensor shapes corrected it. The runtime also loads
prefill graphs, which the same check separates: one replayed at 834.9 ms and
10.3 TFLOP, which no decode step does.

Both decode graphs, replayed:

| | batch 1 | batch 8 |
|---|---:|---:|
| serving decode step (same server, under inspect) | 65.33 ms | 78.35 ms |
| **serving decode NEFF, device (measured)** | **54.42 ms** | **58.68 ms** |
| **residual: step minus device** | **10.91 ms (17%)** | **19.68 ms (25%)** |
| HBM moved | 12.73 GB | 14.14 GB |
| whole-graph MBU | 32.7% | 33.7% |
| probe estimate of the device time | 28.11 ms (**48% low**) | 55.72 ms (5% low) |

**The residual now rises with batch -- 10.9 ms to 19.7 ms -- which is what host
work should do**, since eight streams mean eight times the sampling,
detokenisation and SSE per step. The earlier finding that it *fell* with batch
was entirely an artifact of probe error at batch 1, and is withdrawn. Nothing
about serving overhead was anomalous; the instrument was.

The device side scales beautifully: **1.08x the time for eight times the
rows**, on 1.11x the bytes. Decode is weight-streaming, the weights are shared
across rows, and the graph shows it.

**The probe ladder is trustworthy at batch 8 (-5%) and not at batch 1 (-48%).**
This is not a fit artifact: `stack64-b1` was measured directly at 32.10 ms, so
even before any extrapolation the batch-1 probe runs about twice as fast as the
batch-1 serving graph. The probe's batch scaling is simply wrong -- it claims
layers cost 2.02x more at batch 8, where the real graph costs 1.08x more.

**What the batch-1 in-graph gap is not.** Not the KV window: at batch 1 with
one KV head per rank and head_dim 256, doubling the gathered window from the
probe's 2048 to serving's ~4800 adds about 67 MB across all 16 attention
layers, under 0.1 ms at the measured bandwidth. That candidate is arithmetic,
not a further experiment.

**What it might be.** The replayed batch-1 graph moves 12.73 GB where the
batch-1 layer profiles predict 8.53 GB -- 1.49x the bytes for 1.94x the time,
so the serving graph really is doing more work and this is not purely a
scheduling effect. The leading candidate is pool size: serving's KV pool is
49 x 800 = 39,200 tokens against the probe's 16,384, and this model is already
known to charge for pool size rather than occupancy (decode ms/token tracks
`--num-gpu-blocks-override`, ~29% for an oversized pool). Testable by re-running
the probe with matched capacity; until then a candidate, not a cause. The
batch-1 GDN layer profile also predates the decode-conv fix, so the 8.53 GB
prediction is itself approximate.

One corroboration of gap 2 at model scale: in the batch-8 decode graph,
**471 of 746 GFLOP (63%) are transposes**. The isolated GDN layer put it at
90%; the real graph is lower but the same order, so the transpose volume is not
an artifact of profiling a layer in isolation.

**What the in-graph gap is not.** It is not the KV window: at batch 1 with one
KV head per rank and head_dim 256, doubling the gathered window from the
probe's 2048 to serving's ~4800 adds about 67 MB across all 16 attention
layers, under 0.1 ms at the measured bandwidth. That candidate is arithmetic,
not a further experiment.

**What it might be.** The replayed graph moves **12.73 GB** of HBM traffic
where the batch-1 layer profiles predict 8.53 GB -- 1.49x the bytes for 1.94x
the time. The serving graph really is doing more work, so this is not purely a
scheduling or placement effect. The leading candidate is pool size: serving's
KV pool is 49 x 800 = 39,200 tokens against the probe's 16,384, and this model
is already known to charge for pool size rather than pool occupancy (decode
ms/token tracks `--num-gpu-blocks-override`, ~29% for an oversized pool). That
is testable by re-running the probe with matched capacity, and until it is run
this remains a candidate rather than a cause. Note also that the batch-1 GDN
layer profile predates the decode-conv fix, so the 8.53 GB prediction is itself
approximate.



### A probe that measured itself

Worth recording, because the failure was silent and the numbers were plausible
at first glance. The head probes originally returned the full logits, and the
executor collects them from **all four ranks**: `[8, 248320]` fp32 is ~32 MB
per call at batch 8 against 4 MB at batch 1. The probe was timing its own IPC:

| probe | returning logits | returning `amax` | inflation |
|---|---:|---:|---:|
| head-tail, batch 1 | 9.00 ms | 5.80 ms | 3.2 ms |
| head-tail, batch 8 | 45.67 ms | 6.30 ms | **39.4 ms** |
| decoder-head 64, batch 8 | 134.42 ms | - | - |

The tells were there once looked for: the head read 9.7x slower for 8x the rows
on an operation whose weights stream in under a millisecond; `decoder-head 64`
at batch 8 came to 134 ms, **1.70x the entire 78.95 ms serving step it is a
component of**; and the derived embedding cost went *negative*. A part cannot
exceed the whole, and nothing takes negative time -- either check would have
caught it.

The fix is `--reduce-output`, which returns `amax` over the vocabulary: one
value per row, what greedy sampling computes anyway, and unlike a sum it cannot
be rewritten by the compiler into something that skips the matmul. The stack
probes were never affected -- they return `[batch, 5120]`, about 82 KB.

## Gap 2: complete layer against its kernels

Both measurements are per core, at batch 8, context 4096.

### The GDN decoder layer: 0.552 ms

| bucket | direct instr. time | HBM | notes |
|---|---:|---:|---|
| GDN projections | 999 us | 116.0 MB | `nn.Linear`, bf16 |
| PE transposes (caller unattributed) | 1013 us | - | 14.8 GFLOP, 90% of all tensor FLOPs |
| nkilib MLP kernel | 765 us | 66.9 MB | the one FP8-native path |
| GDN recurrence (torch) | 230 us | ~0 | the layer's actual token mixing |
| norms | 104 us | 0.1 MB | |
| recurrent state cache | 67 us | 12.6 MB | 6.29 read + 6.29 written |

Whole layer: **MBU 50.0%**, useful (non-transpose) work **1.57 GFLOP**.

**These columns are instruction time, and instruction time overlaps.** They sum
to roughly 2.4 ms against a layer that elapses in 0.552 ms, because engines run
concurrently and instructions pipeline within an engine. A bucket's share of
this table is therefore a share of *issue volume*, not of latency: nothing here
licenses a statement of the form "X is N% of the layer's time". Establishing
occupancy needs interval-merged active time per bucket, which the overlap makes
a different measurement, not a rescaling of this one.

Three things stand out, and none of them is "the kernel is slow".

**There is no GDN kernel at decode.** `use_recurrent` selects
`recurrent_gated_delta_rule`, a torch loop, because at decode the recurrence has
a single iteration. The NKI scan kernel exists but is disabled by default, and
`can_use_chunk_scan_kernel`'s docstring says why: it is wrong on device while
exact in the simulator. So the layer's central computation is 230 us of
*issued instruction time* in XLA-lowered torch ops that move essentially no
bytes and do essentially no FLOPs. What share of the 0.552 ms elapsed that
occupies is not established here, for the overlap reason above. The gap
between this layer and "its kernel" is not a kernel gap, because the kernels
present are the MLP and the projections.

**90% of tensor-engine FLOPs are layout transposes.** 14.85 GFLOP of 16.42, in
4276 MATMUL instructions -- efficient work that is not the model's work. In the
real batch-8 decode graph it is 471 of 746 GFLOP (63%): lower, but the same
order, so the volume is not an artifact of profiling a layer in isolation.

**Their caller is not identified, and their recoverable cost is bounded, not
known.** Attribution does not reach them: in the serving graph only 2.1% of
transpose instructions carry a source line, and those account for 0.1 of the
471 GFLOP -- 0.03%. What can be measured is occupancy:

| transposes in the batch-8 decode graph | |
|---|---:|
| summed instruction time | 36.71 ms |
| **interval-merged active time** | **11.94 ms** |
| share of tensor-engine active time | 54.8% |
| share of the 58.68 ms device step | **20.3%** |

The 3.1x between summed and merged is exactly why summed instruction time
cannot be read as latency. And 20.3% is a **ceiling on what removing them could
return, not a forecast**: no engine is saturated in this graph -- gpsimd 43%,
tensor 36%, scalar 29%, vector 27% of elapsed -- so it is dependency-bound, and
removing tensor-engine work may free considerably less than the work removed.

**The GDN projections read their weights twice.** This is the sharpest result
and it was invisible in every aggregate:

| weight set | parameters/core | bytes moved | bytes/parameter |
|---|---:|---:|---:|
| MLP (nkilib, FP8-native) | 66.85 M | 67.37 MB | **1.01** |
| GDN projections (`nn.Linear`) | 28.97 M | 115.34 MB | **3.98** |

The whole read side of the layer accounts for cleanly: 67.4 MB of MLP weights,
115.3 MB of GDN projection weights, 6.3 MB of recurrent state and ~2.8 MB of
remainder, against a measured 191.8 MB.

Two independent factors compose to make one weight set cost four times the
other per parameter. The projections are built as
`nn.Linear(..., dtype=config.torch_dtype)`, so a checkpoint that stores them as
`F8_E4M3` is held in memory as bf16 -- 2 bytes per parameter instead of 1. And
then each region is fetched twice: grouping transfers by source offset gives
**84 of 92 regions read exactly twice**, 115.3 MB moved over 57.7 MB of
distinct bytes. The MLP, going through the FP8 kernel, reads each byte once.

The obvious objection is that the capture contains two executions, which would
double everything. It does not, and the MLP is the control: in the same profile
its weights come back at exactly 1.00 bytes per parameter. A doubled capture
would have made that 2.00.

**The second read is not a redundant re-fetch -- it is replication across the
LNC pair.** Every duplicate lands at a *different* destination address, the two
transfers overlap in time, and grouping the same DMAs by `pcore_idx` shows the
structure plainly. `trn2.3xlarge` runs `logical-neuroncore-config: 2`, so each
of the four TP ranks is a pair of physical cores with separate SBUFs:

| weight set | pcore 0 | pcore 1 | total | params | B/param |
|---|---:|---:|---:|---:|---:|
| MLP (nkilib kernel) | 33.68 MB | 33.68 MB | 67.37 MB | 66.85 M | **1.01** |
| GDN projections (`nn.Linear`) | 58.07 MB | 58.07 MB | 116.15 MB | 28.97 M | **4.01** |
| GDN recurrent state | 3.15 MB | 3.15 MB | 6.29 MB | - | one copy |

The MLP **partitions**: each physical core reads half of a 66.85 MB weight set.
The GDN projections **replicate**: each core reads all 58.07 MB. The recurrent
state partitions too.

**Partitioning is not a property of using an FP8 kernel.** In the attention
layer, which uses nkilib projections throughout, `output_projection_cte` moves
15.73 MB for 7.86 M per-rank parameters -- exactly 2x, replicated -- while the
MLP moves 66.84 MB for 66.85 M, partitioned. What distinguishes them is the
dimension available to split: the MLP's intermediate dimension splits across
the pair with no collective (SwiGLU is elementwise and the down-projection
reduces anyway), whereas splitting `o_proj`'s contraction dimension would need
a reduction across the pair, which the kernel declines to pay. So the
achievable saving differs per projection by its parallelism, not by its kernel.

So two independent factors multiply, and both are addressable:

* bf16 instead of the checkpoint's FP8 -- 2x;
* replicated instead of partitioned across the LNC pair -- 2x.

**Model-level corroboration, requiring no attribution.** A weight-byte budget
for the whole decode graph discriminates sharply between the hypotheses:

| hypothesis for the GDN projections | predicted graph HBM read |
|---|---:|
| bf16 + replicated (4 B/param) | **10.13 GB** |
| bf16, partitioned (2 B/param) | 7.35 GB |
| fp8, partitioned (1 B/param) | 5.96 GB |
| **measured, batch-8 decode graph** | **10.02 GB** |

Only the first fits; partitioning would leave 2.7 GB of measured traffic
unexplained. (The budget counts weights only, so its closeness to the measured
total is partly luck -- KV, state and head traffic are not in it. The
*discrimination* between the three rows is the robust part.)

**Payoff, per projection, stated as a bound.** `in_proj_qkv` and `in_proj_z`
are column-parallel, so their output dimension splits across the pair for free
and both factors are available. `out_proj` is row-parallel -- the same shape as
the `o_proj` that already declines to partition -- so realistically only the
precision factor applies to it:

| per GDN layer per rank | today (bf16, replicated) | fp8 + partition where free |
|---|---:|---:|
| `in_proj_qkv` | 52.4 MB | 13.1 MB |
| `in_proj_z` | 31.4 MB | 7.9 MB |
| `out_proj` | 31.4 MB | 15.7 MB |
| `in_proj_a`/`b` (not quantized) | 0.5 MB | 0.5 MB |
| **total** | **115.7 MB** | **37.2 MB** |

That is **~79 MB per layer, 3.79 GB per rank per step across 48 layers** -- not
the 4.17 GB a uniform 4x would suggest, because `out_proj` cannot take the
partitioning factor without adding a pair-local reduction.

It does not follow that the step gets proportionally faster: whole-graph MBU is
33.7%, so the step is not purely bandwidth-bound, and a traffic reduction
converts to latency at less than one for one. Numerical validation of FP8
through these projections is also outstanding, and this repo has already
shipped one silently wrong FP8 ROW projection (122% off at width 3072, compiling
cleanly), so a numeric gate comes before any performance claim.

One control is missing and worth stating: the batch-1 GDN profile predates the
conv fix, so the b1/b8 contrast is not perfectly matched. A post-fix batch-1
capture would close it.

**A caution about the serving graph.** Line-level attribution smears badly
there: 107,371 instructions -- including 34,182 MATMULs and 32,543 LDWEIGHTS --
are attributed to `gated_deltanet.py:778`, a single `index_copy_` that involves
no matmuls at all. Large fused regions inherit the last framework line the
compiler saw. The per-line numbers in this section come from the isolated layer
probe, where byte counts match parameter counts exactly (66.85 MB for 66.85 M
parameters), and that exactness is the evidence the attribution is sound.

### The full-attention layer: 0.684 ms

| bucket | direct instr. time | notes |
|---|---:|---|
| `model.py` decode attention | 1157 us | KV gather + torch attention |
| nkilib kernels | 1087 us | QKV projection, MLP, output projection |
| PE transposes | 249 us | 58% of tensor FLOPs |
| norms | 116 us | |

Whole layer: **MBU 39.3%**, useful work 1.69 GFLOP.

The same shape of finding. The two largest attributed lines are
`self.k_cache[block_table]` and `self.v_cache[block_table]` at 574 us, and a
torch `matmul` / mask / `softmax` / `matmul` at 448 us. There is no paged
attention kernel on this path; the kernels in the graph are the projections and
the MLP, as in the GDN layer.

`_gather_cache` says in its own docstring that it reads every block the table
can address rather than `cached_seq_len` blocks, because a data-dependent
length would not trace. Validity is applied afterwards as a mask. So the cost
of an attention layer tracks the **addressable window**, not the sequence -- the
same shape of defect as the prefill bucket padding, one level down.

### What batching costs, and does not

Attention layer, batch 1 against batch 8, identical cache capacity:

| | batch 1 | batch 8 | ratio |
|---|---:|---:|---:|
| layer time | 0.523 ms | 0.684 ms | 1.31x |
| useful FLOPs | 0.212 GFLOP | 1.691 GFLOP | **8.00x** |
| nkilib weight reads | 105.2 MB | 108.5 MB | 1.03x |

Eight rows do eight times the arithmetic for 1.31x the time, because the weight
reads that dominate are shared. This is what a bandwidth-bound decode layer
should look like, and it answers the weight-sharing question directly: yes,
eight rows share their weight reads.

## Gap 3: kernels against the ceiling

Per-component bandwidth utilisation, over each component's own active time:

| component | MBU | reading |
|---|---:|---|
| GDN recurrent state cache | 78% | near the roof; little to win |
| nkilib MLP kernel | 66% | the best-tuned path in the model |
| norms | 52% | |
| **GDN layer, whole** | **50%** | |
| **attention layer, whole** | **39%** | |
| GDN projections | 2% | 11488 instructions for 0.5 GFLOP |

The MLP kernel at 66% of HBM bandwidth is roughly what a well-tuned
weight-streaming kernel achieves; the remaining third is the least recoverable
number in this document. The layer totals sit below their own best component
because the cheap parts are interleaved with parts that move almost nothing.

At 1.8% MFU against a 3.5% shape-limited maximum, the tensor engine is idle by
arithmetic. What follows from that is narrow and worth stating precisely,
because the obvious over-reading is wrong:

* It follows that **raising arithmetic throughput** -- a faster inner matmul at
  the same layout, precision and traffic -- wins nothing. The FLOPs are not the
  constraint.
* It does **not** follow that a kernel change wins nothing. A projection kernel
  changes layout, instruction issue and weight traffic, and those are exactly
  the constraints here: 116 MB of bf16 weights replicated across the LNC pair,
  14.85 GFLOP of PE transposes, and 11488 instructions to do 0.5 GFLOP. An
  FP8-native projection kernel that partitions the way the MLP kernel already
  does addresses all three, and its payoff is a bytes argument, not a FLOPs
  argument.

So low MFU redirects kernel work from arithmetic to data movement; it does not
retire it.

A caveat on the table above: those per-component figures divide each bucket's
bytes by that bucket's own interval-merged active time, and the buckets overlap
in wall clock. They are per-component intensities, not shares of one budget,
and the `GDN projections` row in particular rests on the temporally assigned
attribution rather than the direct one. The whole-layer and whole-graph MBU
figures (50%, 39%, 33.7%) need none of that and are the solid ones.

## What is established, what is open

**Established by measurement:**

* The serving decode graph costs 54.42 ms (batch 1) and 58.68 ms (batch 8) of
  device time; the residual outside it is 10.91 and 19.68 ms, rising with batch
  as host work should.
* Device time scales 1.08x for eight times the rows. Decode is weight
  streaming, and weights are shared across rows.
* The GDN projections are replicated across the LNC pair and held in bf16,
  moving 4.01 bytes per parameter where the MLP kernel moves 1.01. Confirmed
  per physical core in the layer probe and by a whole-graph byte budget.
* Neither layer type runs a kernel for its decode-time token mixing.
* Transposes occupy 11.94 ms interval-merged, 20.3% of the batch-8 device step.
* The hardware ceiling is 722 GB/s per core, and the compute roof is
  unreachable at decode shapes (`mfu_max_achievable` 3.5%).

**Open:**

* Why this repo's batch-1 layer probe runs ~2x faster than the batch-1 serving
  graph. Pool size is the leading candidate and is untested.
* Which framework operations emit the transposes. Attribution does not reach
  them; this needs dataflow tracing, not another profile.
* Whether the GDN projections *can* be partitioned given their consumers'
  layout, and whether FP8 through them is numerically acceptable.

**Next, in order:**

1. Keep FP8 through the GDN projections, and partition `in_proj_qkv` and
   `in_proj_z` across the LNC pair (both column-parallel, so the split is
   free). ~79 MB per layer, 3.79 GB per rank per step -- the
   largest measured, mechanically understood waste in the step.
2. Trace the transposes to their consumers by dataflow.
3. Re-run the layer probe with serving's pool capacity to close the batch-1
   in-graph gap.
