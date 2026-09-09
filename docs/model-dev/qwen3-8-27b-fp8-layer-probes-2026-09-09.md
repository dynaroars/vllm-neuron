# Qwen3.8-27B FP8 decode layer probes (2026-09-09)

## Scope and method

These probes use complete production decoder layers from the deployed model:
batch 1, TP=4/PP=1, deployed checkpoint shards, BF16 activations/state, FP8
MLP/attention weights, and serving cache layouts. The harness is
`tools/qwen3_5/profile_decode_layers.py`.

Numerical runs used 8 warmups and 32 measured calls on all four ranks. Every
reported run was finite with exact rank agreement. Device captures replay the
resulting NEFF with its declared IO buffers; they retain compiled instructions,
shapes, layouts, and traffic, while numerical checks come from the real-weight
runs. A full-model device capture was not repeated after its measured profiling
memory failure.

Engine times overlap. Latencies below use the maximum `total_exec_time` across
four ranks, never the sum of engine-active times.

## Results

| Probe | Context | Framework mean / median | Device critical path | Main NEFF calls |
|---|---:|---:|---:|---:|
| GDN layer 0 | 32K | 5.688 / 5.705 ms | 1.935 ms (31 captures) | 1/call |
| Attention layer 3 | 2K | 4.340 / 4.284 ms | 0.505 ms | 1/call |
| Attention layer 3 | 32K | 4.601 / 4.580 ms | 0.743 ms | 1/call |
| Layers 0-3 (3 GDN + 1 attention) | 32K | 10.768 / 10.774 ms | 6.560 ms | 1/call |

Framework time includes MPExecutor IPC, four returned tensors, and host
synchronization. Serving submits the decoder as one main NEFF, so the device
critical path is the value used for the model budget.

| Probe | HBM read/write | DMA active | Internal DMA bytes | Spill save/reload | Tensor/vector active |
|---|---:|---:|---:|---:|---:|
| GDN 32K | 126.88/0.88 MB | 0.782 ms | trace-derived | 38.4/41.0 KB | 0.572/0.571 ms |
| Attention 2K | 127.59/20.26 MB | 0.341 ms | 67.11 MB | 10.14/11.06 MB | 0.118/0.128 ms |
| Attention 32K | 160.82/20.26 MB | 0.468 ms | 68.67 MB | 10.14/11.06 MB | 0.222/0.272 ms |
| Layers 0-3 | 541.26/22.88 MB | 2.792 ms | 269.90 MB | 10.25/11.18 MB | 1.919/1.991 ms |

The 32K attention layer is only 0.237 ms slower than 2K. The longer context
adds 33.23 MB of HBM reads and 0.127 ms of DMA-active time, while writes and
spills remain effectively unchanged. The context-dependent attention work is
small in absolute terms; fixed projections, MLP, layouts, and reductions
account for most traffic.

GDN spill traffic is negligible beside its 126.88 MB of reads. A byte budget
from the deployed rank shard is about 124.81 MB: 57.67 MB of BF16 GDN matrix
weights, 66.85 MB of FP8 MLP matrix weights, and 0.29 MB of norms, vectors and
convolution weights. The observed reads are only 2.07 MB (1.66%) above that
minimum before accounting for activations and recurrent state. The trace
therefore does not establish redundant traffic and is not, by itself, a reason
to fuse the recurrence. Its complete NEFF has two AllReduce calls (GDN output
and MLP output). Standalone collective
timing is perturbed by device profiling; the earlier unobtrusive full-model
system trace remains authoritative and showed little collective duration or
rank-arrival skew on the integrated critical path.

## Integration and latency budget

The isolated prediction for layers 0-3 is:

```
3 * 1.934622 + 0.742525 = 6.546390 ms
```

The four-layer NEFF measures 6.560152 ms: 0.013762 ms or 0.21% more. HBM reads
are within 0.04% of the isolated sum, and spill traffic also composes. Component
timings therefore survive integration across this natural four-layer block.

```
48 * 1.934622 ms =  92.8618 ms  GDN layers
16 * 0.742525 ms =  11.8804 ms  attention layers
                       -------
                    104.7422 ms  decoder-layer estimate
```

The same decode-token interval measured the full-model main NEFF at 221.2292
ms. This leaves 116.4870 ms for embedding, final norm, LM head, and graph-scale
effects. That residual is too large to assign to the tail without measuring it.
The four-layer result rules out a penalty that appears at every local layer
boundary; a long-graph layout/materialization or weight-placement transition
and the vocabulary head are the next targets.

This reconciles the earlier multiplication discrepancy without adding
overlapping engine times: isolated layer critical paths predict 104.74 ms,
whereas the integrated main graph is 221.23 ms over the same token interval.

## Isolation and profiler limitations

A production GDN-path seam (input norm, recurrence/projections, residual, no
MLP) compiled at 1.927 ms with 59.84 MB of reads. Its latency cannot be
subtracted from the complete layer: the NEFF spans two logical NeuronCores and
schedules work concurrently. Traffic does show that the omitted MLP accounts
for about 67 MB of the complete GDN layer's reads.

Analogous isolated FP8 attention and MLP seams failed compilation at the real
sliced FP8 QKV operation and FP8 MLP NKI custom call, although both compile in
a complete layer. Synthetic replacements were not timed. This supports keeping
complete surrounding layers before making finer splits.

Device profiling was a separate replay and therefore added no overhead to the
32 warmed framework measurements. Attempts at fresh unprofiled cache keys hit
the compiler defect above, so there is no valid second layer-harness overhead
ratio. The earlier full-model system-trace control remains the measured
profiling-overhead check.

One 37 MB cached 32K NEFF produced a 141 ms trace but had no collectives and was
identified as an old prefill graph. It is excluded. The accepted attention-32K
NEFF is 438,297 bytes and contains the expected collectives.

## Long-graph residual probes

The follow-up harness keeps the production three-GDN/one-attention pattern and
adds `--layers 4|8|16|32|64`, `--probe head-tail`, and `--probe decoder-head`.
All runs use one input row and sampling position zero. The recorded LM-head row
count is exactly one; no padded sequence of hidden states reaches the output
projection. The output is the production 248320-element padded-vocabulary
BF16 logits row, gathered across TP ranks by `ColumnParallelLinear`.

| Probe | Framework mean / median | Device critical path | HBM read/write | DMA active | Internal DMA | Spill save/reload | NEFF size |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Head/tail (embedding, final norm, sampling row, gathered LM head) | 8.660 / 8.638 ms | 1.219 ms | 636.32/0.63 MB | 1.088 ms | 0.06 MB | 0.07/0.02 MB | 1.26 MB |
| 4 layers | 10.768 / 10.774 ms | 6.560 ms | 541.26/22.88 MB | 2.805 ms | 269.90 MB | 10.25/11.18 MB | 3.09 MB |
| 8 layers | 18.635 / 18.533 ms | 12.985 ms | 1083.99/45.78 MB | 5.656 ms | 539.79 MB | 20.53/22.39 MB | 5.96 MB |
| 16 layers | 31.245 / 31.189 ms | 24.735 ms | 2165.72/91.55 MB | 11.187 ms | 1079.59 MB | 41.06/44.80 MB | 11.72 MB |
| 32 layers | 60.334 / 60.350 ms | 52.977 ms | 4332.07/183.13 MB | 22.808 ms | 2159.18 MB | 82.15/89.64 MB | 23.36 MB |
| 64-layer decoder | 114.382 / 114.313 ms | 105.867 ms | 8663.56/366.22 MB | 45.537 ms | 4318.36 MB | 164.28/179.26 MB | 46.93 MB |
| 64-layer decoder plus final norm/head | 120.933 / 121.141 ms | 107.103 ms | 9314.32/366.85 MB | 46.560 ms | 4318.61 MB | 164.55/179.28 MB | 48.18 MB |

The device captures contain one compiled model NEFF per invocation at every
length. NEFF size, internal DMA and spill bytes grow proportionally. Profiler
summaries do not expose peak compiler temporary allocation, so that field is
unavailable rather than inferred from spill bytes. The 64-layer decoder is
0.087 ms below twice the 32-layer time; there is no latency cliff through 64
layers in this reproduction. Attaching the norm and
head adds 1.236 ms, essentially the standalone head/tail critical path of
1.219 ms. It also adds the expected 650.76 MB of HBM reads, dominated by the
BF16 vocabulary shard, without changing decoder DMA or spills materially.

These measurements reject all three proposed explanations *inside this
reproduction*: the head is small, decoder scaling stays linear, and combining
the decoder and head introduces no material integration penalty. The measured
component budget is now 107.10 ms, not 221.23 ms. The remaining 114.13 ms is a
difference between the deployed serving graph/execution and the reproduction,
rather than unmeasured decoder or head arithmetic.

The follow-up NEFF comparison identifies the difference: the deployed graph
returns full 92-block allocator pools for every layer, totaling 4.82 GB of
cache alias outputs per rank versus 0.58 GB in the reproduction. This makes the
two deployed LNC halves highly asymmetric and produces a 17.9 GB spill-ring
plan on one half. See
`qwen3-8-27b-fp8-neff-comparison-2026-09-09.md`. An explicit layer boundary is
not justified by the stack sweep; compact cache geometry is the first target.

## Revised next measurements

1. Test TPOT sensitivity to the allocator-pool extent, beginning with the
   exact batch-one addressable block budget rather than the 92-block auto-size.
2. Add token-row assertions/instrumentation to the deployed forward around
   embedding, final norm, `index_select`, and LM head.
3. Implement compact per-layer backing tensors together with correct block-ID
   remapping, then rerun multi-step state correctness and full-model TPOT.
4. Revisit attention bucketing only as a full-graph experiment. The measured
   isolated opportunity is `16 * 0.237 = 3.79 ms`, not 52 ms.

Every optimization still requires a numerical check, warmed component latency,
and full-model TPOT validation.

## Artifacts

- GDN: `/mnt/s3/fs2/data/qwen38-layer-probes/gdn-32768-v2/`
- Attention 2K: `/mnt/s3/fs2/data/qwen38-layer-probes/attention-2048-remote1/`
- Attention 32K: `/mnt/s3/fs2/data/qwen38-layer-probes/attention-32768-remote2/`
  (accepted device capture: `device-candidate-small`)
- Four-layer stack: `/mnt/s3/fs2/data/qwen38-layer-probes/stack-32768-remote3/`
- GDN path: `/mnt/s3/fs2/data/qwen38-layer-probes/gdn-path-32768-remote1/`
- Residual sweep and head probes: `/mnt/s3/fs2/data/qwen38-residual/`
