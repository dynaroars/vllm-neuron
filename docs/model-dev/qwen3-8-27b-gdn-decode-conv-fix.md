# Fixing GDN's batch scaling: the decode conv was issuing one DMA per channel

Measured 2026-09-12 on one `trn2.3xlarge`, TP=4, PP=1, 1024-token prompt,
4096-token window. Follows
`qwen3-8-27b-batch-scaling-device-cost.md`, which located the batch-8 penalty
in GDN but not yet in a specific operation.

**Headline: the batch-8 decode step goes from 815.3 ms to 77.9 ms — 10.5x —
and aggregate decode throughput from 9.8 to 102.7 tok/s. Neuron's advantage
over CPU at batch 8 goes from 1.9x to 19.5x. The change is a four-line
algebraic rewrite of the causal convolution at its decode shape.**

## Localising the fragmentation

Ingesting the batch-8 GDN profile (788,635 DMA packets, source attribution on
217,508 of 223,969 instructions) and grouping packets by tensor:

| variable | packets | total bytes | mean |
|---|---:|---:|---:|
| `concatenate.2_sg0000` | 250,880 | 1.2 MB | **4.6 B** |
| `custom_call.1_sg0000{0}` | 164,025 | 0.7 MB | **4.4 B** |
| `custom_call.1_sg0000` | 163,917 | 0.8 MB | **4.7 B** |
| `concatenate.2_sg0000{0}` | 163,840 | 0.7 MB | **4.5 B** |

**Four-byte DMA packets.** Those four account for ~94% of all packets while
moving 3.4 MB. By source file:

| source | batch 1 | batch 8 | ratio |
|---|---:|---:|---:|
| `nkilib/experimental/conv/depthwise_conv1d.py` | 1.84 ms | **14.85 ms** | **8.07x** |
| `gated_deltanet.py` (torch-level ops) | 0.75 ms | 3.40 ms | 4.5x |
| MLP (`mlp_tkg_gate_up`, `mlp_tkg_down`) | 0.71 ms | **0.70 ms** | **0.99x** |

Two things settle here. The causal convolution accounts for **13.0 ms of the
13.3 ms** GDN layer increase. And **the MLP is measured flat** — 2,088 against
2,094 instructions — so "the MLPs are identical" is no longer an inference:
scheduling of the MLP within the layer is excluded by direct measurement.

## Why it fragmented

At decode the conv window is exactly the filter width (`kernel=4`, one new
token), so a no-padding convolution over it has **one output column**. The
nkilib kernel's inner loop stores `q_tile_size` elements per
`(batch, channel)` pair — and at `Q == 1` that is a single element, so it
issues one DMA descriptor per pair, `B x C` of them.

The layout was never the problem. The kernel's own output offset is

```
batch_idx * C * Q + c_global * Q + q_start
```

which at `Q == 1` reduces to `batch_idx * C + c_global` — contiguous across
channels, then across rows. **The whole `[B, C]` output is one contiguous
region; the tiling is what broke it into 4-byte pieces.** This is why "remove
the loop" was the right instinct but the wrong mechanism to reason from: the
loop was fine, its *store granularity* was not.

## The change

At that shape the convolution is an algebraic identity:

```
out[b, c] = sum_k extended[b, c, k] * weight[c, k]
```

so `_decode_causal_conv1d` computes it as one dense elementwise multiply over
the contiguous `[B, C, kernel]` window plus a reduction, in fp32 to match the
kernel's fp32 PSUM accumulation. The branch is on a **static** shape
(`extended.shape[-1] == kernel`), so it selects a path at trace time and adds
no data-dependent control flow. Prefill is untouched and still uses the
kernel.

## Device measurements

GDN layer probe, cache capacity fixed at 8 rows, 4096 context:

| | before | after | change |
|---|---:|---:|---:|
| wall latency, batch 8 | 20.71 ms | **6.59 ms** | **3.14x** |
| device exec time, batch 8 | 15.16 ms | **0.54 ms** | **28x** |
| DMA transfer count | 41,090 | **128** | 0.003x |
| average transfer bytes | 1,670 | **533,568** | **319x** |
| **DMA total bytes** | 68.61 MB | **68.30 MB** | **1.00x** |
| memory-bandwidth util | 1.35% | **50.0%** | 37x |
| tensor-engine active | 23.5% | 64.9% | 2.8x |
| wall latency, batch 1 | 6.65 ms | **5.19 ms** | no regression |

Every success criterion is met: **fewer transfers, larger average transfers,
lower latency, and useful byte volume unchanged (1.00x)** — the win is
descriptor count, not traffic.

Two honest debits: HBM reads rise 1.37x (140 -> 192 MB; the reduction
broadcasts the filter differently) and spill/reload 1.22x. Both are paid back
many times over by a 28x fall in device time, but they are real and the
before/after is not uniformly better on every counter.

## Correctness

* `check_decode_conv_equivalence.py` holds the identity to **0.000%** at
  batches 1, 2 and 8, over **eight consecutive decode steps carrying the conv
  state**, and checks the *returned state* as well as the output. That second
  check matters: a path that returns the right token and the wrong state
  passes a single-step test and only fails later, in serving.
* Prefill (`T=16`) keeps its shape and still matches the general path.
* On device, rank output norms agree with the kernel path to **0.011%**
  (309.549 vs 309.584 at batch 8; 109.117 vs 109.117 at batch 1). The residual
  is the fp32 accumulation, not a behaviour change.
* 51 GDN tests and 272 Qwen3.5 tests pass.
* The served model still generates coherent text: `"The capital of France is"`
  -> `" Paris.\nThe capital of Germany is Berlin. ..."`.

## Serving, same matched configuration

One server, `num_seqs_buckets:[1,8]`, 1024-token prompt, steady-state
inter-token interval:

| | before | after | change |
|---|---:|---:|---:|
| decode step, batch 1 | 153.4 ms | **65.6 ms** | **2.34x** |
| decode step, batch 8 | 815.3 ms | **77.9 ms** | **10.47x** |
| aggregate decode tok/s, batch 1 | 6.52 | **15.25** | |
| aggregate decode tok/s, batch 8 | 9.81 | **102.68** | |
| batching gain (b8 vs b1) | 1.51x | **6.73x** | CPU is 7.25x |

**The batching weakness is gone.** Neuron now converts 8x the batch into 6.73x
the throughput, against the CPU's 7.25x — the two are finally in the same
regime, which is what the fragmentation analysis predicted would happen if
descriptor count stopped scaling with rows.

Against the transformers CPU baseline on the same host:

| | before | after |
|---|---:|---:|
| batch 1 | 9.0x | **21.0x** |
| batch 8 | **1.9x** | **19.5x** |

The batch-8 comparison moved by a factor of 10. The earlier conclusion — that
"the honest range is 1.9x to 9x, decided entirely by concurrency" — was a
correct reading of a real measurement, but the 1.9x was a bug, not a property
of the hardware.

### A caveat on "throughput"

The 102.68 tok/s is **aggregate decode** throughput (8 rows / 77.9 ms step).
End-to-end output for this particular workload is 10.43 tok/s, because a
1024-token prompt with only 32 output tokens is dominated by prefill: eight
prefills at ~2.75 s each is ~22 s of the 24.5 s run. Decode is what changed;
this workload is mostly not decode. Quote 102.68 against the CPU's aggregate
decode figure (5.27 tok/s), and never against an end-to-end number.

## What this does not fix

`gated_deltanet.py`'s own torch-level ops still scale 4.5x (0.75 -> 3.40 ms at
batch 8) and are now a visible share of a much smaller total. The recurrent
scan and state gather were never the fragmentation source and are untouched.
The next profile should be taken against the new NEFF rather than assuming the
remaining distribution matches the old one.

## Reproducing

```bash
# correctness gate (CPU, seconds)
VLLM_NEURON_CPU_MODE=1 python tools/qwen3_5/check_decode_conv_equivalence.py

# device latency, identical cache capacity
python tools/qwen3_5/profile_decode_layers.py --probe gdn --context 4096 \
  --batch 8 --capacity-rows 8 --warmup 8 --steps 32 --output <dir>

# traffic
tools/qwen3_5/profile_batch_traffic.sh gdn 8 4096 <dir>
```
