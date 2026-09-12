# The CPU denominator was wrong: reconciling the fallback with CPU serving

Measured 2026-09-12 on one `trn2.3xlarge` host (Intel Xeon Platinum 8488C, 6
physical / 12 logical cores). This corrects
`qwen3-8-27b-neuron-vs-cpu-component-profile.md`, whose **178x
Neuron-vs-CPU claim is retracted**.

**Headline: ~92% of the "CPU" cost in that document was runtime FP8
dequantization performed by this repository's fallback path, not arithmetic. A
CPU serving stack dequantizes once at load. Correcting that alone takes the
extrapolated CPU token from 41.1 s to ~2.5 s — a 16.7x error in the
denominator of every speedup figure.**

## The discrepancy

Two CPU measurements of the same model on the same host disagreed by 31x:

| | per token |
|---|---:|
| CPU serving (HuggingFace transformers, `cpu-bench-27b.out`) | **1327 ms** |
| CPU component extrapolation (this repo's fallback probes) | **41.1 s** |

A hardware comparison whose denominator is 31x slower than the available
software is not measuring hardware. The Neuron-side figure has no comparable
gap (231 ms at batch 1 vs 868 ms at batch 8 is ~3.7x and confounds batch with
window), so the discrepancy is entirely on the CPU side.

## The baseline's own log states the three differences

`cpu-bench-27b.out` opens with:

```
threads=12 prompt=1024 new=8
[transformers] Using FP8 quantized models requires a GPU or XPU, we will
default to dequantizing the model to bf16 since no GPU or XPU is available
model loaded in 0.5 min, peak RSS 73 GB
```

So the baseline runs **bf16 weights converted once at load** (hence 73 GB
resident), **12 threads**, and **1024 tokens of history**. The probe did the
opposite on all three axes: dequantized **per forward**, ran **6 threads**, and
swept the **full 32768-token window**. These were hypotheses; each is measured
below.

## Where the time actually went

A torch operator profile of one warmed GDN layer, self CPU time, FP8 probe:

| operator | self CPU | share | what it is |
|---|---:|---:|---|
| `aten::copy_` | 284.3 ms | 71.1% | fp8 -> fp32 -> bf16 dtype conversion |
| `aten::mul` | 83.3 ms | 20.8% | multiplying by the dequant scale |
| **`aten::mm`** | **26.2 ms** | **6.6%** | **the actual matmuls** |
| everything else | ~6 ms | 1.5% | norms, conv, indexing |

**The layer spends 92% of its time reconstructing weights and 6.6% doing
arithmetic.** `_dequantize_for_reference` materializes an fp32 temporary and a
bf16 result for every weight, on every forward pass. For one decoder layer
that is ~267M parameters converted per token.

This is correct behaviour for what it is — a numerical *reference*, written so
CPU results match the device — but it is not a CPU implementation, and its
timings are not CPU timings.

## Correcting each factor

Same probe objects, same host. `--quantization none` reads the BF16 checkpoint
at `/mnt/s3/fs2/weights/Qwen3.8-27B` and does no runtime conversion, which is
the regime transformers runs in.

### Runtime dequantization: 17.5x

| GDN layer | ms |
|---|---:|
| FP8 checkpoint, dequantized per forward | 548.7 |
| BF16 checkpoint, no runtime conversion | **31.4** |

One change, **17.5x**. This is the whole discrepancy for GDN.

### Thread count: no effect (slightly negative)

| GDN layer, BF16 | ms |
|---|---:|
| 6 threads (torch default) | 31.4 |
| 12 threads (matching the baseline) | **34.1** |

Going to 12 threads made it ~9% *slower*. The host has 6 physical cores; 12 is
oversubscription. **This hypothesis is refuted** — thread count does not
explain any part of the gap, and matching the baseline here costs a little.

### Window and precision together: 18.9x for attention

| attention layer | ms |
|---|---:|
| FP8, 32768-token window, 6 threads | 921.3 |
| BF16, 1024-token window, 12 threads | **48.65** |

**18.9x.** These two factors are not separated here — that measurement
(BF16 at a 32768 window) was not run. Within the FP8 probe the window alone
cost 241 ms (680.1 ms at 2048 vs 921.3 ms at 32768), so it is a real but
secondary term next to dequantization.

## What remains unexplained: ~1.85x

Summing the corrected per-layer costs over the real architecture (48 GDN + 16
full attention, plus the ~41.5 ms head):

| | per token |
|---|---:|
| original extrapolation | 41.1 s |
| corrected extrapolation (BF16, 1024 window, 12 threads) | **~2.46 s** |
| transformers, measured | **1327 ms** |

The correction recovers **16.7x of the 31x**. A residual **~1.85x** remains,
and it is not yet explained. Plausible causes, untested: the vLLM-Neuron layer
decomposes into many small eager operators with extra transposes and copies
where transformers calls fused kernels (notably SDPA for attention); and the
probe keeps the paged-KV layout and block bookkeeping that serving-on-CPU does
not need. A 1.85x residual does not change any conclusion below, but it should
not be presented as understood.

*(The full 64-layer CPU probe was started as a direct check of this sum and
stopped before completion — the user had already run the equivalent and
reported a result close to the prediction. The ~2.46 s figure is therefore a
sum of measured per-layer costs, corroborated but not independently confirmed
here.)*

## Corrected speed comparison

Per-layer, BF16 both sides, against the Neuron figures fitted across probe
depths (which are unaffected by any of this — they were always device-side):

| component | Neuron TP=4 | CPU fallback (FP8, as measured before) | CPU, BF16 matched | corrected speedup |
|---|---:|---:|---:|---:|
| GDN layer | 2.14 ms | 548.7 ms | **34.1 ms** | **~16x** |
| full attention layer | 1.11 ms | 921.3 ms | **48.7 ms** (1024 window) | **~44x** |
| embedding + lm_head | 5.34 ms | 41.0 ms | 41.0 ms (never quantized) | ~7.7x |

End to end, the defensible figure is the one that compares two real serving
stacks:

| | per token | tok/s |
|---|---:|---:|
| Neuron, vLLM, TP=4, batch 1, 32K window | **231 ms** | 4.33 |
| CPU, transformers, 12 threads, 1024 prompt | **1327 ms** | 0.75 |
| **ratio** | **5.7x** | |

**5.7x, not 178x.** And even that is not a clean hardware comparison: the two
differ in serving stack, window (32768 vs 1024), and KV layout. It is the
honest end-to-end number available today, and it is 31x smaller than what the
previous document claimed.

## What survives from the earlier work

* **The fixed-overhead finding.** Single-layer Neuron probes are ~3.46 ms of
  fixed per-call cost; per-layer device costs must be fitted across stack
  depths (residuals <2%, and an 8-layer stack predicted 17.9 ms against 18.58
  ms measured). Unaffected by any of this.
* **The device-side per-layer costs** (GDN 2.14 ms, attention 1.11 ms,
  head 5.34 ms). These were never in question.
* **The CPU QKV fallback** added to `vllm_neuron/functional/attention/qkv.py`,
  without which no attention probe runs on CPU at all.

## What does not survive

* **178x end-to-end, 833x attention, 257x GDN.** All had a fallback-path
  denominator. Corrected: ~5.7x end to end, ~44x and ~16x per layer.
* **"Attention gains more than GDN because it offers more parallelism."**
  The spread narrows sharply once dequantization is removed (44x vs 16x,
  from 833x vs 257x), and the remaining difference is confounded with the
  window change, which was not separated. The explanation may still be right;
  the evidence offered for it was not.
* **"Same function, matching norms, therefore comparable."** Norms agreeing to
  0.02% establish that the two compute the same function. They say nothing
  about execution efficiency, and they are also not elementwise agreement —
  a norm is a scalar summary and can hide compensating per-element error.

## Lesson

A fallback path is written to be *correct*, not fast; timing one and calling it
a platform baseline flatters the accelerator by whatever factor the fallback is
inefficient — here 16.7x. Before quoting any A-vs-B speedup, check that B is
the best available implementation on B's hardware, and profile it at the
operator level: `aten::mm` at 6.6% of total time is a complete giveaway that
the thing being timed is not the computation of interest.
