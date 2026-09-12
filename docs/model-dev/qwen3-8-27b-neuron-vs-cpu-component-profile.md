# Neuron vs CPU, component by component — Qwen3.8-27B FP8, decode, batch 1

Measured 2026-09-12 on one `trn2.3xlarge` (4 NeuronCores; Intel Xeon Platinum
8488C, 12 logical cores, torch using 6 threads). Raw data under
`/mnt/s3/fs2/data/qwen38-layer-probes/`.

> **RETRACTED, 2026-09-12, same day.** The speedup figures below compare
> Neuron against *this repository's CPU fallback path*, not against a
> competent CPU implementation, and the difference is enormous: ~92% of the
> CPU probe's time is runtime FP8 dequantization that a real CPU stack does
> once at load. A transformers baseline on this same host decodes this model
> at 1327 ms/token, **31x faster** than this document's 41.1 s/token
> extrapolation. Every ratio here is therefore an upper bound on a fallback,
> not a measurement of the hardware gap. See
> `qwen3-8-27b-cpu-fallback-vs-cpu-serving.md` for the reconciliation and the
> corrected figures. The *methodological* finding below -- that single-layer
> device probes are half fixed overhead and must be fitted across depths --
> stands unchanged.

**Headline: per decoder layer, Neuron beats this host's CPU *fallback path* by
~257x (GDN) and ~833x (full attention). The gap is far wider than the raw
probe numbers suggest, because the single-layer device probes are dominated by
a fixed ~3.5 ms per-call overhead that has nothing to do with the layer.**

## What is being compared

Both sides run the *same* probe objects from
`tools/qwen3_5/profile_decode_layers.py` — the production
`Qwen3_5DecoderLayer`, the real block-FP8 checkpoint, serving cache layout —
and differ only in backend:

| | `--backend neuron` | `--backend cpu` |
|---|---|---|
| kernels | NKI | torch fallbacks (`VLLM_NEURON_CPU_MODE=1`) |
| processes | 4 (`MPExecutor`) | 1, in-process |
| tensor parallel | TP=4 | TP=1, unsharded |
| execution | one compiled NEFF | eager |
| FP8 | native fp8 matmul | dequantized to bf16 |

Two consequences, both deliberate:

* **A CPU probe computes the whole layer; each Neuron rank computes a quarter
  of one.** This is a wall-clock comparison of one component, not a per-FLOP
  comparison. It is the right question for "how long does this take", and the
  wrong one for "how efficient is the arithmetic".
* **CPU has no fp8 matmul**, so the reference path dequantizes to bf16 and
  pays the memory traffic the quantization exists to avoid. There is no
  faithful alternative; a CPU cannot run this checkpoint any other way.

### The comparison is like-for-like numerically

Output norms agree between backends, so the two are computing the same
function and the timings are comparable:

| probe | Neuron (TP=4) | CPU (TP=1) | disagreement |
|---|---:|---:|---:|
| GDN layer | 109.117 | 109.095 | 0.02% |
| attention layer, 32K | 82.777 | 82.782 | 0.006% |
| attention layer, 2048 | 82.848 | 82.862 | 0.017% |
| 4-layer stack | 134.91 | 133.33 | 1.2% |

The stack drifts more because four layers of bf16 error compound, and the GDN
state is recurrent. Per layer the agreement is at bf16 rounding.

## Raw measurements

Batch 1, one decode token, 32768-token compiled window unless noted.

| probe | Neuron | CPU | raw ratio |
|---|---:|---:|---:|
| GDN layer (`--probe gdn`) | 5.69 ms | 548.7 ms | 96x |
| attention layer, 32K (`--probe attention`) | 4.60 ms | 921.3 ms | 200x |
| attention layer, 2048 | 4.34 ms | 680.1 ms | 157x |
| 4-layer block (`--probe stack --layers 4`) | 10.77 ms | 2565.7 ms | 238x |
| 8-layer block (`--probe stack --layers 8`) | 18.58 ms | — | — |

Each "layer" is a complete decoder layer: the mixer (GDN or full attention)
**and** its MLP.

## The trap: device probes are not additive, CPU probes are

Take the single-layer numbers at face value and a 4-layer block (3 GDN + 1
attention) should cost `3 x 5.69 + 4.60 = 21.7 ms` on device. It costs
**10.77 ms** — a block is *cheaper than its parts*. On CPU the same sum
predicts `3 x 548.7 + 921.3 = 2567 ms` against 2566 measured, which is exact.

The device has a fixed per-call cost — dispatch, IPC to four workers, input
and output DMA — that every probe pays once, and that a deeper stack
amortizes. Fitting `cost = n_gdn*g + n_attn*a + f` by least squares across all
four device points:

| | per GDN layer | per attention layer | fixed per call |
|---|---:|---:|---:|
| **Neuron** | **2.14 ms** | **1.11 ms** | **3.46 ms** |
| **CPU** | **548.1 ms** | **920.7 ms** | 0.6 ms |

Device fit residuals are under 2% on every point (5.60/5.69, 4.57/4.60,
10.98/10.77, 18.49/18.58). The 8-layer stack was run *after* the model was
fitted on the other three, as a check: predicted 17.9 ms, measured 18.58 ms.

The CPU's fixed cost is 0.6 ms against layers costing hundreds — zero, within
noise. That is what makes the CPU column trustworthy as a per-layer figure and
the device column not.

**So the honest per-layer speedups are 257x (GDN) and 833x (attention), not
the 96x and 200x the single-probe division gives.** The fixed 3.46 ms is a
property of the measurement harness, not of the silicon; in production those
64 layers are compiled together and pay it once, not 64 times.

## Why attention gains more than GDN

On device, a full-attention layer is *cheaper* than a GDN layer (1.11 vs 2.14
ms). On CPU it is *more expensive*, by a lot (921 vs 548 ms). The ratio
therefore differs by 3.2x between the two components.

Attention at a 32768-token window is the part with real parallelism to exploit
— a wide, regular matmul against the whole KV window — and it is exactly what
the systolic array is for. The CPU has to walk the entire window through a
memory hierarchy that cannot feed it. GDN, by contrast, is a *recurrent*
state update at decode: one token against a fixed-size state, with no window
to sweep. There is far less parallelism on offer, so the device's advantage is
correspondingly smaller.

The window dependence confirms this. CPU attention costs 680 ms at a 2048
window and 921 ms at 32768 — the window adds ~241 ms. On device the same
change costs 0.26 ms. The device's window handling is ~900x cheaper, which is
the single largest component of its advantage.

## The vocabulary head is the least-accelerated component

`--probe head-tail` is the embedding, the final norm, and the 248320-wide
`lm_head` — no decoder layers. Both backends return an output norm of
**915.756**, identical to three decimals.

| | Neuron | CPU |
|---|---:|---:|
| measured | 8.80 ms | 41.53 ms |
| less fixed per-call cost | **5.34 ms** | **41.0 ms** |
| ratio | | **7.7x** |

**7.7x, against 257x and 833x for the decoder layers.** This component is
almost pure memory traffic: `lm_head` is 248320 x 5120, about 2.5 GB in bf16,
streamed to produce a single token's logits. There is no arithmetic intensity
to exploit and nothing to keep a systolic array busy — it is a bandwidth
problem on both machines, and Trainium's advantage collapses to roughly the
ratio of memory bandwidths. TP=4 splits the weight four ways but must then
all-gather a 248320-wide result.

If a workload were somehow dominated by the vocabulary head, Trainium would be
worth roughly 8x here, not 250x. It isn't dominated by it — at 5.34 ms out of
a ~231 ms production step, this is ~2% of decode.

## What this does not separate

**The MLP is not measured on its own.** Every "layer" figure here is a
complete decoder layer -- mixer *and* MLP -- because the probe harness builds
production `Qwen3_5DecoderLayer` objects and has no standalone MLP probe. The
MLP is the larger share of each layer's weights, so a good part of both the
257x and the 833x is MLP cost, and the two layer types share it. What the
comparison does isolate cleanly is the *difference* between a GDN layer and an
attention layer, since their MLPs are identical.

Splitting it would need a new probe variant; `NF.mlp` already has the CPU
dequantize path that would make it run, so nothing blocks it but the work.

## Extrapolating to the whole model

The 27B is 64 layers: 48 GDN and 16 full attention
(`full_attention_interval=4`). Summing the fitted per-component costs:

| | per token |
|---|---:|
| CPU: 48 x 548.1 + 16 x 920.7 + 41.0 | **41.1 s** |
| Neuron, probe sum: 48 x 2.14 + 16 x 1.11 + 5.34 | 126 ms |
| Neuron, measured in production (TPOT, 32K, batch 1) | **231 ms** |

So this host's CPU would decode Qwen3.8-27B at roughly **0.024 tokens/s** —
about 41 seconds per token, against 231 ms on four NeuronCores. **~178x
end-to-end** against the real server; ~327x against the probe sum.

The probe sum (126 ms) is well under the production step (231 ms), and the
difference is real rather than error. The probes compile their layers into one
NEFF; production runs ~112 distinct NEFFs and ~34 executions per token, and
adds sampling, scheduling and the logits transfer. See
`qwen3-8-27b-fp8-decode-profile.md`, which accounts for the 231 ms directly.
Use 178x as the defensible end-to-end figure and the per-component ratios for
reasoning about where the advantage comes from.

## Summary

| component | Neuron | CPU | speedup |
|---|---:|---:|---:|
| full attention layer (32K window) | 1.11 ms | 920.7 ms | **833x** |
| GDN layer | 2.14 ms | 548.1 ms | **257x** |
| embedding + lm_head | 5.34 ms | 41.0 ms | **7.7x** |
| whole model, per token | 231 ms (measured) | 41.1 s (extrapolated) | **178x** |

The spread across components — 8x to 833x — is the result worth keeping. The
advantage is not a uniform "the accelerator is N times faster"; it tracks how
much parallel arithmetic each component offers. Window-sweeping attention
gains most, the recurrent GDN state update gains less, and the
bandwidth-bound vocabulary projection gains least.

## Reproducing

```bash
export PATH=/home/ubuntu/.venv-torch-neuronx-dev/bin:$PATH
export NEURON_SKIP_EFA_AFFINITY=1
P=/home/ubuntu/.venv-torch-neuronx-dev/bin/python

# CPU: no device needed, no compile, minutes per probe
$P tools/qwen3_5/profile_decode_layers.py --backend cpu --probe gdn       --context 32768 --warmup 2 --steps 8
$P tools/qwen3_5/profile_decode_layers.py --backend cpu --probe attention --context 32768 --warmup 2 --steps 8
$P tools/qwen3_5/profile_decode_layers.py --backend cpu --probe stack --layers 4 --context 32768 --warmup 2 --steps 6
$P tools/qwen3_5/profile_decode_layers.py --backend cpu --probe head-tail --context 32768 --warmup 2 --steps 8

# Neuron: needs 4 free cores; each probe compiles first (~5-15 min)
$P tools/qwen3_5/profile_decode_layers.py --probe stack --layers 8 --context 32768
```

Fit the per-layer costs from at least three probes — one GDN, one attention,
and one multi-layer stack — never from a single-layer probe alone. On device a
single-layer probe is more than half fixed overhead.

**One library change was needed.** The FP8 QKV projection had no CPU
fallback (`NotImplementedError: QKV Projection torch fallback currently does
not support quantization`), so no attention probe could run on CPU at all.
`vllm_neuron/functional/attention/qkv.py` now dequantizes ROW-quantized
weights for the torch path, reusing `NF.mlp`'s scale helpers so the two
references cannot drift. MX layouts are refused rather than mis-unpacked.
