# Qwen3.8-27B-FP8 single-request decode on Trn2

## Qualification

**The campaign missed the 25.00 ms gate.** The fastest exact build by median sweep p50 was **MLP tiles and batched SDK checks** at **33.016 ms** (30.29 decode tok/s), **8.016 ms above target**. The opt-in preset is `decode-mlp-bindings`. It matched all 6,144 output IDs and passed the boundary, A–B–A page reuse, seeded sampling, restricted-token and logprob comparisons. [Qualification data](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode25-2026-11-29/paired-report.json)

Each listed p50 comes from a separate profiling-disabled sweep of eight serial requests. Each sweep excluded one warmup. The decode rate is 1,000 divided by the median of the three sweep p50 inter-token intervals in milliseconds. The p95 pools 6,120 inter-token intervals across the 24 requests. TTFT is the median of those 24 requests. End-to-end output throughput divides 6,144 tokens by the total timed duration, including prefill. Pairs alternated control first, candidate first, control first. [Aggregated measurements](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode25-2026-11-29/aggregate-report.json)

| Full-model build | Sweep p50s, ms | Decode tok/s at median sweep p50 | Pooled p95, ms | Median TTFT, s | End-to-end output tok/s | Matching IDs |
|---|---|---:|---:|---:|---:|---:|
| Retained preset | 36.711 / 34.060 / 34.242 | 29.20 | 38.359 | 0.857 | 25.97 | 6,144 |
| Per-weight SDK checks | 37.020 / 35.641 / 36.064 | 27.73 | 38.434 | 0.858 | 25.44 | 6,144 |
| Batched SDK checks | 33.518 / 33.502 / 34.423 | 29.83 | 37.500 | 0.857 | 26.63 | 6,144 |
| MLP tiles | 33.732 / 33.439 / 36.097 | 29.65 | 38.016 | 0.857 | 26.42 | 6,144 |
| MLP tiles and batched SDK checks | 33.016 / 32.987 / 35.864 | 30.29 | 37.616 | 0.856 | 26.78 | 6,144 |

The control row contains the baselines paired with the two full-model MLP arms. The host-only experiments used their own matched original-SDK controls. The control sweeps varied with host dispatch time. [Batched SDK pairs](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode25-2026-11-29/bulk-report.json) · [Device-only pairs](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode25-2026-11-29/device-report.json) · [Combined pairs](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode25-2026-11-29/paired-report.json)

## Remaining time on the combined build

The combined build's four-rank live trace measured 27.488 ms on device and 5.892 ms between graphs. A collective replay of that loaded executable took 27.354 ms on rank zero. The component rows below use nonoverlapping device intervals from that replay. The between-graphs row uses a separate live measurement. [Live timestamps](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode25-2026-11-29/combined/diagnostic-candidate/trace-report.json) · [Device intervals](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode25-2026-11-29/combined/diagnostic-candidate/replay/components.json)

| Component | Combined, ms | Archived control, ms | Budget, ms | Above budget, ms |
|---|---:|---:|---:|---:|
| Gated DeltaNet, 48 layers | 11.338 | 11.334 | 8.000 | +3.338 |
| Between successive graphs | 5.892 | 6.322 | 3.000 | +2.892 |
| MLP, 64 layers | 10.212 | 10.232 | 9.000 | +1.212 |
| Full attention, 16 layers | 2.987 | 2.993 | 2.500 | +0.487 |
| Collectives and other graph work | 2.817 | 2.867 | 2.500 | +0.317 |

The largest measured host intervals were the last upload through scheduling (2.839 ms) and vocabulary-row arrival through the first upload (1.844 ms). The former included 1.503 ms before SDK input preparation, 0.315 ms in preparation and 0.827 ms from runtime entry to scheduling. Medians for the subintervals are independent. [Host timing breakdown](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode25-2026-11-29/combined/diagnostic-candidate/trace-report.json)

The final restart loaded the named preset through the serving launcher and reproduced the SHA-256 `d188d26be17280eddf9fb1ff0ea410a2abbfcbcd9754556d7abcac5990f3b4ec` and UUID `a25f742d0b66409f12526df3db08cdb7`. All 38 decode binary payloads matched the first combined build. In this slower window the device took 27.533 ms and the gap increased to 9.616 ms. The last upload to scheduling took 5.320 ms, including 3.243 ms before SDK preparation. The SDK still reused 1,059 bindings. The combined preset beat the matched baseline in the first two sweeps and was slower in the third. [Independent restart and host timing](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode25-2026-11-29/repeat-combined/diagnostic-candidate/trace-report.json) · [Executable comparison](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode25-2026-11-29/repeat-combined/preset-image-comparison.json)

## Reproduced control

The named `decode-29.65` preset runs the 0.29 single-request path with 512-column GDN projections, direct FP32 state-page writes, prepacked attention QKV and CPU sampling. It uses TP4/PP1, static batch one, optimization level 1, 1,024- and 4,096-token prefill buckets and a 4,096-token context. The checkpoint is `/mnt/s3/fs1/weights/Qwen3.8-27B-FP8`. Worker ranks 0–3 used CPU pairs (0,6), (1,7), (2,8) and (3,9). Each worker had 142 helper threads with the full CPU mask. [Run manifest](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode25-2026-11-29/manifest.json)

On one trn2.3xlarge, eight warmed serial requests with 1,024 input tokens and 256 output tokens measured 34.001 ms client p50, 36.160 ms p95, 0.857 s median TTFT and 26.68 end-to-end output tok/s. All 2,048 token IDs matched the retained build. The corresponding decode rate was 29.41 tok/s. The archived client p50 range was 33.708–34.939 ms. [Control sweep and trace](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode25-2026-11-29/control-report.json)

The isolated cache rebuilt a decode NEFF with SHA-256 `13854265c70df4820b13f2e37ec1b1e78be4e26e6ef7a31033fca6f4d7c18dd1`. The four-rank NRT capture identified its UUID as `f1933fecfe96436c6a1ca5e75bf06d1a`. All 38 binary payloads matched the archived decode executable. The container changed because the rebuild recorded different debug information. [Executable comparison](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode25-2026-11-29/control/image-comparison.json)

The four-rank instrumented request covered 32 executions and 31 transitions. The archived values in the table use the same token window of the first archived request. Over all eight archived windows, the graph and gap measured 27.430 and 6.322 ms respectively. Each column reports independent medians. [New control](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode25-2026-11-29/control-report.json) · [Archived window](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode25-2026-11-29/archived-trace-report.json)

| Interval | New control, ms | Archived request, ms |
|---|---:|---:|
| First rank starts to last rank finishes | 27.417 | 27.418 |
| Last rank finishes to next graph starts | 7.727 | 6.353 |
| Last rank finishes to vocabulary row ready | 0.731 | 0.629 |
| Vocabulary row ready to first upload | 2.188 | 1.914 |
| First upload begins to last upload completes | 0.442 | 0.396 |
| Last upload completes to runtime scheduling | 4.094 | 3.212 |
| Runtime scheduling to next graph starts | 0.317 | 0.257 |

## Numerical comparisons

Each four-layer probe loads checkpoint shards for three GDN layers and one full-attention layer on all four TP ranks. It checks BF16 output, the complete FP32 backing pages including convolution history and padding, and the attention K/V caches after each token. The six-step workload carries state, recycles pages and covers inactive and reordered batch rows. A second workload starts from nonzero K/V and exercises a shuffled physical block table at positions 0, 798, 799, 800, 801, 4094 and 4095.

Both deployed GDN reductions contract the full 128-key dimension. The compiler groups three value heads per key in a 384-column moving tile. The single-head alternative keeps the 128×128 tile on chip through decay, both FP32 reductions, the delta update and direct writeback. Both that implementation and the three-head version changed carried state. An initial same-graph diagnostic also changed the reference output. To isolate the arithmetic, a separate exact reference graph emitted the normalized inputs, memory reduction, unrounded output and updated state. A second executor ran the NKI kernel with those inputs and an independent copy of the previous token's page. All three results matched bit for bit for all 72 layer/rank/step comparisons. The fused graph diverges when integrated with the layers. Keeping the reductions compiled and fusing direct page read, mask and decay passed the full-state gate. [Independent reduction comparisons](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode25-2026-11-29/independent-reduction-report.json)

### Four-layer hardware timings

The hardware replay times below come from the rank-zero trace of a four-rank collective replay. Rows with three captures give their median. Each exactness result compares all 24 rank/step outputs and all recurrent and attention caches. [Probe digests and replay timings](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode25-2026-11-29/block-report.json)

| Change | Four-layer replay, ms | Captures | Exact |
|---|---:|---:|---|
| Control | 1.894 | 3 | Yes |
| One complete GDN head at a time | 1.981 | 1 | No |
| Three GDN value heads per key | 1.893 | 1 | No |
| NKI page read, mask and decay with compiled reductions | 1.936 | 3 | Yes |
| FP8 MLP load-ahead and new gate/up and down tiles | 1.898 | 3 | Yes |
| Gather valid KV pages and share KV across query heads | 1.960 | 3 | Yes |
| Compute QK while reading each page | 2.263 | 1 | Yes |
| Compute both QK and PV from physical pages | 2.211 | 3 | No |

In the attributed four-layer replay, the single-head kernel cut spill saves from 6.47 to 1.80 MB and reloads from 8.99 to 4.35 MB per rank. The three GDN intervals took 0.858 ms versus 0.762 ms for control. The grouped-head version also cut traffic and took 0.785 ms across those intervals. The lower traffic did not translate into lower GDN latency. [Device counters and component times](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode25-2026-11-29/block-components.json)

The MLP schedule loads the next weight tile before the current tile finishes. For the single-token FP8 row-quantized shape it uses 512-wide gate/up tiles and caps down-projection output tiles at 1,024. Ten of 40 binary payloads changed. The three-capture median was 0.004 ms above control, within the 0.021 ms span of the control captures. This was the fastest exact device change in the screen. The full-model test uses this schedule for all 64 MLP layers. [MLP payload comparison](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode25-2026-11-29/block-1-mlp-final/replay/images.json)

The valid-page gather passed all 28 boundary rank/step comparisons through position 4095. The version that also streamed PV changed 20 of 24 BF16 outputs in the six-step probe. The batch-two and batch-eight fallback runs matched all 48 checked rank/steps with GDN, attention and MLP switches enabled. [Probe and boundary results](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode25-2026-11-29/block-report.json)


## Host dispatch on the control executable

The isolated TorchNeuron checkout is pinned to `b1b6c66a2be28bce3bed6ef20632f0d3164119ef`. The worker tags model parameters after loading the weights. The executor caches zero-copy bindings per executor and device. It takes tokens, positions, block tables, mutation targets and relayout inputs from the current invocation. New executor instances start with empty bindings. The executor suite passed 116 tests, 14 conversion tests passed, and the serving worker suite passed 23 tests. A Neuron device test replaced a weight and remapped a page, then checked the new weight's value and both pages. [Pinned SDK diff](</mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode25-2026-11-29/experiments/torch-neuronx-b1b6c66.patch>) · [Device test](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode25-2026-11-29/device-binding.log)

All three alternating pairs reused the same warmed workers and decode executable. Each arm matched the reference on all 6,144 IDs. Both arms also matched the boundary, A–B–A reuse, restricted-token, seeded-sampling and logprob results. The first binding implementation raised the client median in each pair. End-to-end throughput includes prefill. [Per-sweep metrics and comparisons](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode25-2026-11-29/host-report.json)

| Serving arm | Client p50 by sweep, ms | Client p95 by sweep, ms | Median TTFT by sweep, s | End-to-end output tok/s by sweep |
|---|---|---|---|---|
| Original SDK | 34.906 / 34.393 / 34.907 | 38.111 / 37.773 / 38.211 | 0.859 / 0.857 / 0.858 | 25.90 / 26.22 / 25.89 |
| Per-weight SDK checks | 37.020 / 35.641 / 36.064 | 38.578 / 38.360 / 38.372 | 0.858 / 0.858 / 0.858 | 25.10 / 25.67 / 25.54 |

Of 1,156 decode inputs, 1,059 reused immutable weight bindings. The initial patch cut median SDK preparation from 0.846 to 0.668 ms. The total traced graph gap increased from 8.560 to 9.023 ms. The interval between the last upload and the start of SDK preparation was 2.566–2.875 ms, and runtime entry to scheduling was 1.125–1.229 ms. Worker handoff took 0.699–0.799 ms. Times for nested calls overlap. [Original trace](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode25-2026-11-29/host/diagnostic-control/trace-report.json) · [Binding trace](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode25-2026-11-29/host/diagnostic-candidate/trace-report.json)

The compiled model's PyTorch frame wrapper consumed 1.26 ms of self time per decode step on one profiled rank. A separate three-second CPU sample across all four worker processes attributed 76.4% of user-mode samples to four Neuron runtime progress threads. The largest symbols included request progression and notification-queue polling. These CPU shares include activity while the device graph runs. [Python timings](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode25-2026-11-29/host/cpu-report.json) · [Per-thread samples](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode25-2026-11-29/host/native-profile/per-thread.txt)

The follow-up SDK implementation checks immutable tensor identities and batches their dtype, device, shape and stride checks using the pinned PyTorch native tensor guard. Missing or replaced bindings take the full input-preparation path. SDK preparation took 0.411 and 0.314 ms in two diagnostic windows. On the nearer original-SDK window it took 0.823 ms. The respective graph gaps were 8.059, 6.048 and 6.345 ms. Reapplying PyTorch's recursive guard classifier found exactly 497 already-classified roots in each of three compiled graphs on each rank. The second window therefore exercised the same bulk binding algorithm. The shipping SDK patch passed 206 executor, alias, relayout, conversion and input-mutation tests, including its on-device bulk invalidation regression. A hardware check also validated an in-place weight layout change, replacement and remapped-page writeback. [Bulk-binding trace](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode25-2026-11-29/host/diagnostic-followup/trace-report.json) · [Unmodified SDK trace](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode25-2026-11-29/host/tags-diagnostic-control/trace-report.json) · [SDK test results](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode25-2026-11-29/shipping-sdk-tests.log) · [Hardware test](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode25-2026-11-29/bulk-device.log)

An initial attempt to identify the runtime polling threads while idle ended its server session before producing a measurement. On a fresh server, an external sampler identified one progress thread per rank during 32 live decode steps. Pinning those four helpers to the spare logical CPUs 4, 5, 10 and 11 increased client p50 from 34.423 to 36.012 ms. All 2,048 IDs matched. The pinned capture measured 27.400 ms on device and 7.028 ms between graphs. The experiment restored all four original CPU masks. The qualifying presets retain the recorded affinity. [Placement and client sweep](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode25-2026-11-29/repeat-control/progress-screen) · [Runtime trace](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode25-2026-11-29/repeat-control/pins-diagnostic-candidate/trace-report.json)

## Running the presets

Use the Native 2.14 Python environment with vLLM 0.29. On the recorded host, the archived environment setup selects both packages. The setup instructions restore the same environment on a fresh measurement path. [Environment and reproduction commands](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode25-2026-11-29/reproduce.md)

The reference configuration runs with the original nkilib installed in the Native environment.

```bash
source /tmp/vllm-qwen-029-tests/env.sh
TORCH_NEURONX_CACHE_IMMUTABLE_WEIGHTS=0 BENCH_PRESET=decode-29.65 \
  bash tools/qwen3_5/serve_27b_fp8_tp4_bench.sh 18318
```

For the combined preset, use an isolated Native environment with TorchNeuron installed from commit `b1b6c66a2be28bce3bed6ef20632f0d3164119ef`. Apply the SDK patch to its editable source checkout. The patch changes Python code and includes the weight-replacement regression tests. Create a private copy of the installed nkilib package and apply the tile-schedule patch there. The following commands run from the serving repository and assume that `SDK_SOURCE` names that editable checkout. [SDK patch](../../tools/qwen3_5/patches/torch-neuronx-b1b6c66-immutable-weights.patch) · [nkilib patch](../../tools/qwen3_5/patches/nkilib-0.7.0-qwen-decode-mlp.patch)

```bash
repo=$PWD
test "$(git -C "$SDK_SOURCE" rev-parse HEAD)" = b1b6c66a2be28bce3bed6ef20632f0d3164119ef
git -C "$SDK_SOURCE" apply --check "$repo/tools/qwen3_5/patches/torch-neuronx-b1b6c66-immutable-weights.patch"
git -C "$SDK_SOURCE" apply "$repo/tools/qwen3_5/patches/torch-neuronx-b1b6c66-immutable-weights.patch"
export QWEN_DECODE_NKILIB_ROOT="$(mktemp -d)"
nkilib_source="$(python -c 'import nkilib; from pathlib import Path; print(Path(nkilib.__file__).parent)')"
cp -a "$nkilib_source" "$QWEN_DECODE_NKILIB_ROOT/nkilib"
patch -d "$QWEN_DECODE_NKILIB_ROOT" -p1 < "$repo/tools/qwen3_5/patches/nkilib-0.7.0-qwen-decode-mlp.patch"
BENCH_PRESET=decode-mlp-bindings bash tools/qwen3_5/serve_27b_fp8_tp4_bench.sh 18318
```
