# Qwen3.8-27B-FP8 single-stream decode on Trn2

The release gate is a client p50 inter-token interval of **25.00 ms or less in each of three warmed sweeps**, equivalent to at least **40 decode tok/s**. The retained control is `BENCH_PRESET=decode-mlp-bindings`. It previously measured 33.016, 32.987 and 35.864 ms, with a median of **30.29 decode tok/s**. [Retained qualification](qwen3-8-27b-decode-25ms-0.29.md)

The workload uses one Trn2.3xlarge, four tensor-parallel ranks, batch one, the 4,096-token context, the production CPU sampler and one token per streamed event. Each sweep excludes one warmup and times eight serial 1,024-input, 256-output requests. Each request contributes 255 inter-token intervals. Decode tok/s is 1,000 divided by the sweep p50 in milliseconds.

## Client decode qualification

**The installed preset measured 30.25 decode tok/s at a median sweep p50 of 33.060 ms. It missed the 40 tok/s target by 8.060 ms per token.** The table shows three matched, profiling-disabled pairs across two fully warmed server starts, in control-first, candidate-first and control-first order. Both rows used the deployed MLP and the same patched SDK. [Release sweeps and numerical checks](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode40-implementation-2026-11-29/release-results.json)

| Full-model serving build | Three client p50s, ms | Decode tok/s at median p50 | Three client p95s, ms | Matching output IDs |
|---|---|---:|---|---:|
| Retained MLP and SDK bindings | 33.265 / 33.052 / 33.067 | 30.24 | 35.124 / 34.098 / 33.986 | 6,144 / 6,144 |
| Prepared single-token metadata | 33.186 / 33.014 / 33.060 | 30.25 | 35.288 / 34.033 / 34.485 | 6,144 / 6,144 |

The metadata preset was faster in 16 of 24 paired requests. The median request-level p50 difference was -0.041 ms. All 6,144 IDs matched, as did A–B–A page reuse, seeded and restricted sampling, and logprobs. Separate live requests matched IDs and top-three logprobs at one input token, across physical position 800, and at the 4,096-token context limit. The earlier prototype and the installed preset together gave 32.980, 32.990 and 33.186 ms across the first three pairs. Only measurements of the installed implementation enter the table. [Paired request statistics](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode40-implementation-2026-11-29/decode-report.json) · [Prototype pairs](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode40-implementation-2026-11-29/paired-results.json) · [Release boundary details](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode40-implementation-2026-11-29/server3/candidate/physical-page.json)

## Device screens

The real-weight TP4 probe contains three Gated DeltaNet layers, one full-attention layer and four MLPs. Each correctness comparison covers every rank and decode step, including the BF16 output, whole FP32 recurrent and convolution pages, and K/V caches. The timings below use the loaded four-layer executable in collective replay. [Screen results](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode40-implementation-2026-11-29/device-results.json)

| Four-layer executable | Exact | Median device ms | Evidence |
|---|---|---:|---|
| Retained control | Yes | 1.888 | Three replays spanned 1.888–1.910 ms. |
| Issue Z before QKV | Yes | 1.891 | All 40 machine payloads matched control. |
| Pair a complete QKV projection with one Z tile | No | 1.921 | State, output and K/V differed in all 24 comparisons. |
| Interleave individual QKV and Z tiles | No | 2.018 | Outputs, carried state and K/V differed on all 24 rank/step comparisons. One replay. |
| Pack down-projection panels | Yes | 1.910 | The source stride fell from 5,120 to 1,024 or 512. The block still issued 816 weight copies for 89,128,960 bytes. |
| Group 17 FP8 contractions per weight load | Yes | 2.112 | 48 down-weight copies for the same 89,128,960 bytes. Median MLP time rose from 0.660 to 0.892 ms. |
| Group two FP8 contractions and alternate buffers | Yes | 2.160 | 408 copies and 0.945 ms in MLP, across three replays. |
| Fuse sigmoid and multiply into attention output projection | No | 1.770 | K differed in all 24 comparisons and BF16 output in 20. |
| Fuse multiply with an externally computed sigmoid | No | 1.768 | The same comparisons failed. V and recurrent state matched in both attention experiments. |
| Read valid pages and fuse the output multiply | No | 1.978 | K, V and recurrent state matched. BF16 output differed on 20 of 24 comparisons. |

Issuing Z early preserved the full BF16 contraction. In the first capture the three GDN windows took 782.98 µs together versus 771.62 µs on control. Relative to the preceding collective, the summed time through the last output-projection matmul was 749.84 versus 736.11 µs. The weight-panel experiment retained a single packed FP8 copy and restored logical column order for fallback shapes. A CPU round trip recovered all 22,282,240 bytes of a random FP8 tensor with the checkpoint shard shape. [GDN markers](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode40-implementation-2026-11-29/early/gdn-markers.json) · [FP8 pack checks](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode40-implementation-2026-11-29/panel-check.log)

All 28 boundary comparisons matched the control with the panel-packed weights and early Z projection, including shuffled physical pages at positions 798, 799, 800, 801, 4094 and 4095. Batch sizes two and eight also matched with padding, reordered rows and page reuse. The grouped formats initially hit a Neuron compiler assertion while restoring the original column order on the fallback path. Replacing that transpose with an NKI tile copy produced exact results for the 17-tile format at batch two and the two-tile format at batch eight. [Boundary and fallback results](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode40-implementation-2026-11-29/device-results.json)

## Where the deployed graph spends its time

The loaded 64-layer decode executable measured 27.354 ms in a collective replay. Gated DeltaNet used 11.313 ms, MLPs 10.213 ms, full attention 2.992 ms, collectives 1.689 ms and other graph work 1.146 ms. With host dispatch reduced to zero, this executable would still exceed the 25 ms budget by 2.354 ms. [Full-model device intervals](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode40-implementation-2026-11-29/full-live/replay/components.json)

On the first server, a 32-step, four-rank capture measured 27.413 ms executing the control graph and 5.937 ms between executions. With cached metadata those medians were 27.379 and 5.918 ms. Both paths loaded decode SHA-256 `d188d26be17280eddf9fb1ff0ea410a2abbfcbcd9754556d7abcac5990f3b4ec`. The largest host intervals in the prototype trace were 2.779 ms from the last upload to scheduling and 1.808 ms from the sampled vocabulary row arriving to the first upload. [Control capture](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode40-implementation-2026-11-29/server1/diagnostic-control/trace-report.json) · [Metadata capture](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode40-implementation-2026-11-29/server1/diagnostic-candidate/trace-report.json)

## Direct dispatch diagnostic

A terminal request continued for 32 greedy tokens on pages it already owned, using the production CPU sampler. The compiled-model loop calls the normal model directly. The bound loop feeds the warmed SDK executor the current token, absolute and rotary positions, slot mappings and cached lengths. It preserves the SDK's validation and alias writeback. Each loop exactly reproduced the ordinary request's 32 full logits and output IDs on all four ranks, plus each rank's 48 whole GDN state pages and 32 active K/V entries. An earlier pilot kept rotary positions fixed and failed every logit comparison despite matching the IDs. Its timings were excluded. [First restart](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode40-implementation-2026-11-29/server2/direct-report.json) · [Second restart](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode40-implementation-2026-11-29/server3/direct-report.json)

| Restart | Isolated call | Device, ms | Between graphs, ms | Sample-to-sample, ms |
|---|---|---:|---:|---:|
| First | Compiled model | 27.439 | 7.260 | 34.899 |
| First | Bound SDK executor | 27.520 | 4.712 | 32.263 |
| Second | Compiled model | 27.603 | 5.919 | 33.500 |
| Second | Bound SDK executor | 27.589 | 3.172 | 30.830 |

A separate scheduler-integrated experiment ran the warmed Dynamo code after checking its existing guard manager on each step. All four ranks dispatched it and 256/256 IDs matched. Its paired short screen measured 33.404 ms against 33.390 ms through normal dispatch. The four-rank diagnostic measured 5.796 ms between graphs. The release preset retains normal compiled-model dispatch. [Paired guarded screen](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode40-implementation-2026-11-29/server3/guarded-comparison.json) · [Guarded trace](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode40-implementation-2026-11-29/server3/diagnostic-guarded/trace-report.json)

At the planned 3.00 ms host gap, a 25.00 ms interval leaves 22.00 ms for the device. The measured full-model graph needs about 5.4 ms of device savings to fit that budget. Gated DeltaNet and MLP together use 21.526 ms in the loaded executable. The screened changes to those regions either increased total device time or changed numerical results.

## Running the opt-in preset

Use the same pinned TorchNeuron immutable-weight patch and nkilib MLP overlay as the retained `decode-mlp-bindings` preset. From the prepared Native 2.14 environment and serving checkout, run the following command. [Dependencies and setup](qwen3-8-27b-decode-25ms-0.29.md#running-the-presets)

```bash
BENCH_PRESET=decode-prepared-metadata bash tools/qwen3_5/serve_27b_fp8_tp4_bench.sh 18318
```

The worker reuses each layer group's metadata for a synchronous single-token step while the request, model, KV configuration and physical block-table objects match. It refreshes the slot mapping and cached length on each call. Request changes and page remaps take the ordinary metadata-building path. The launcher also accepts `decode-mlp-bindings` and `decode-29.65`. [Runner implementation](../../vllm_neuron/vllm/worker/single_token_metadata.py) · [Runtime configuration](../design/vllm/additional-config.md#reuse_single_token_metadata)

The worker and cache-metadata suites passed 34 tests, including a live-table remap that keeps the previous step's view valid. The archived source patches reproduced all seven serving files and all four experimental nkilib overlays in isolated copies. [Test results](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode40-implementation-2026-11-29/runner-tests.log) · [Reproduction instructions](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode40-implementation-2026-11-29/reproduce.md)
