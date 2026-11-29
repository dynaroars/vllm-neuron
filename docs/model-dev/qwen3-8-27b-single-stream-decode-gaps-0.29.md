# Qwen3.8-27B-FP8 single-stream decode gaps on vLLM-Neuron 0.29

On one trn2.3xlarge, the retained TP4/PP1 build at `c58e302` delivered **29.65 decode tok/s**. Reaching 40 requires cutting the warmed client p50 from **33.731 to 25.000 ms/token**. Each of three sweeps ran eight serial requests with 1,024 prompt and 256 output tokens against a 4,096-token context. The three client p50s were 33.708, 33.731 and 34.939 ms. All 6,144 output IDs matched the release. The measured settings include CPU sampling, the batch-one worker path, 512-column GDN projections, direct state-page writes and prepacked attention QKV. [Benchmark and configuration](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode40-followup-2026-11-29/README.md)

## Budget for 40 tok/s

The live trace covered 256 decode steps across all four ranks. The median graph span was 27.430 ms, the finish-to-next-start interval was 6.322 ms, and the client interval in the same windows was 33.783 ms. The component times below come from the rank-zero hardware replay of the same executable, which took 27.427 ms. The targets are engineering allocations. [Live trace verification](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode40-followup-2026-11-29/verification.json) · [Component times](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode40-followup-2026-11-29/full-replay/components.json)

| Part of the step | Measured ms/token | Target ms/token | Saving needed |
|---|---:|---:|---:|
| Gated DeltaNet (48 layers) | 11.334 | 8.0 | 3.334 |
| MLP (64 layers) | 10.232 | 9.0 | 1.232 |
| Full attention (16 layers) | 2.993 | 2.5 | 0.493 |
| Collectives and other graph work | 2.867 | 2.5 | 0.367 |
| Between successive graphs | 6.322 | 3.0 | 3.322 |

## Gated DeltaNet

**Start with the one-token FP32 state update and its handoff to the output projection.** In each GDN interval, take the end of the last QKV matmul and the start of the first output-projection matmul for the same layer, across both physical cores. The intervening interval totals **8.435 ms over 48 layers**, with a median of 173.85 µs/layer. It includes the convolution, gates, recurrent update, norm, concurrent Z projection and waits. The 8 ms GDN target requires about **69 µs/layer** off the full interval. A first experiment is to keep a head's FP32 state tile on chip through decay, both reductions and direct page writeback. Preserve the deployed reduction order and compare carried state after every step. The previous value-sliced kernels changed it. [Recurrence](../../vllm_neuron/model/qwen3_5/gated_deltanet.py) · [Four-layer experiments](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode40-followup-2026-11-29/README.md)

The current output-tiled matmul instructions are attributed 2.768 GB of HBM reads per rank across the three large projections. This matches one BF16 copy of the TP-local QKV, Z and output weights to rounding. The rank-local shapes per layer are 2,560 × 5,120, 1,536 × 5,120 and 5,120 × 1,536. The duplicate-copy estimate from the older graph would overstate the opportunity here. The state-add line is attributed 37.75 MB of spill saves and the following output reduction 37.75 MB of reloads. Those are source-attributed bytes, while the 8.435 ms is elapsed time between instructions. [Decode executable and rank-zero device trace](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode40-followup-2026-11-29/full-replay)

## Host dispatch

For each of the 248 transitions, start at the last rank to finish the old graph and end at the first rank to start the next. Use that next-launching rank's runtime events as intermediate timestamps. Each entry below is the median of the eight per-request medians. The whole interval independently reproduces 6.322 ms. [Live NRT capture](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode40-followup-2026-11-29/server-candidate-trace/live/nrt)

| Observed interval | ms/token |
|---|---:|
| Old graph finishes → vocabulary-row copy completes | 0.632 |
| Vocabulary row ready → first input upload starts | 1.883 |
| First input upload starts → last one completes | 0.395 |
| Last input upload completes → runtime scheduling call begins | **3.172** |
| Runtime scheduling call begins → next graph starts | 0.260 |

The final upload time is the end of the last host-to-device `io_xu_complete` event. Runtime scheduling begins at `nrta_execute_schedule`. The 12 input transfers on the next-launching rank total 92 bytes per token. The 496,640-byte vocabulary copy itself takes 0.060 ms at the median.

The first host experiment should cache the static part of graph input preparation and bind only changing token, position and cache metadata each step. The graph takes 1,156 inputs. A separate CPU profile of the preceding build found 1.57 ms/step in the SDK's `_prepare_inputs`. That identifies a candidate within the 3.172 ms interval. An A/B on the retained build is needed to measure the saving. The 1.883 ms interval is a second place to instrument host sampling, scheduler/worker handoff and preparation for the next token. The NRT timestamps alone cannot divide that interval among them. [Graph inputs](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode40-followup-2026-11-29/full-replay/graphs.json) · [Earlier worker timing](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/further-improvement/profile-comparison.json)

## MLP, attention and collectives

- **MLP** needs about 19 µs per layer. The FP8 gate/up and down weight-load instructions account for 2.852 and 1.426 GB per rank per token respectively. Test a batch-one tile schedule that overlaps the next weight load with the current tile's compute. Check the generated executable and time the full graph. An earlier prefetch setting produced identical binaries. [MLP implementation](../../vllm_neuron/model/qwen3_5/model_fp8.py) · [Prefetch binary comparison](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode40/aligned/prefetch-image-comparison.json)
- **Full attention** needs about 31 µs per layer. The current path gathers every addressed KV block, repeats KV across query groups, then masks by position. A page-aware decode kernel can consume valid blocks directly. The two gather lines account for 105 MB of source-attributed reads per rank at this bucket. Measure short prompts and the 4,096-token boundary. [Attention implementation](../../vllm_neuron/model/qwen3_5/model.py) · [Prior context-bucket comparison](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/context-comparison.json)
- **Collectives** occupy 1.699 ms in total. There are 129 all-reduces, one all-gather and one barrier. Other graph work takes 1.169 ms. The combined target needs 0.367 ms from this part of the graph. [Component counts](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode40-followup-2026-11-29/full-replay/components.json)

## Hardware ceiling

The replay recorded 8.933 GB of reads and 0.399 GB of writes per rank and token. Its metadata specifies 716 GB/s per logical rank. Streaming those bytes at peak would take **13.03 ms**. The measured graph averages **340 GB/s** (47.5% of peak). A **22 ms** graph carrying the same bytes requires **424 GB/s** (59.2% of peak). At **70 tok/s** the entire client budget is 14.29 ms, leaving only **1.25 ms** beyond peak-bandwidth streaming for all exposed compute, synchronization and host time. This calculation holds traffic fixed and assumes balanced ranks. [Replay counters](/mnt/s3/fs1/data/qwen-on-0.29-benchmark-2026-11-28/single-request-decode/decode40-followup-2026-11-29/full-replay/summary.json) · [Trainium2 hardware specifications](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/arch/neuron-hardware/trainium2.html)

Evaluate each change against the same warmed client workload. Use the four-rank graph span and inter-graph gap to locate the gain. For GDN changes, retain the existing full-state, cache-reuse and token-ID comparisons so a faster kernel is measured on the same numerical workload.
