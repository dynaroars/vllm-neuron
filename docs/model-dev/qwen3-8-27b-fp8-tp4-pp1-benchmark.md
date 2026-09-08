# Qwen3.8-27B FP8 at TP=4, PP=1 — single-host benchmark

Measured 2026-09-08 on one `trn2.3xlarge` (1 device, 4 cores, 96 GiB), from
`/mnt/s3/fs2/weights/Qwen3.8-27B-FP8`. Serve script
`tools/qwen3_5/serve_27b_fp8_tp4_bench.sh`, load generator
`tools/qwen3_5/benchmark_throughput.py`, raw results under
`/mnt/s3/fs2/data/qwen38-tp4-pp1-bench/results/`.

The model serves correctly at this topology. All 103 requests finished on
`length` with zero errors and zero aborts, and the server's own
`generation_tokens_total` (6568) matches the client's accounting exactly
(102 x 64 measured tokens plus a 40-token smoke test).

## Configuration

| | |
|---|---|
| topology | TP=4, PP=1, one host |
| weights | official FP8 checkpoint, ~9.3 GiB per core |
| context | `--max-model-len 4096` |
| batch | `--max-num-seqs 8` |
| prefill bucket | one, at 4096 |
| decode bucket | one, at batch 8 |
| KV pool | 72 blocks, 0.88 GiB per core |
| sampling | CPU (`on_device_sampling_config: null`), greedy |
| prefix caching | off |

This is a capacity-oriented configuration, not a latency-oriented one. It is
deliberately *not* the acceptance config in `serve_27b_fp8_tp4.sh`, which pins
`max_num_seqs=1` and a 2048-token context in order to prove the topology
works. A throughput number measured at one concurrent request is not a
throughput number, so this run admits a batch of eight.

## Cold start: 35m56s, and it is the decode graph that costs it

| phase | duration |
|---|---|
| weight load (4 ranks, from shared fs) | 83 s |
| prefill graph capture, bucket 4096 | 7 m 06 s |
| **decode graph capture, batch 8** | **26 m 26 s** |
| total, launch to serving | **35 m 56 s** |

The decode graph is nearly four times the prefill graph's compile cost. This
inverts the usual expectation and it is the number to attack if cold start
matters: the prefill bucket is the obvious suspect and it is not the culprit.

## Throughput

64 output tokens per request, 16 requests per profile, greedy, warmed before
measurement.

| input | conc | output tok/s | total tok/s | TTFT p50 | TTFT p95 | TPOT | e2e p50 | req/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 1 | 1.11 | 10.0 | 3.00 s | 3.00 s | 865 ms | 57.5 s | 0.017 |
| 512 | 4 | 3.85 | 34.6 | 7.48 s | 11.98 s | 937 ms | 66.5 s | 0.060 |
| 512 | 8 | 6.52 | 58.6 | 13.47 s | 23.94 s | 1033 ms | 78.5 s | 0.102 |
| 2048 | 1 | 1.11 | 36.7 | 3.00 s | 3.01 s | 865 ms | 57.5 s | 0.017 |
| 2048 | 4 | 3.85 | 126.9 | 7.49 s | 11.99 s | 937 ms | 66.5 s | 0.060 |
| 2048 | 8 | 6.52 | 215.0 | 13.47 s | 23.95 s | 1033 ms | 78.6 s | 0.102 |

Output throughput scales 3.5x at four concurrent requests and 5.9x at eight,
while TPOT degrades only 19% (865 -> 1033 ms). Queueing, not per-token cost,
is what concurrency buys back: TTFT p95 grows from 3.0 s to 23.9 s because
eight prefills serialize through one prefill graph.

## Input length below 4096 is free, and the "total tok/s" column knows it

The 512-token and 2048-token rows are identical in TTFT, TPOT and output
throughput -- not approximately, but to three decimal places, with durations
differing only in the fourth. This is not duplicated data: the server reports
`prompt_tokens` of 512 and 2048 respectively, and the harness raises if that
disagrees with what it sent.

It is the single 4096-token prefill bucket. Both lengths pad to it, so both
cost the same flat 3.00 s of prefill. **The `total tok/s` column therefore
overstates work done at 2048** -- 215.0 vs 58.6 is an accounting difference
over the same computation, not four times the throughput. Read `output tok/s`
for the real capacity number, and read the 4x spread as a measure of how much
padding waste a short prompt is absorbing.

The practical consequence: with one prefill bucket, prompt length is free up
to the bucket and abruptly unaffordable past it. Sizing the bucket to the
real prompt distribution matters more than shortening prompts.

## Batching buys far less than 8x — worth investigating

At batch 8 a decode step costs 1033 ms and serves eight sequences, or 7.7
tok/s of aggregate ceiling. The earlier latency-oriented run
([[qwen38-fp8-pp4-four-hosts-works]]) measured 181.9 ms/token at
`max_num_seqs=1`, which is 5.5 tok/s for a *single* stream. So an 8x larger
batch yields roughly 1.2-1.4x the aggregate output.

**This comparison is not clean** and should not be quoted as a finding: the
two runs also differ in context length (4096 vs 2048), so part of the gap is
attention over a longer padded context rather than batching itself. What it
does establish is that the batch-8 decode step is close to 8x the cost of the
batch-1 step, and that is the thing to profile before promising that
concurrency scales capacity on this model. A controlled sweep of
`num_seqs_buckets` at fixed context would settle it.

## The KV pool gotcha: 72 blocks, not 1024

Do not size `--num-gpu-blocks-override` as
`max_num_seqs x max_model_len / block_size`. That arithmetic assumes a flat
KV pool and this model does not have one. Qwen3.8-27B is hybrid -- 16
full-attention layers and 48 GDN layers -- so vLLM unifies the pages into four
groups with per-group block sizes `[4096, 4096, 4096, 800]`, and a single
request addresses `[1, 1, 1, 6]` = 9 blocks, not 128. Eight sequences address
**72**.

The excess is not merely wasted, it is fatal, because every block is allocated
on all 16 pools. An override of 1024 reserved a 12.50 GiB KV pool out of the
14.71 GiB left after weights, and the first graph load then died:

```
TDRV:dmem_alloc_internal  Failed to allocate DEVICE memory (838860800 bytes):
                          memory allocation failed (ret=-12)
```

At 72 the pool is 0.88 GiB and the GPU KV cache size reported is 32,768
tokens, exactly 8 x 4096 -- the pool is sized to precisely what the
configuration can reach. The runner does warn (`neuron_model_runner.py:8664`,
"72 is the value that fits this configuration"), so read that warning rather
than trusting the arithmetic.

See also [[gpu-memory-utilization-reserves-not-caps]]: `0.5` here reserves 12
GiB of each core's 24, covering 9.3 GiB of weights plus the KV pool and
leaving ~13.8 GiB for the graphs.

## Reproducing

```bash
./tools/qwen3_5/serve_27b_fp8_tp4_bench.sh 8300      # ~36 min cold
python tools/qwen3_5/benchmark_throughput.py \
  --url http://127.0.0.1:8300 \
  --model /mnt/s3/fs2/weights/Qwen3.8-27B-FP8 \
  --output <empty-dir> \
  --input-lens 512 2048 --concurrency 1 4 8 \
  --output-len 64 --requests 16
```

The four environment gates that block startup are unchanged and are documented
at length in `serve_27b_fp8_tp4.sh`; the benchmark script sets all of them.
Attention compiles at TP=4 only because of the fused-QKV width chunking
(`_MAX_FUSED_QKV_WIDTH`), without which the 3584-wide shard exceeds SBUF.

Always smoke-test the text before trusting a throughput number. FP8 ROW at
width 3072 once compiled cleanly, served at full speed, and emitted
`' 999999...'`; throughput is meaningless if the tokens are garbage. This run
was checked (`"The capital of France is"` -> `" Paris."`, continuing
coherently) before the sweep.
