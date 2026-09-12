# Prefill cost tracks the bucket, not the prompt

Measured 2026-09-12 on one `trn2.3xlarge`, TP=4, PP=1. Raw data under
`/mnt/s3/fs2/data/qwen38-prefill/`.

**Headline: with a single 4096-token prefill bucket, every prompt paid a
4096-token prefill however short it was. Adding a 1024 bucket cuts TTFT for a
1024-token prompt from 2.75 s to 0.85 s (3.24x) and end-to-end batch-8
throughput from 48.6 to 75.7 tok/s (1.56x), with the decode step unchanged.**

## The tell was in data already collected

TTFT for a 1024-token prompt was **2.75 s in every run, to three decimals,
across four separately launched servers** (2.7527, 2.7526, 2.7519, 2.7529).
A cost that is invariant to that precision is not tracking the input; it is
tracking something fixed. The fixed thing is
`num_batched_tokens_buckets:[4096]`: a prompt is padded up to the smallest
compiled bucket and the graph then computes the whole bucket.

## Confirmation: TTFT is a step function

`measure_ttft_by_length.py`, server compiled with buckets `[1024, 4096]`:

| prompt tokens | TTFT | effective tok/s |
|---:|---:|---:|
| 128 | 916.4 ms | 139.7 |
| 512 | 915.8 ms | 559.1 |
| 900 | 912.5 ms | 986.3 |
| 1500 | 2820.1 ms | 531.9 |
| 2048 | 2819.4 ms | 726.4 |
| 3000 | 2819.6 ms | 1064.0 |
| 3800 | 2820.8 ms | 1347.1 |

Flat within each bucket to ~0.4%, and a 3.1x jump at the boundary. A server
whose prefill cost tracked the prompt would show a line through the origin;
this is a staircase. **A 128-token prompt does the same work as a 1024-token
one.**

## The fix, and what it costs

`TOKENS_BUCKETS` is now a parameter of `serve_27b_fp8_tp4_bench.sh`, the same
shape of knob as `SEQS_BUCKETS`. Compiling `[1024, 4096]` instead of `[4096]`,
on the identical workload (1024-token prompt, 256 output tokens):

| | single 4096 bucket | ladder [1024, 4096] | change |
|---|---:|---:|---:|
| TTFT, batch 1 | 2.75 s | **0.85 s** | **3.24x** |
| TTFT p50, batch 8 | 12.38 s | **3.81 s** | **3.25x** |
| TTFT p95, batch 8 | 21.04 s | **6.48 s** | **3.25x** |
| run duration, batch 8 | 42.13 s | **27.06 s** | **1.56x** |
| end-to-end tok/s, batch 8 | 48.61 | **75.67** | **1.56x** |
| end-to-end tok/s, batch 1 | 13.14 | **14.42** | 1.10x |
| **decode step, batch 1** | 65.52 ms | 66.00 ms | unchanged |
| **decode step, batch 8** | 78.27 ms | 78.95 ms | unchanged |

Decode is untouched to within run-to-run noise, which is the check that the
change did what it claims and nothing else.

**The cost is HBM and peak efficiency, and both are real:**

* Each bucket is another NEFF competing for the HBM that the weights and KV
  pool already hold. This configuration runs four graphs (two prefill, two
  decode) and loads fine here; a 65K-context deployment has far less headroom,
  which is why the script's **default is still the single 4096 bucket**. Set
  `TOKENS_BUCKETS` deliberately, having checked there is room.
* A smaller bucket is *less* efficient per token, because weight streaming
  amortises over fewer of them: the 1024 bucket runs at **1207 tok/s** against
  the 4096 bucket's **1452 tok/s**. The ladder wins on latency for short
  prompts, not on peak prefill throughput. A workload of uniformly long
  prompts should not add small buckets.

Choosing buckets is therefore a statement about the expected prompt
distribution, not a free optimisation. The staircase above is the tool for
making that choice: put a bucket where the prompts actually are.

## Where the time goes now

At batch 8 the run is **~6.5 s prefill against ~20.2 s decode** of a 27.1 s
total. Before this change it was ~22 s against ~20 s. **Decode is the
bottleneck again**, at ~75% of the run, so the remaining headroom from prefill
work on this workload is bounded by ~24% even if prefill became free.

The ordering of the last two changes is worth noting: fixing GDN's decode
fragmentation (815 -> 78 ms/step) is what promoted prefill to the bottleneck,
and fixing prefill padding has now handed it back to decode. Neither was
visible as the top item until the other was fixed.

## Against the CPU baseline

End-to-end, same workload (1024 prompt, 256 output), transformers on the same
host:

| | batch 1 | batch 8 |
|---|---:|---:|
| before both fixes | 19.5x | 14.0x |
| **after both fixes** | **21.3x** | **21.8x** |

The advantage is now essentially flat in concurrency, which is what it should
look like when neither side has a batching defect.

## Reproducing

```bash
SEQS_BUCKETS='[1,8]' TOKENS_BUCKETS='[1024,4096]' \
  tools/qwen3_5/serve_27b_fp8_tp4_bench.sh 8315

# the staircase
python tools/qwen3_5/measure_ttft_by_length.py --url http://127.0.0.1:8315 \
  --lengths 128 512 900 1500 2048 3000 3800

# end to end
python tools/qwen3_5/benchmark_throughput.py --url http://127.0.0.1:8315 \
  --output <dir> --input-lens 1024 --output-len 256 --requests 8 --concurrency 1 8
```

`measure_ttft_by_length.py` discards one warm-up request per length: the first
request against a fresh bucket pays its graph load, which would otherwise show
up as a spurious step.
