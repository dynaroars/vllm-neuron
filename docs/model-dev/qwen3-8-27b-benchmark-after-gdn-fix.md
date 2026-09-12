# Benchmark after the GDN decode-conv fix, on a decode-dominated workload

Measured 2026-09-12 on one `trn2.3xlarge`. Neuron: vLLM, TP=4, PP=1,
`num_seqs_buckets:[1,8]`, 4096-token window. CPU: HuggingFace transformers,
12 threads, bf16 converted once at load. **Identical workload on both sides:
1024-token prompt, 256 output tokens, batch 1 and 8.** Raw data under
`/mnt/s3/fs2/data/qwen38-gdn-fix-bench/`.

**Headline: Neuron is 18.8-21.0x the CPU on decode step and 14.0-19.5x
end to end. The earlier validation run used 32 output tokens and was
prefill-dominated, so its throughput figure was not a throughput figure; at 256
output tokens decode and prefill are roughly balanced, and the bottleneck has
moved to prefill.**

## Why this benchmark, and not the previous one

The fix was validated at 32 output tokens. At that length, eight 1024-token
prefills (~22 s) dwarf 32 decode steps (~2.5 s), so end-to-end "throughput"
measured prefill almost exclusively. This run uses 256 output tokens so decode
is a real share of the work, and reports decode and prefill separately rather
than averaging them into a number that describes neither.

Both configurations reproduce the validation run closely, which is the first
thing to check before reading anything else into them:

| decode step | validation (out=32) | this run (out=256) |
|---|---:|---:|
| Neuron batch 1 | 65.57 ms | **65.52 ms** |
| Neuron batch 8 | 77.91 ms | **78.27 ms** |
| CPU batch 1 | 1375 ms | **1378 ms** |
| CPU batch 8 | 1518 ms | **1472 ms** |

## The four configurations

| | decode step | aggregate decode tok/s | end-to-end tok/s |
|---|---:|---:|---:|
| **Neuron b1** | **65.52 ms** | 15.26 | 13.14 |
| **Neuron b8** | **78.27 ms** | **102.21** | **48.61** |
| **CPU b1** | **1378 ms** | 0.73 | 0.68 |
| **CPU b8** | **1472 ms** | 5.44 | 3.47 |

| comparison | ratio |
|---|---:|
| decode step, batch 1 | **21.0x** |
| decode step, batch 8 | **18.8x** |
| aggregate decode throughput, batch 8 | **18.8x** |
| end-to-end, batch 1 (8 sequential requests) | **19.5x** |
| end-to-end, batch 8 | **14.0x** |

End-to-end covers the whole run: prefill, queueing, decode, drain. Neuron's
figures are measured wall clock from the client (155.8 s and 42.1 s for
8 x 256 tokens). CPU's are measured prefill plus measured steady-state step
(26.1 s + 256 x 1.378 s; 213.2 s + 256 x 1.472 s), since the CPU harness
times those two phases separately.

## Three things the numbers say

**The batch-8 collapse is gone and has not come back.** Neuron's step grows
only 65.5 -> 78.3 ms (1.19x) for 8x the rows, against 1.10x on CPU. Both
machines now amortise batching well; before the fix Neuron paid 5.31x here.

**Neuron's advantage no longer depends on concurrency.** It is 21.0x at batch 1
and 18.8x at batch 8, where before the fix it was 9.0x and 1.9x. The earlier
finding that "the honest range is 1.9x to 9x, decided entirely by concurrency"
described a defect, not the hardware. The remaining spread is mild and in the
expected direction: the CPU still batches slightly better (1.10x vs 1.19x step
growth) because it starts from a more bandwidth-bound position.

**The bottleneck has moved to prefill.** At batch 8 the run spends ~22 s in
prefill against ~20 s in decode, which is why end-to-end (14.0x) is lower than
decode-only (18.8x): prefill is where Neuron's lead is thinnest on this
workload. Before the fix, decode at 815 ms/step would have taken ~209 s and
made prefill a rounding error. Fixing decode is what promoted prefill to the
bottleneck, and any further decode work will show diminishing end-to-end
returns until prefill is addressed.

## Caveats carried forward

* **TP=4/PP=1 is Neuron-only.** The CPU baseline is a single transformers
  process with no tensor parallelism; this is 4 NeuronCores against 6 physical
  CPU cores, a property of the two machines rather than a controlled variable.
* **Precision differs**: block-FP8 on Neuron, bf16 on CPU, because no CPU fp8
  matmul exists.
* **Window**: Neuron computes its compiled 4096-token window every step;
  transformers computes only the live ~1280-token history. This runs against
  Neuron, and is small at this window.
* **Aggregate decode vs end-to-end** are different quantities and are reported
  separately throughout. 102.21 tok/s is 8 rows divided by the step; 48.61 is
  what the client actually observed. Never quote the first against an
  end-to-end number.

## Reproducing

```bash
SEQS_BUCKETS='[1,8]' tools/qwen3_5/serve_27b_fp8_tp4_bench.sh 8314
python tools/qwen3_5/benchmark_throughput.py --url http://127.0.0.1:8314 \
  --output <dir> --input-lens 1024 --output-len 256 --requests 8 --concurrency 1 8

# stop the server first: it pins threads on the same cores
python tools/qwen3_5/bench_cpu_serving.py --batches 1 8 --prompt 1024 --new 256 \
  --threads 12 --output <dir>/cpu256.json
```

With a warm NEFF cache the server is ready in ~12 minutes; cold it is ~32.
