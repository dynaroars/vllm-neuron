# Full-model serving: batch 1 vs batch 8, CPU vs Neuron

Measured 2026-09-12 on one `trn2.3xlarge` (4 NeuronCores; Intel Xeon Platinum
8488C, 6 physical / 12 logical cores). Raw data under
`/mnt/s3/fs2/data/qwen38-b1-b8-cpu-vs-neuron/`.

**Headline: Neuron's advantage is ~9x at batch 1 and ~1.9x at batch 8. It
collapses because CPU batches almost for free -- 7.2x aggregate throughput for
8x the batch -- while Neuron, already saturated at batch 1, gains only 1.5x.**

## The four configurations

All four use the same workload: a 1024-token prompt, greedy decode, steady-state
inter-token interval (not an average that folds in prefill).

| | stack | batch | decode step | aggregate tok/s | per-request tok/s |
|---|---|---:|---:|---:|---:|
| **Neuron b1** | vLLM, TP=4, PP=1 | 1 | **153.4 ms** | **6.52** | 6.52 |
| **Neuron b8** | vLLM, TP=4, PP=1 | 8 | **815.3 ms** | **9.81** | 1.23 |
| **CPU b1** | transformers, 12 threads | 1 | **1375 ms** | **0.73** | 0.73 |
| **CPU b8** | transformers, 12 threads | 8 | **1518 ms** | **5.27** | 0.66 |

| comparison | ratio |
|---|---:|
| batch 1, Neuron vs CPU | **9.0x** |
| batch 8, Neuron vs CPU (aggregate) | **1.9x** |
| prefill, 1024 tokens (372 vs 38.7 tok/s) | 9.6x |

Neuron: `serve_27b_fp8_tp4_bench.sh` at `max_model_len` 4096,
`num_seqs_buckets:[1,8]`, block-FP8 weights, driven by
`benchmark_throughput.py`. CPU: `bench_cpu_serving.py`, bf16 weights converted
once at load. A prior independent CPU run (`cpu-bench-27b-batch.out`) measured
1306 ms at batch 1 and 1291 ms at batch 8, corroborating both the magnitude and
the near-flat batch scaling.

## Why the advantage collapses under batching

| | batch 1 -> batch 8 | step cost change |
|---|---:|---|
| **CPU** | **7.25x** aggregate throughput | 1375 -> 1518 ms, only **1.10x** |
| **Neuron** | **1.51x** aggregate throughput | 153 -> 815 ms, **5.3x** |

**CPU decode at batch 1 is almost pure weight streaming.** 54 GB of bf16
weights must cross the memory bus for every token, and the arithmetic for a
single row is negligible beside it. Adding seven more sequences reuses that
same stream, so the step grows 10% while doing 8x the work. This is the
classic memory-bound regime, and it is why a CPU looks far less bad at batch 8
than at batch 1.

**Neuron at batch 1 is already busy.** An earlier profile put the device at
~92% core utilisation during steady batch-1 decode
(`qwen3-8-27b-fp8-decode-profile.md`), so there is no idle for batching to
fill: the step grows 5.3x for 8x the work. Batching still helps -- per-token
cost falls from 153 ms to 102 ms per sequence -- but only by amortising weight
streaming, not by using capacity that was going spare.

The two systems are therefore converging on the same asymptote from opposite
directions, and the comparison is worth stating twice:

* **Per-request latency** favours Neuron at every batch: 153 ms vs 1375 ms at
  batch 1 (9.0x), 815 ms vs 1518 ms at batch 8 (1.9x).
* **Aggregate throughput** at batch 8 is 9.81 vs 5.27 tok/s, a 1.9x gap that
  would keep narrowing with batch size on this evidence.

Anyone quoting a single "Neuron vs CPU" number for this model has to say which
batch it is. The honest range here is **1.9x to 9x**, decided entirely by
concurrency.

## The trap: a single decode bucket silently makes batch 1 into batch 8

The first attempt at this measurement, on a server compiled with
`num_seqs_buckets:[8]`, returned:

```
concurrency 1: inter_token_p50 = 814.8 ms
concurrency 8: inter_token_p50 = 818.1 ms
```

Indistinguishable -- because with only an 8-wide decode bucket, **a single
in-flight request is padded to 8 rows and runs the batch-8 graph.** The
"batch 1" figure was wrong by **5.3x** (814.8 against the true 153.4 ms), and
it was wrong in the direction that makes batching look free on Neuron too.

Nothing in the server log or the client output flags this. The tell is the
symptom itself: if batch 1 and batch 8 report the same inter-token interval,
they are the same graph. The fix is to give batch 1 its own bucket --
`SEQS_BUCKETS='[1,8]'`, now a documented parameter of
`serve_27b_fp8_tp4_bench.sh`.

Note the asymmetry this creates with the CPU side: transformers has no
bucketing, so its batch-1 step is genuinely batch 1 with no padding. A
bucket-padded Neuron number compared against an unpadded CPU number would have
understated Neuron by 5.3x at batch 1.

## What is and is not controlled

* **TP=4/PP=1 applies to Neuron only.** The CPU baseline is a single
  transformers process; there is no tensor-parallel knob to match. This is
  4 NeuronCores against 6 physical CPU cores -- a property of the two machines,
  not a controlled variable.
* **Window.** Neuron computes its compiled 4096-token window every step
  regardless of live KV; transformers computes only the actual ~1030-token
  history. The 4096 window was chosen as the smallest bucket that fits the
  workload, so this penalty is small, but it is not zero and it runs against
  Neuron.
* **Precision differs.** Neuron runs block-FP8 weights; CPU runs bf16, because
  no CPU fp8 matmul exists. Quantization is part of what the accelerator
  deployment *is*, so this is a property of the comparison rather than a flaw,
  but the two are not bit-identical stacks.
* **Prefill is reported separately** and is not folded into any decode number.
  Neuron's TTFT at 1024 tokens is 2.75 s, against 26.5 s on CPU.
* **Sampling is greedy on both sides**, and `ignore_eos` keeps output lengths
  fixed at 32 (Neuron) and 8 (CPU). Decode step cost is flat in KV length for
  this model, so the differing token counts measure the same steady-state
  quantity; they are not averaged together.

## Reproducing

```bash
# Neuron, both batch buckets, one server
SEQS_BUCKETS='[1,8]' tools/qwen3_5/serve_27b_fp8_tp4_bench.sh 8312
python tools/qwen3_5/benchmark_throughput.py --url http://127.0.0.1:8312 \
  --output <dir> --input-lens 1024 --output-len 32 --requests 8 --concurrency 1 8

# CPU (stop the server first -- it pins threads on the same cores)
python tools/qwen3_5/bench_cpu_serving.py --batches 1 8 --prompt 1024 --new 8 \
  --threads 12 --output <dir>/cpu.json
```

Server start to first token is ~32 minutes cold (weight load plus compiling the
4096 prefill graph); a second bucket adds a few minutes once the prefill graph
is cached.
