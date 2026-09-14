# Qwen3.8-27B FP8: does CPU-only inference match the Trainium deployment?

## Question

The deployed server was giving a single user ~1 token/s. If that is all the
accelerator delivers, could a plain CPU instance do the same?

## Result

For **aggregate decode throughput at batch 8, yes** — a 12-vCPU instance
matches the current Trainium deployment almost exactly (6.19 vs 6.46 tok/s).

That is not a case for CPU serving. It is evidence that the *deployment
configuration* is leaving most of the accelerator unused: the same model on
the same hardware measured 231 ms/token in a batch-1 build, 5.6x faster per
request than CPU. The device also wins prefill by 6-8x, which is what users
feel as responsiveness.

## Measurements

CPU: `10.0.10.222`, 12 vCPU, 124 GiB RAM, torch 2.13 CPU, bf16 (transformers
dequantises the FP8 checkpoint automatically when no accelerator is present),
128-token prompts for the batch sweep, 1,024 for the latency run.

Device: PP=1 x TP=4, 16K context, 8 slots, from the topology benchmark.

| Metric | CPU (12 vCPU) | Device (PP=1, 16K, batch-8 build) |
| --- | ---: | ---: |
| Decode, 1 request | 1,327 ms/token (0.75 tok/s) | 845 ms/token (1.18 tok/s) |
| Decode aggregate, batch 4 | 3.55 tok/s | 3.86 tok/s |
| Decode aggregate, batch 8 | **6.19 tok/s** | **6.46 tok/s** |
| Prefill | 41-52 tok/s | ~320 tok/s |
| TTFT, 1,024-token prompt | 24.6 s | 3.2 s |
| Memory | 78 GiB RAM | ~12 GiB per core HBM |
| Start-up | 30 s (page cache warm) | ~10 min (graph compile) |

Both scale with batch for the same reason: decode streams every weight once
per *step*, so a batch of B amortises one 53 GB read across B tokens. CPU
went 0.77 -> 3.55 -> 6.19 tok/s across batch 1/4/8; the device went 1.13 ->
3.86 -> 6.46.

## Why they tie, and why that is the wrong conclusion to draw

Dense decode at batch 1 is memory-bandwidth-bound on any hardware: 26.4B
parameters at bf16 is 53 GB that must cross the bus for every token. This
host streams at 68.9 GB/s, giving a hard ceiling of 1.30 tok/s per request
that no kernel can beat — and the measured 0.77 tok/s is a respectable
fraction of it.

The Trainium deployment ties with that not because the device is slow but
because **the build taxes every token**: the decode graph is compiled for 8
slots and computes all 8 rows whether or not they are occupied, and the graph
and block pool are sized for the context window. A batch-1 build of this
model on this hardware was measured at 231 ms/token. The current server is
running roughly 3.7x slower per request than the hardware's own batch-1
figure.

Prefill is the honest separator. It is compute-bound (2 x N x P FLOPs), not
bandwidth-bound, and the CPU has nowhere to hide: 24.6 s to first token on a
1,024-token prompt against 3.2 s. For anything interactive that gap decides
it, regardless of decode parity.

## Practical limits of the CPU option

- 78 GiB resident for one instance on a 124 GiB host: one process per
  machine, with no room for a second and little for a long-context KV cache.
  The measurements above used short prompts; attention cost grows with KV
  length, and unlike the device build (whose decode is flat in KV length)
  that growth lands on the same saturated memory bus.
- No FP8 on CPU. The checkpoint is dequantised to bf16 on load, which is what
  makes the working set 53 GB rather than 27 GB. Serving FP8 natively would
  roughly halve the bandwidth bill, and is exactly what the accelerator does.
- Start-up was 30 s only because the weights were already in page cache from
  the device runs; a cold read pulls ~27 GB off the S3 mount first.

## Conclusion

Do not move to CPU. Fix the build instead: the fact that a 12-vCPU box ties
the accelerator on aggregate decode is the clearest possible signal that the
slot count and context window are costing more than the topology ever did.
The untested lever remains `SEQS` — see
`qwen3-8-27b-fp8-topology-benchmark-2026-09-11.md`.

Artifacts: `/mnt/s3/fs2/data/cpu-bench-27b.out`,
`/mnt/s3/fs2/data/cpu-bench-27b-batch.out`.
