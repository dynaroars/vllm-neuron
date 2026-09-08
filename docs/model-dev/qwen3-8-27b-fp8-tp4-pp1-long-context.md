# Qwen3.8-27B FP8 at TP=4, PP=1 — how long a context fits on one host

Measured 2026-09-08 on one `trn2.3xlarge`, following on from
`qwen3-8-27b-fp8-tp4-pp1-benchmark.md` (4096-token window, batch 8). Serve
script `tools/qwen3_5/serve_27b_fp8_tp4_65k.sh`, raw results under
`/mnt/s3/fs2/data/qwen38-tp4-pp1-65k/`.

**The answer: 32768 works on one host, 65536 does not — at any batch size.**
And the reason is not the KV cache, which was the obvious suspect and is not
close to binding. It is the size of the compiled graphs.

## What was tried

| context | batch | KV pool/core | outcome |
|---:|---:|---:|---|
| 4096 | 8 | 0.88 GiB | serves (previous doc) |
| 65536 | 4 | 4.17 GiB | OOM during **prefill** graph capture |
| 65536 | 2 | 2.08 GiB | prefill OK; **decode NEFF failed to load** after 29 min |
| 65536 | 1 | 1.04 GiB | loads, answers `/v1/models`, **dies on the first request** |
| **32768** | **1** | **1.12 GiB** | **serves, 43 min cold start** |

The 65536/batch-1 row is the informative one. Every graph compiled and
loaded, the server came up healthy, and then the first real request killed it
with `NRT model scheduling failed, Failed to allocate resource` followed by a
30-second execution timeout. There was enough memory to *load* the graphs and
not enough to *execute* them. A server that passes a health check is not a
server that works.

## The KV model, and why it is the wrong thing to worry about

Derived from the config and validated against the runner twice:

```
full-attention KV = 16 layers x 2 (K,V) x 1 KV head x 256 head_dim x 2 B
                  = 16 KiB per token per core   -> 1.00 GiB per sequence at 65536
GDN state         = 37.5 MiB per sequence per core
```

Predicted 4.15 GiB for batch 4 at 65536; the runner reported **4.17 GiB**.
Predicted 1.04 GiB for batch 1; the runner reported **1.04 GiB**.

Only 16 of the 64 layers are full-attention — the other 48 are GDN — so a 16x
longer window costs 16x on a quarter of the model. KV was never the
constraint: at batch 1 and 65536 it is 1.04 GiB out of 24.

**One correction worth recording.** In *bytes* the GDN state does not grow
with the window, but in *block count* it is the group that does. At 4096 the
geometry is `per_group [4096, 4096, 4096, 800]`, `[1, 1, 1, 6]` = 9 blocks per
request; at 65536 it is `per_group [65536, 65536, 65536, 800]`,
`[1, 1, 1, 82]` = 85. The full-attention groups' block size scales with
`max_model_len` so they stay at one block each. Probe with
`BLOCKS=""` and read the runner rather than deriving this.

## gpu-memory-utilization is the lever, and it is easy to waste

The batch-2 failure was self-inflicted. `--gpu-memory-utilization 0.58`
reserved 13.92 GiB per core while weights + KV actually used 11.4 GiB, and
the decode NEFF loads into what is left — so 2.5 GiB of reservation went
straight out of the graph budget, and the load failed with the signature from
[[gpu-memory-utilization-reserves-not-caps]]:

```
NRT EXECUTION FAILED: Failed to load model with collectives,
                      Failed to allocate resource
```

Size the reservation to what weights + KV really use (9.3 GiB + batch x 1.04),
not to something comfortable. It reserves; it does not cap.

## Prefill: ~1050 tok/s, and it scales linearly

Concurrency 1, 2 output tokens, so TTFT is essentially pure prefill.

| input | TTFT p50 | prefill tok/s |
|---:|---:|---:|
| 1,024 | 3.89 s | 263 |
| 4,096 | 3.90 s | 1,051 |
| 8,192 | 7.68 s | 1,066 |
| 16,384 | 15.21 s | 1,077 |
| 32,000 | 30.41 s | 1,044 |

Chunked prefill costs a flat **3.9 s per 4096-token segment** and throughput
is unchanged from 4K to 32K. There is no quadratic attention blow-up in this
range — an 8x longer prompt costs 8x, not 64x.

The 1,024 row is the padding effect again: a short prompt still fills one
4096-token segment, so it costs the same 3.9 s and its apparent throughput
(263 tok/s) is four times worse. Below the segment size, prompt length is
free; it is not a saving.

**TTFT is what a long window really costs.** A full 32K prompt waits 30 s
before its first token, and a 65K prompt would wait ~64 s. That, rather than
memory, is what makes very long contexts unpleasant here.

## Decode: 231 ms/token, and completely flat in KV length

Concurrency 1, 64 output tokens.

| input | TPOT | inter-token p50 | p95 |
|---:|---:|---:|---:|
| 1,024 | 231.0 ms | 231.0 ms | 233.2 ms |
| 16,384 | 231.0 ms | 231.1 ms | 233.0 ms |

**Decode does not slow down as the cache fills.** 16x the KV, identical cost
to three significant figures. That is not attention being free — it is that
the decode graph is compiled once at `max_model_len` and every step pays the
full-window price whether the sequence is 1K or 16K long.

So the context window is a **global decode tax**, not a per-request one:
raising `max_model_len` makes every decode slower, including short
conversations that never approach it. Measured across configurations, at
batch 1: 181.9 ms/token at a 2048 window (earlier run), **231.0 ms at
32768** — 27% slower for 16x the window. That is the price, and it is
modest; but it is paid by every request.

`decode_context_length_buckets` exists precisely to avoid this, letting short
sequences use a smaller graph. It is deliberately unset here because it
compiles the cartesian product of batch buckets x context buckets
(`neuron_worker.py:1834`), and at this window that turns a 43-minute cold
start into several hours. **If a long window is wanted in production, this is
the knob to spend compile time on.**

## Cold start: 43 minutes, still decode-dominated

| phase | duration |
|---|---|
| weight load | 84 s |
| prefill graph (4096 segment) | 7 m 09 s |
| decode graph (batch 1, ctx 32768) | ~33 m |
| total | **43 m** |

Same shape as the 4096 run (7 m vs 26 m): the decode graph dominates, and it
is the one that scales with the window.

## Validation

29 requests, all `finished_reason=length`, zero errors and zero aborts. The
server's `generation_tokens_total` of 568 matches the client exactly
(16 smoke + 40 prefill-sweep + 512 decode-sweep). Output was smoke-tested for
coherence before measuring — `"The capital of France is"` -> `" Paris."`,
continuing correctly — because a fast server emitting garbage has happened on
this model before ([[qkv-proj-fp8-row-silently-wrong-at-3072]]).

## Recommendation

For a long window on this model, **32K on one host is the ceiling, at batch
1**. If 65536 is a requirement, use pipeline parallelism: splitting the 64
layers across four hosts leaves each stage with a quarter of the
full-attention layers and a proportionally smaller decode graph, which is
exactly the topology that was already serving `--max-model-len 65536` at
PP=4 x TP=4 ([[qwen38-fp8-pp4-four-hosts-works]]).

Note also `Chunked prefill is enabled ... Neuron only supports chunking
prefills with batch size of 1` — any long-context configuration that needs
chunked prefill is single-prefill anyway, so batch 1 costs less concurrency
than it appears to.

## Reproducing

```bash
CTX=32768 SEQS=1 GMU=0.41 ./tools/qwen3_5/serve_27b_fp8_tp4_65k.sh 8300

# prefill: TTFT is ~pure prefill at 2 output tokens
python tools/qwen3_5/benchmark_throughput.py --url http://127.0.0.1:8300 \
  --model /mnt/s3/fs2/weights/Qwen3.8-27B-FP8 --output <empty-dir> \
  --input-lens 1024 4096 8192 16384 32000 --concurrency 1 \
  --output-len 2 --requests 3

# decode: inter-token intervals at two KV lengths
python tools/qwen3_5/benchmark_throughput.py --url http://127.0.0.1:8300 \
  --model /mnt/s3/fs2/weights/Qwen3.8-27B-FP8 --output <empty-dir> \
  --input-lens 1024 16384 --concurrency 1 --output-len 64 --requests 3
```

Set `BLOCKS=""` to re-probe the KV geometry whenever the context or batch
changes; the runner reports it about two minutes in, long before any
expensive compile.
