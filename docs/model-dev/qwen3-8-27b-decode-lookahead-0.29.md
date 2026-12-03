# Qwen3.8-27B-FP8 single-stream decode at 38 tok/s (vLLM 0.29)

Single-request serving of Qwen3.8-27B-FP8 on one trn2.3xlarge (TP4, LNC=2, batch 1). There is no speculative
decoding and no new quantization. Launch it with the preset:

```bash
QWEN_DECODE_NKILIB_ROOT=<patched nkilib root> BENCH_PRESET=decode-lookahead \
  bash tools/qwen3_5/serve_27b_fp8_tp4_bench.sh <port>
```

The preset needs the pinned TorchNeuron executor (bulk weight binding) and the patched nkilib, the same SDK pieces
as `decode-prepared-metadata`.

## Results

These were measured with the production prefill buckets [1024, 4096]. Speed is 1000 / p50 inter-token interval.

| Workload | Before (`decode-prepared-metadata`) | `decode-lookahead` |
|---|---:|---:|
| Live chat, default sampling (T 1.0, top-k 20, top-p 0.95), natural stop | 18.7 tok/s | 38.3 tok/s (ITL p50 26.0 ms, p99 29.3 ms) |
| 12 real prompts, greedy, 256 tokens | 33.5 tok/s | 38.6 tok/s |
| Developer toy benchmark (8 × 1,024 in / 256 out) | 33.5 tok/s | 38.3–38.7 tok/s |

A step is a 24.4 ms decode graph (24.0 ms model + ~0.4 ms on-device sampler) plus a ~1.6 ms gap. The gap is the
Neuron runtime submitting the dependent next graph only after the current one retires. HBM use is unchanged at 46 GiB.

## What the preset turns on

| Flag | What it does |
|---|---|
| `on_device_sampling_config` (`max_top_k` 256) on the single-request fast path | Temperature, top-k and top-p are sampled in the graph. The per-request parameter tensor is built from the InputBatch host mirrors and cached. |
| `direct_decode_dispatch` | After two warm calls, the decode step calls the TorchNeuron executor directly. Every live input is fetched by its kwargs path and layout-checked; any mismatch falls back to the normal path (`vllm_neuron/vllm/worker/direct_decode.py`). |
| `decode_lookahead` | Step t+1 is queued on the device behind step t, fed by step t's on-device token. Position, M-RoPE position, compact-remapped KV slot and cached length are advanced by rules. Each prediction is checked against the runner at the next step, and a mismatch raises. It is skipped at block boundaries, at a request's last token, near `max_model_len`, and for host-sampled requests. Uploads are non-blocking on a side stream, ordered with events. |
| `qwen_gdn_single_page_decode` | The single-page GatedDeltaNet decode graph. `SinglePageDecodeGuard` asserts page ownership on every decode path. |
| `reuse_single_token_metadata` | As in `decode-prepared-metadata`. |

Two fixes matter beyond the flags. `rotary_position_ids` is uploaded non-blocking: a blocking multi-element upload
waits for every queued execution, which stalled each step for a whole graph. And the on-device top-p filter now keeps
the token that crosses p, as vLLM does.

## Sampling semantics

The device sampler implements temperature, top-k up to `max_top_k`, and top-p. A request that needs anything else is
sampled by vLLM's own sampler on the host, from the full-vocabulary logits the decode graph already gathers
(`vllm_neuron/vllm/worker/host_sampling.py`). That covers penalties, min-p, logit bias, allowed tokens, bad words,
min-tokens, a seed, logprobs, and top-k disabled or above `max_top_k`. The lookahead does not run ahead of such
requests. They run at the speed of a CPU-sampling server: 27–30 tok/s, 22.6 with min-p, and about 19 with top-k
disabled, where vLLM sorts the whole vocabulary.

The InputBatch carries vLLM's built-in logits processors, so min-p, logit bias and min-tokens also work with CPU
sampling. `prompt_logprobs` and `thinking_token_budget` are rejected with HTTP 400; the runner produces neither.

Validation, comparing the final build with a CPU-sampling build of the same graph:

- Seeded output and penalized greedy output are identical between the two builds.
- Greedy through the host path matches the CPU-sampler reference on 12/12 prompts. On-device greedy differs from it
  only at exact ties (bit-identical top-2 logprobs).
- Logprobs describe the emitted token.
- GSM8K, first 300 test problems, non-thinking chat, 1,024-token cap:

| | Greedy | Sampled (default) |
|---|---:|---:|
| `decode-lookahead` | 96.7% | 95.0% |
| CPU-sampling baseline | 97.0% | 95.7% |
| Paired comparison | 297/300 same answer; McNemar p = 1.0 | 4 discordant (1 vs 3); McNemar p = 0.63 |

## Robustness checks (on device)

- **Cancellation and stops:** client cancels, including during prefill. Stop strings and stop token IDs.
- **Context limits:** contexts up to exactly 4,096 tokens; one token over is rejected with 400.
- **Long generation:** 596 tokens to the end of the context, with the device and host paths agreeing exactly.
- **Concurrency:** 6 concurrent requests, queued one at a time, with exact output. Concurrent mixed-feature
  requests match their sequential outputs. `n=2` works.
- **Soak:** 2.6 h of continuous traffic. Lookahead hits: ~300k, with 0 verification errors and 0 tracebacks.
- **Restart:** after a restart, seeded and greedy outputs are identical.

## Known limitations

- **One request at a time** (`--max-num-seqs 1`). Concurrent requests queue, and TTFT grows with the queue.
- **About 1 ms short of 40 tok/s.** The remaining lever is the runtime gap between dependent graphs (SDK work).
- **Host memory grows ~0.5 MiB/min per TP worker under load** (~240 B per generated token, the same on all ranks).
  This predates this work: the earlier CPU-sampling path grew ~320 B/token. It is in the per-step execution path
  (TorchNeuron/runtime), not in sampling. Restart periodically, e.g. weekly at full load.
- **Pinned SDK pieces:** the preset depends on a pinned TorchNeuron executor and a patched nkilib.
