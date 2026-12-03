# Qwen3.8-27B-FP8 single-stream decode at 41 tok/s (vLLM 0.29)

Single-request serving of Qwen3.8-27B-FP8 on one trn2.3xlarge (TP4, LNC=2, batch 1). There is no speculative
decoding and no new quantization. Launch it with the preset:

```bash
QWEN_DECODE_NKILIB_ROOT=<patched nkilib root> BENCH_PRESET=decode-lookahead \
  bash tools/qwen3_5/serve_27b_fp8_tp4_bench.sh <port>
```

The preset needs the pinned TorchNeuron executor (bulk weight binding) and the patched nkilib, the same SDK pieces
as `decode-prepared-metadata`. On top of the developer's decode-MLP nkilib patch it expects
`tools/qwen3_5/patches/nkilib-0.7.0-qwen-decode-mlp-down-tile-1280.patch`.

## Results

These were measured with the production prefill buckets [1024, 4096]. Speed is 1000 / p50 inter-token interval.

| Workload | Before (`decode-prepared-metadata`) | `decode-lookahead`, per-step inputs | `decode-lookahead` (current) |
|---|---:|---:|---:|
| Live chat, default sampling (T 1.0, top-k 20, top-p 0.95), natural stop | 18.7 tok/s | 38.3 tok/s (ITL p50 26.0 ms) | 41.1 tok/s (ITL p50 24.1 ms, p99 31.2 ms) |
| 12 real prompts, greedy / default sampling, 256 tokens | 33.5 / 19.9 tok/s | 38.5 / 38.5 tok/s | 41.4 / 41.4 tok/s |
| Developer toy benchmark (8 × 1,024 in / 256 out) | 33.5 tok/s | 38.3–38.6 tok/s | 41.43–41.44 tok/s |

A step is now ~24.1 ms, essentially the decode graph alone. Two steps earlier it carried a ~1.6 ms gap between
graphs: each queued step waited for its own small input uploads, which the runtime only runs once the previous graph
retires (see "Closing the gap between graphs"). HBM use is unchanged at 46 GiB.

All current-build outputs are bit-identical to the per-step build: every token ID and every top-20 logprob value, on
greedy, on-device-sampled and toy requests, from a fresh server (`exact_check.py`), and all 300 GSM8K greedy answers
(~112k tokens) character-identical. ITL p99 rises from 29.3 to 31.2 ms: once per 32-token KV block a step cannot be
queued ahead and the next batch of inputs is uploaded.

## What the preset turns on

| Flag | What it does |
|---|---|
| `on_device_sampling_config` (`max_top_k` 256) on the single-request fast path | Temperature, top-k and top-p are sampled in the graph. The per-request parameter tensor is built from the InputBatch host mirrors and cached. |
| `direct_decode_dispatch` | After two warm calls, the decode step calls the TorchNeuron executor directly. Every live input is fetched by its kwargs path and layout-checked; any mismatch falls back to the normal path (`vllm_neuron/vllm/worker/direct_decode.py`). |
| `decode_lookahead` | Step t+1 is queued on the device behind step t, fed by step t's on-device token. Position, M-RoPE position, compact-remapped KV slot and cached length are advanced by rules. Each prediction is checked against the runner at the next step, and a mismatch raises. It is skipped at block boundaries, at a request's last token, near `max_model_len`, and for host-sampled requests. Uploads are non-blocking on a side stream, ordered with events. |
| `decode_lookahead_stage_steps` (32) | The lookahead's per-step inputs for every position up to the next KV-block boundary are uploaded in one batch and waited on once, so the following decode graphs are queued with no copy or event between them. Values and per-step checks are unchanged. |
| `qwen_gdn_single_page_decode` | The single-page GatedDeltaNet decode graph. `SinglePageDecodeGuard` asserts page ownership on every decode path. |
| `qwen_gdn_static_page_read` | That graph reads the live page through a static slice rather than a gather of whole padded page rows. Same values. |
| `reuse_single_token_metadata` | As in `decode-prepared-metadata`. |

Two fixes matter beyond the flags. `rotary_position_ids` is uploaded non-blocking: a blocking multi-element upload
waits for every queued execution, which stalled each step for a whole graph. And the on-device top-p filter now keeps
the token that crosses p, as vLLM does.

## Closing the gap between graphs

An NRT system trace of the per-step build showed, between two decode graphs (median 1.5-1.7 ms per rank):
completion and post-processing (~0.18 ms); ~820 `nrt_tensor_free` calls for the per-execution slice handles of
sub-allocated inputs (~0.44 ms, one runtime thread); the token read and the next step's input writes; ~0.64 ms idle; then
schedule and submit of the next graph (~0.37 ms). The idle stretch is the next graph waiting on its upload event: copies
run only after the current graph retires, and TorchNeuron then takes ~0.6 ms to submit. With the inputs staged a block
ahead, the next graph is already queued when the current one finishes, and the per-token time falls to the graph time.

The per-execution slice handles remain (TorchNeuron `KernelExecution.h`, `HandleContiguousSlicing`); caching them would
need a TorchNeuron rebuild and is not done. They no longer sit on the critical path.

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
- **The decode graph is now the whole cost (~24.1 ms per token).** Further speed needs a shorter graph. TorchNeuron
  still creates and frees ~900 slice handles per execution; they are off the critical path now.
- **Host memory grows ~0.5 MiB/min per TP worker under load** (~240 B per generated token, the same on all ranks).
  This predates this work: the earlier CPU-sampling path grew ~320 B/token. It is in the per-step execution path
  (TorchNeuron/runtime), not in sampling. Restart periodically, e.g. weekly at full load.
- **Pinned SDK pieces:** the preset depends on a pinned TorchNeuron executor and a patched nkilib.
