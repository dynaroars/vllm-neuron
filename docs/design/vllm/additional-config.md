# Additional Configuration Options

<!-- meta: description: Additional configuration options -->
<!-- meta: content_type: conceptual-deep-dive -->
<!-- meta: date_updated: 2026-06-23 -->

## Overview

vLLM Neuron extends vLLM with Neuron-specific configuration options through the `additional_config` parameter. This document describes the available options and their usage.

## Configuration Structure

All Neuron-specific options are nested under the `neuron_config` key:

``` python
from vllm import LLM

llm = LLM(
    model="meta-llama/Meta-Llama-3-8B-Instruct",
    max_model_len=256,
    tensor_parallel_size=8,
    additional_config={
        "neuron_config": {
            "num_batched_tokens_buckets": [256],
            "num_seqs_buckets": [1, 2, 4, 8],
            "on_device_sampling_config": {
                "temperature": "0"
            }
        }
    }
)
```

Or via command line:

``` bash
python3 -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Meta-Llama-3-8B-Instruct \
    --max-model-len 256 \
    --tensor-parallel-size 8 \
    --additional_config '{"neuron_config": {"num_batched_tokens_buckets": [256], "num_seqs_buckets": [8]}}' \
    --port 8000
```

## Configuration Options

### num_batched_tokens_buckets

**Purpose:** Specifies the prefill token counts for which the model will be compiled during prefill (prompt processing).

**Type:** `list[int]`

**Default:** Power-of-2 token counts from 128 up to `max_num_batched_tokens`

**Description:**

During prefill, the input segment is padded to the smallest bucket size that can accommodate it. The model is pre-compiled for each bucket size during warmup to avoid compilation latency during inference.

``` python
# Example: Only compile for 256 batched tokens
"num_batched_tokens_buckets": [256]

# Example: Multiple buckets for varying prompt lengths
"num_batched_tokens_buckets": [128, 256, 512, 1024]
```

**Considerations:**

- Each bucket adds to startup time (compilation) but reduces inference latency
- Buckets must be in strictly ascending order
- The largest bucket must equal `max_num_batched_tokens`
- Fewer buckets = faster startup, but more padding waste
- More buckets = slower startup, but less padding waste

**Example - Minimal Configuration:**

For applications with fixed-length prompts (e.g., always around 200 tokens):

``` python
"num_batched_tokens_buckets": [256]  # Single bucket, fastest startup
```

**Example - Production Configuration:**

For applications with varying prompt lengths:

``` python
"num_batched_tokens_buckets": [128, 256, 512, 1024, 2048]
```

### num_seqs_buckets

**Purpose:** Specifies the decode batch sizes (number of sequences) for which the model will be compiled during decode (token generation).

**Type:** `list[int]`

**Default:** Power-of-2 batch sizes from 1 up to `max_num_seqs`

**Description:**

During decode, each request generates one token at a time. Multiple requests can be batched together for efficiency. The model is pre-compiled for each batch size during warmup.

``` python
# Example: Only compile for batch size 8
"num_seqs_buckets": [8]

# Example: Multiple batch sizes for varying concurrency
"num_seqs_buckets": [1, 2, 4, 8, 16]
```

**Considerations:**

- Each batch bucket adds to startup time (compilation)
- Buckets must be positive integers in strictly ascending order
- The largest bucket must equal `max_num_seqs`
- The model will be compiled only for the specified batch sizes
- During inference, requests are batched to match the smallest bucket \>= current batch size
- Larger batch sizes improve throughput but may increase latency for individual requests

**Example - Fixed Concurrency:**

For applications with predictable request patterns:

``` python
"num_seqs_buckets": [8]  # Always process 8 requests at a time
```

**Example - Variable Concurrency:**

For applications with varying load:

``` python
"num_seqs_buckets": [1, 2, 4, 8]  # Handle 1-8 concurrent requests
```

### optimize_single_request_decode

The Qwen3.8-27B FP8 TP4 benchmark launcher enables this boolean with
`SINGLE_REQUEST=1`. The preset admits one active request and queues additional
requests. It uses batch bucket `[1]`, prefill buckets `[1024, 4096]`, and the
full 4,096-token decode graph.

Set `BENCH_PRESET=decode-29.65` on `tools/qwen3_5/serve_27b_fp8_tp4_bench.sh`
to reproduce the 29.65 decode tok/s control. This selects single-request mode,
512-column GDN projections, direct GDN page writes, and prepacked attention QKV.
The `decode-mlp-bindings` preset also selects the batch-one FP8 MLP tiles
and the TorchNeuron immutable-weight binding cache. It requires the pinned SDK
patch and a private nkilib package. Both presets use TorchNeuron Native 2.14
and vLLM 0.29. [Setup and hardware measurements](../../model-dev/qwen3-8-27b-decode-25ms-0.29.md)

The option defaults to `false`. With synchronous scheduling, one active batch,
CPU sampling, PP=1, and speculative decoding and structured outputs disabled,
the worker samples in the same call as model execution. It enables recursive
dictionary guards on supported PyTorch versions. After warmup, each worker
binds its serving thread to a separate physical CPU core when its affinity
mask contains enough cores for the TP group. For a single CPU vocabulary row,
vLLM applies its usual logit processors and uses a vectorized greedy reduction.
Each KV group also reuses the two device block tables required by the graph
until its physical page IDs change. A one-token step uploads the active compact
slot and reuses its constant token-owner and valid-count tensors.

### reuse_single_token_metadata

The `decode-prepared-metadata` benchmark preset enables this flag with
`optimize_single_request_decode`. A synchronous one-token step reuses the
per-layer metadata dictionaries while the request, model, KV configuration and
physical block tables match. Each call reads the current physical slot and
cached sequence length. A page remap or request change rebuilds the metadata.
The preset uses the same patched nkilib and TorchNeuron dependencies as
`decode-mlp-bindings`.

### Qwen projection weight layouts

The boolean options `qwen_prepack_gdn` and `qwen_prepack_qkv` default to
`false`. Set them in `additional_config.neuron_config` when compiling an
experimental Qwen graph. Both use the original checkpoint and support
independent request rows.

- `qwen_prepack_gdn` transposes each rank's BF16 Gated DeltaNet QKV, Z and
  output projection shards while loading them. Decode consumes the
  contraction-by-output layout directly.
- `qwen_prepack_qkv` stores the two chunks of a wide FP8 attention QKV
  projection as separate contiguous weights with matching per-column scales.
  At TP4 on Qwen3.8-27B these chunks have 1,792 output columns each.

### Qwen Gated DeltaNet decode

Set these options in `additional_config.neuron_config` when compiling a Qwen3.8-27B-FP8 TP4 decode graph.

- `qwen_gdn_output_tile_size` defaults to `0`. A width of `128`, `256`, or `512` groups each divisible BF16 projection shard by its output columns during checkpoint loading. Decode uses a batched matrix multiplication over these groups. Prefill restores the original contraction layout. A positive width takes precedence over `qwen_prepack_gdn`.
- `qwen_gdn_direct_pages` defaults to `false`. Enabling it writes each row’s updated FP32 convolution and recurrent state directly into its allocated page on single-token steps. Other cache geometries and prefill use the existing indexed writes.

The benchmarked combination used `qwen_gdn_output_tile_size=512`, `qwen_gdn_direct_pages=true`, and `qwen_prepack_qkv=true` with `optimize_single_request_decode=true`.

### decode_context_length_buckets

**Purpose:** Opt in to a second bucketing dimension on decode so the worker compiles smaller-shape NEFFs whose attention block-table is sized to a user-specified context-length bucket instead of `max_model_len`. Cuts decode attention HBM traffic when `max_model_len` is much larger than the typical effective KV (e.g. disaggregated inference with `max_model_len=131072` but effective KV under 16K).

**Type:** `list[int]`

**Default:** `None` (feature disabled; behavior is bit-identical to today).

**Description:**

When set, the decode worker compiles one NEFF for each `(num_seqs_bucket, ctx_bucket)` pair. It also compiles a `max_model_len` fallback NEFF. Each decode step selects the smallest context bucket that fits all positions used by the target and drafter: one position without speculation, `2k` positions for Eagle, or `2(k + 1)` positions for DFlash, where `k` is the number of speculative tokens. The worker head-trims the block table to the selected bucket. `torch.compile` automatically selects the cached NEFF for this shape.

**Validation:** Each value must be (1) strictly ascending, (2) strictly less than `max_model_len`, and (3) divisible by `P_MAX = 128` (NKI attention tile constraint).

``` python
# Example: single bucket plus fallback (typical DI deployment)
"decode_context_length_buckets": [16384]

# Example: multiple buckets for varied effective-KV distributions
"decode_context_length_buckets": [4096, 8192, 16384]
```

**Considerations:**

- Each `(batch, ctx)` pair is a separate NEFF compile. With EAGLE3 speculative decoding, the count is multiplied by 3 (target with-spec, target without-spec, draft).
- The runtime `neff_execution_count` Prometheus label is unchanged so existing dashboards keep working; the compile-time `COMPILATION_TIME` label gains a `_ctx{S}` suffix.
- Sliding-window attention layers ignore this setting (they have their own tighter bound from the window).

See `decode-context-length-bucketing` for the full design.

### on_device_sampling_config

**Purpose:** Enables on-device sampling for async execution.

**Type:** `dict`

**Default:** `None` (sampling performed on CPU)

**Description:**

When enabled, token sampling (argmax for greedy, or probabilistic sampling for temperature \> 0) is performed on the Neuron device instead of the CPU. This enables asynchronous execution where the model can process the next batch while the previous batch's results are being transferred.

``` python
"on_device_sampling_config": {
    "temperature": "0"  # Greedy sampling (argmax)
}
```

**Parameters:**

- `temperature`: String value for sampling temperature
  - `"0"` - Greedy sampling (deterministic, fastest)
  - Other values - Not yet supported (raises `NotImplementedError`)

**Requirements:**

- On-device sampling is required for async scheduling (`async_scheduling=True`)
- Currently only greedy sampling (temperature=0) is supported

**Example:**

``` python
from vllm import LLM, SamplingParams

llm = LLM(
    model="meta-llama/Meta-Llama-3-8B-Instruct",
    additional_config={
        "neuron_config": {
            "on_device_sampling_config": {"temperature": "0"},
            "num_batched_tokens_buckets": [256]
        }
    }
)

# Use temperature=0 in SamplingParams to match on-device config
sampling_params = SamplingParams(max_tokens=50, temperature=0.0)
```

### max_jump_forward_tokens

**Purpose:** Enables jump-forward (JF) decoding for structured-output requests. When there is a deterministic string that can be used to advance a request, we tokenize this string to skip forward passes.

**Type:** `int`

**Default:** `0` (disabled)

**Description:**

Jump-forward decoding is disabled by default, only compatible with structured output requests, and mutually exclusive with speculative decoding.
Setting a value `> 0` requires `enable_structured_outputs=true`. If structured outputs are not enabled, `max_jump_forward_tokens` is forced back to `0` (JF only applies to grammar-constrained requests).

``` python
llm = LLM(
    model="meta-llama/Meta-Llama-3-8B-Instruct",
    additional_config={
        "neuron_config": {
            "enable_structured_outputs": True,
            "max_jump_forward_tokens": 3,
        }
    },
    # JF decoding requires the xgrammar backend.
    structured_outputs_config={"backend": "xgrammar"},
)
```

**Considerations:**

- **Disabled by Default** The default is `0`.
- **Extra NEFF.** If JF decoding is enabled, we must compile the JF NEFF, which adds to compile time.
- **Mutually exclusive with speculative decoding.** JF decoding and spec-decoding are mutually exclusive. If both are turned on, we default to spec-decoding only.
- **Supported with data parallelism (DP > 1).** We support DP > 1 with jump forward decoding by using the JF NEFF on the entire DP group if any rank has JF tokens.
- **Incompatible with logprobs.** Taking inspiration from the original jump-forward implementation in SGLang, we disable proper logprobs for JF decoding.

See `structured-outputs-and-tool-calling` for the design details.

## Complete Configuration Example

Here's a complete example showing all options:

``` python
from vllm import LLM, SamplingParams

# Create LLM with all Neuron options configured
llm = LLM(
    model="meta-llama/Meta-Llama-3-8B-Instruct",
    max_model_len=1024,
    max_num_seqs=8,
    tensor_parallel_size=8,
    additional_config={
        "neuron_config": {
            # Compile for these prefill token counts
            "num_batched_tokens_buckets": [128, 256, 512, 1024],

            # Compile for these batch sizes during decode
            "num_seqs_buckets": [1, 2, 4, 8],

            # Enable on-device greedy sampling
            "on_device_sampling_config": {
                "temperature": "0"
            }
        }
    }
)

# Run inference
prompts = ["What is machine learning?"]
sampling_params = SamplingParams(max_tokens=100, temperature=0.0)
outputs = llm.generate(prompts, sampling_params)
```

## Configuration Tips

**Startup Time vs. Flexibility Trade-off:**

- Fewer buckets = faster startup, but less flexibility
- More buckets = slower startup, but handles more scenarios efficiently

**Recommended Approach:**

1. Start with minimal configuration (single bucket) during development
2. Profile your workload to understand prompt length distribution
3. Add buckets that match your 25th, 50th, 75th, and 95th percentile lengths
4. Remove unused buckets to speed up startup

**Memory Considerations:**

- Each compiled bucket consumes device memory
- Monitor memory usage when adding many buckets
- Consider using larger buckets with more padding vs. many small buckets

## Troubleshooting

**"Request exceeds largest bucket" Error:**

Your input exceeds the largest `num_batched_tokens_buckets` value. Either:

1. Add a larger bucket to your configuration
2. Reduce your input length

**Compilation During Inference:**

If you see compilation messages after warmup, you may have inputs that don't match any configured bucket. Check your bucket configuration covers your actual workload.

**"Only support greedy sampling" Error:**

Currently, on-device sampling only supports `temperature=0`. For non-greedy sampling, remove `on_device_sampling_config` to use CPU sampling.
