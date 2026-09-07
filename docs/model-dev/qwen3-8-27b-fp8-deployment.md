# Qwen3.8-27B FP8: what works, what it cost, and what is left

Status of the FP8 deployment of `Qwen/Qwen3.8-27B-FP8` on `trn2.3xlarge`
hardware, and of the plan it was built against
(`distributed_qwen3.8_plan.md`, which asked for TP=4 x PP=4 across four
hosts).

**The headline is that the plan's premise changed twice under measurement.**
FP8 prefill was recorded as impossible on Trn2 and is not. And the TP=4
topology the plan chose could not serve this model's attention at all --
for a reason that has nothing to do with FP8, and that pipeline parallelism
cannot fix.

## What now works

| | |
|---|---|
| FP8 prefill MLP (packed ROW) | Works. ~2.6% relative error, the e4m3 floor |
| FP8 QKV projection | Works, via width-based output chunking |
| FP8 output projection | **Not possible** -- kernel requires head_dim <= 128 |
| Official block-scaled FP8 checkpoint | Loads. 400/400 quantized keys |
| GatedDeltaNet under an FP8 checkpoint | Dequantized to BF16, exactly |
| TP=4 on one host | Works, after the QKV chunking |
| TP=4 x PP=4 across four hosts | Not implemented; see "What is left" |

FP8 coverage is ~65.7% of the served weights: the MLP (61.6%) plus the QKV
half of attention (~4%). GatedDeltaNet, the output projection, embeddings and
the LM head stay BF16.

Reproduce with, in order:

```
tools/qwen3_5/run_fp8_component_gate.py      # packed-ROW MLP, on device
tools/qwen3_5/run_fp8_fused_norm_device.py   # rmsnorm_quant -> mlp, on device
tools/qwen3_5/run_fp8_checkpoint_gate.py     # the real 29 GiB checkpoint
tools/qwen3_5/run_fp8_qkv_numeric_gate.py    # QKV numerics per width, on device
tools/qwen3_5/run_fp8_qkv_sbuf_probe.py      # the TP=4 SBUF ceiling (no device)
tools/qwen3_5/serve_27b_fp8_tp4.sh           # the server
tools/qwen3_5/query_27b_fp8.py               # generation + latency
```

## Measured acceptance, single host, TP=4

Serving `Qwen/Qwen3.8-27B-FP8` on one `trn2.3xlarge`: 2048-token context and
prefill bucket, one concurrent request, synchronous scheduling, CPU sampling,
prefix caching off.

| | |
|---|---|
| Generation | `The capital of France is` -> ` Paris.\nThe capital of Germany is Berlin.\nThe capital of Italy is Rome...` |
| Determinism | two identical greedy requests agree |
| TTFT | 1517 ms |
| Decode | 181.9 ms/token (5.5 tok/s) |
| KV pool | 64 blocks, 16 tensors, 0.78 GiB/core |
| Cold start | 24 min 15 s |
| Warm restart | 8 min 07 s, byte-identical output |
| FP8 residency | block-scaled FP8 checkpoint read; MLP + QKV per-channel FP8 |
| EFA | not initialized (`EFA device None not found`); no cross-host collectives |

The KV pool is 16 tensors because only 16 of the 64 layers are full
attention; the other 48 carry GatedDeltaNet conv and recurrent state.

**The output check earns its place.** Before the width fix below, this same
server started, loaded the real checkpoint, generated exactly 32 tokens
deterministically at 5.4 tok/s with a 1511 ms TTFT -- and emitted
`' 999999999999...'`. Every structural signal was green. `query_27b_fp8.py`
therefore checks for degenerate output explicitly, because an earlier revision
of it reported that run as a pass.

## The three things that were actually blocking

### 1. ROW does take an input scale (it is packed into the activation)

The prior conclusion -- that Trn2 FP8 prefill was impossible -- rested on
"ROW has no input-scale argument". It has one; it travels *inside* the
activation tensor as a trailing 4 bytes per token. Details, including the two
compiler-flag traps, are in the correction section of
`qwen3-5-real-checkpoint-bringup.md` and in `qwen3-5-known-issues.md`.

Consequence: no calibration set, no `STATIC` migration, no offline artifact.

### 2. The fused QKV does not fit SBUF at TP=4 -- and the obvious fix is wrong

Width 3584 (`q_gate_size` 3072 + 2x256 KV) exceeds the kernel's
per-partition SBUF budget by 7.7%, **identically in BF16 and FP8**, at every
prefill length, with no SBUF knob that lifts it -- and PP keeps TP=4 per
stage, so it cannot help either. So the 27B was never servable at TP=4 in
*any* precision before this work, contrary to what had been recorded.

Narrowing the call fixes it, but **not at the q/gate seam**. `q_gate_size` is
3072 at TP=4, and FP8 ROW at width 3072 compiles cleanly and returns numbers
122% off:

    512 / 1024 / 1536 / 2048 / 2560 / 2688 / 2816   0.23%  correct
    2944                                            RuntimeError
    3072                                            122%   COMPILES, WRONG
    3584                                            SBUF budget exceeded

That split was chosen from compile results and shipped the `' 999999...'`
server described above. The width is what matters and the seam is irrelevant
-- in BF16 a split call is bitwise identical to the fused one -- so the output
is chunked into verified widths instead: 3584 -> 1792 + 1792.

The deeper gap was procedural: the MLP had a numerical device gate from the
start and the QKV projection had none. It has one now
(`run_fp8_qkv_numeric_gate.py`), and it cannot be a unit test --
`qkv_proj`'s torch fallback raises on quantization rather than dequantizing,
so FP8 attention has no CPU reference at all. See `qwen3-5-known-issues.md`.

### 3. The output projection cannot be ROW-quantized at head_dim 256

The o-proj ROW path asserts `D <= 128` of the 4D layout and `N <= 17` of the
2D one. This model's `head_dim` is 256, so neither reading is reachable. It
stays BF16, at a cost of ~1.9% of weights.

## Deviations from the plan, and why

- **Single host, TP=4, not TP=4 x PP=4.** PP was chosen because TP=8 crosses
  hosts and cross-host Neuron collectives are unavailable here. With FP8
  working the model fits one host, so PP now buys throughput and capacity
  rather than the ability to serve. It is also, per (2) above, not a way to
  reach TP=4 -- every stage would still hold a 3584-wide QKV shard.
- **No 2176-wide MLP partition split.** The plan asked for the TP=4 MLP shard
  to be split in two. Measured unnecessary: I=4352 compiles and matches. The
  `ceil(I/512) <= 8` heuristic that predicted otherwise does not describe the
  tiling CTE uses for a pre-quantized input.
- **Output projection in BF16**, per (3). The plan asked for MLP *and*
  full-attention weights.

## What is left

**Pipeline parallelism for this family is not implemented.** The guard in
`platform.py` rejects any architecture that is not `GptOssForCausalLM` and
requires `quantization == "bf16"`, but relaxing it is not the work: `qwen3_5/`
has no stage concept, and the partitioned form exists only in
`gpt_oss/model_bf16.py`.

The infrastructure is model-agnostic and reusable -- `PipelineStage` in
`vllm_neuron/parallel/pipeline.py` already supports an explicit
`[16, 16, 16, 16]` partition -- so the remaining work is a bounded
restructuring of the Qwen model:

- `layers` as a `ModuleDict` keyed by **global** layer id, with
  `owned_layers()` in place of enumeration;
- `embed_tokens`, `norm` and `lm_head` present only on the owning stage;
- `hidden_states_in` on the forward, returning before the final norm and
  logits on intermediate stages;
- `get_kv_spec` and `bind_kv_cache` over owned layers only -- including
  GatedDeltaNet's conv and recurrent state, which 48 of the 64 layers have
  and which GPT-OSS has no equivalent of;
- the branch's documented untranslated replica-group gap.

It can be rehearsed on a single host at PP=4/TP=1 against
`tools/qwen3_5/build_tiny_checkpoint.py`, which is how the plan's PP=1-vs-PP=4
token-equality gate would be met without four instances.

Before doing it, note that its motivation has changed: it is now a
throughput and capacity feature, not the route to serving this model.
