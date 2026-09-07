# Qwen3.5 / Qwen3.8 on Neuron: known issues

A scannable index of what does not work yet, or cannot on this hardware, for
the Qwen3.5-family text decoder (`vllm_neuron/model/qwen3_5/`). The narrative
docs (`qwen3-5-real-checkpoint-bringup.md`, `qwen3-5-tp8-device-bringup.md`)
record how each of these was found; this page exists so a reader does not
have to reconstruct that from the investigation logs. Each entry says what is
true today, why, and what -- if anything -- would change it.

For the FP8 27B specifically -- what works, the coverage it reaches, and the
pipeline-parallel work that is *not* done -- see
`qwen3-8-27b-fp8-deployment.md`.

## Resolved

### FP8 weights on Trainium2 -- previously listed as hardware-gated

**This entry used to say FP8 could not run on Trn2. That was wrong, and the
distinction matters: it was a kernel-integration gap plus a compiler flag, not
a hardware limit.** FP8 prefill runs on Trn2 today, measured at the real 27B
dims against a scale-aware CPU reference (~2.63% relative error, which is
e4m3's 3-bit mantissa, at both the TP=4 and TP=8 shard widths, with zero rows,
clamped extremes and 2K padding). Reproduce with
`tools/qwen3_5/run_fp8_component_gate.py`.

The observation the old entry rested on is real and still worth knowing: with
FP8 weights the CTE MLP kernel sets its PE-transpose destination dtype to the
weight dtype while the hidden state being transposed is BF16, and gen3
requires the two to match --
`nc_matmul (transpose mode) dst dtype must match input dtype on gen3+`. That
fires for `ROW` and `STATIC` alike. The error was the conclusion drawn from
it: that `ROW` could not instead hand the kernel an already-FP8 activation,
"because ROW has no input-scale argument". **ROW does take an input scale --
packed into the activation tensor rather than passed alongside it.**
`mlpp_input_has_packed_scale` is true for logical-ROW as well as MX, and
`load_packed_hidden_scales` reads a per-token fp32 multiplier from a trailing
four bytes, so the activation is `[T, H+4]`.

So no calibration data and no `STATIC` migration were needed. `Qwen3_5MLPFP8`
owns the post-attention RMSNorm and calls `NF.rmsnorm_quant(ROW)`, which emits
exactly that layout -- the same structure llama3's Trn2 static-FP8 MLP uses,
and the one `qwen3_vl/model_mxfp8.py` already used for MX.

Two things are still required on Trn2, and both are environment settings:

- `UNSAFE_FP8FNCAST=1`, set by `model_fp8._enable_legacy_fp8_cast()`, for the
  NKI-internal `e4m3fn -> e4m3` cast.
- `NEURON_CC_FLAGS="--internal-hlo2tensorizer-options=--experimental-unsafe-fp8e4m3fn-as-fp8e4m3"`
  for the **HLO entry boundary**, which the first does not cover. Without it
  neuronx-cc rejects the graph with
  `[NCC_EVRF051] Data type F8E4M3FN is not supported on TRN1/TRN2`.
  `factory.py` checks for this at startup and prints the flag rather than
  setting it, since `NEURON_CC_FLAGS` carries unrelated options.

Both casts are exact here: everything is clamped to 240 and the legacy e4m3
and OCP e4m3fn encodings are bit-identical below it.

**Trap if you touch this.** `NCC_EVRF051` recommends
`--experimental-unsafe-fp8e4m3fn-as-fp8e4m3` at *driver* level, which
neuronx-cc 2.27.5334.0 does not recognize; the driver-level `--internal-`
spelling **is** accepted but is a silent no-op for the verifier, and adding
`=1` to it is an argparse error. Only the `hlo2tensorizer` pass-through above
works. When testing compiler flags, check `rc=0` *and* that a NEFF was
produced -- an argparse rejection prints `compile: error:`, not `[ERROR]`, so
grepping for `[ERROR]` reports a false pass.

Separately, `NF.mlp`'s `ceil(I/512) <= 8` PSUM heuristic rejects the TP=4
shard (I=4352 needs 9 banks), which is what used to send TP=4 into a
scale-unaware torch fallback. It does not describe the tiling CTE uses for a
pre-quantized input: I=4352 compiles and matches. Packed-ROW inputs now defer
to the kernel, so the shard does **not** need splitting into two 2176-wide
partitions.

### The 27B's fused QKV did not fit SBUF at TP=4 -- in either precision

Worth reading even though it is fixed, because three different things get
blamed for it first.

`NF.qkv_proj` at the 27B's TP=4 fused width of **3584** could not compile on
Trn2:

```
[NCC_INKI016] Kernel validation exception: SBUF budget exceeded even after
reducing weight buffers: sbuf_tile_space_non_buffered=229380, available=212984
```

3584 is `q_gate_size` 3072 plus two 256-wide KV blocks. The q half is doubled
because `attn_output_gate: true` -- each head carries its gate alongside its
query, so `q_gate_size = q_heads_per_rank * 2 * head_dim`.

**What it is not**, each measured rather than assumed:

- **Not FP8.** Byte-for-byte identical in BF16. FP8 neither causes nor worsens
  it. This is also why "the 27B is servable at TP=4 in BF16" was wrong wherever
  it was written down -- that was inferred from head-count divisibility (TP
  must divide 24) and never run.
- **Not the prefill bucket.** Identical at T=128, 256, 512, 1024 and 2048. A
  run that compiles five buckets and dies on bucket *128* is this, not memory
  pressure -- which is exactly how it first presented.
- **Not an SBUF setting.** `use_auto_allocation`, `sbm_use_auto_alloc` and
  `sbm_default_stack_alloc` all leave `available` at 212984; setting
  `sbm_lower_bound`/`sbm_upper_bound` only lowers it.
- **Not something pipeline parallelism fixes.** PP keeps TP=4 *per stage*, so
  every stage's shard is still 3584. A TP=4 x PP=4 topology cannot serve the
  full-attention layers however much else is fixed.

Width sweep at H=5120, T=2048: 256, 512, 1536, 2048, 2560 and 3072 all compile
in both precisions; 3584 does not. So TP=8 (2048) and TP=16 (1536) were always
fine and TP=4 never was.

**Fixed** by splitting the call at `q_gate_size` into the q+gate block and the
KV block, both of which fit, and concatenating. That is exactly equivalent
rather than an approximation: the halves are disjoint output columns of one
matmul, this model uses `NF.qkv_proj` as a *pure* projection (QK-norm and RoPE
are applied afterwards in `_project`, not fused into the kernel), and a ROW
scale is per output channel so it slices with its columns. Only taken above
`_MAX_FUSED_QKV_WIDTH`, so TP=8 still makes a single call.

Reproduce the limit with `tools/qwen3_5/run_fp8_qkv_sbuf_probe.py`, which is
trace-only and needs no device.

## Hardware-gated

### TP=16 is unreachable for this family

Not a bug to fix -- a hard ceiling. vLLM requires `num_attention_heads % tp
== 0`; the 27B has 24 attention heads (`24 = 2^3 * 3`), so 8 is the largest
usable power of two regardless of hidden size or intermediate size. TP=8 is
therefore the maximum degree, not a starting point. A latent Q-head-padding
path (`padded_q_heads`, `q_head_indices`, `kv_head_index`) exists and is
correct, but nothing in the vLLM engine can reach it -- the head-divisibility
check runs first.

## Coverage gaps

### GatedDeltaNet layers are never quantized

48 of the 64 layers (20.7% of served weights) use plain `nn.Linear` for their
five projections, with no kernel-level quantization path. Under
`quantization="fp8"` they stay BF16 regardless -- only the MLP and
full-attention projections (69.9% of weights) are covered. A GDN quant path
would need a new dequant/quant kernel wrapper; not started.

### FP4 is not implemented

Not a gap so much as a non-target: no official FP4 checkpoint exists for
Qwen3.5/3.8 (the quantized release, `Qwen/Qwen3.8-27B-FP8`, is FP8), and
Trn2 has no FP4 tensor-engine format to target even if one existed. An FP4
`quantization_config` is refused by name at startup rather than silently
misread -- see "FP4 is not applicable and not implemented" in the bringup doc.

### Multi-token prediction (MTP) is not implemented

Both released checkpoints (0.8B and 27B) ship 15 `mtp.*` tensors and declare
`mtp_num_hidden_layers=1`. Nothing builds an MTP subtree; those weights are
skipped by prefix at load time, same as `model.visual.*`. The model serves
correctly as a plain decoder -- speculative decoding is simply unavailable.
`factory.py::_validate_config` warns about this rather than raising, since
raising would make every real checkpoint unservable.

### Vision input is not served

The text decoder only; no vision tower is built. Every released checkpoint
carries a `vision_config`, so the runner always supplies a
`vision_neuron_config` -- accepted so the checkpoint loads, then discarded
with a warning. `model.visual.*` weights are skipped by prefix. Image and
video inputs do not work.

### Chunked/segmented prefill is unavailable

`head_dim=256` exceeds the segmented-attention kernel's 128-element partition
bound, and `Qwen3_5Attention.forward_prefill` has no segmented branch at all
(unlike `qwen3`, which dispatches to `NF.segmented_attention`). Handed a
chunk, it would attend within that chunk only and silently ignore everything
cached before it -- coherent, confident, wrong output. `factory.py` raises at
startup if `kv_segment_size_buckets` is set (i.e. whenever
`max_num_batched_tokens < max_model_len`); single-shot prefill
(`max_num_batched_tokens == max_model_len`) is required.

## Performance, not correctness

### GDN prefill runs the torch chunk rule

The scan kernel is exact on device in isolation at every geometry, dtype,
decay regime, padding, and TP degree tried, yet costs 51 tokens at TP=1
(128 -> 77) once the 18 GDN call sites in the full graph interact with the
interleaved attention layers. Prefill falls back to the (slower) torch chunk
rule rather than the device kernel until that scheduling interaction is
understood. See "Still open" in the bringup doc.

## Known bug, not yet fixed

### Vision auto-config synthesizes a bucket floor even for text-only runs

`_resolve_vision_auto_config` (`vllm_neuron/vllm/platform.py`) synthesizes a
`vision_attention_block_size` of 2048 from the mere presence of
`vision_config` in the checkpoint, then rejects any smaller token bucket:
`ValueError: Largest bucket (256) is smaller than vision_attention_block_size
(2048)`. Workaround: raise `max_model_len` to >= 2048. The durable fix is
letting a text-only model opt out -- shared code with every multimodal model
on this backend, so it touches more than `qwen3_5`.

## Explicitly out of scope for this work

**On-device sampling** was part of the original two-goal investigation for
this effort (support sampling mode on Neuron; support FP8 weights) but was
dropped from scope -- another workstream owns it. Noted here only so its
absence from this list is not mistaken for "solved" or "forgotten": the
plugin's on-device sampling infrastructure exists and is on by default
(`on_device_sampling_config`); Qwen3.5's own test harness explicitly disables
it only because building a `Sampler` needs a live TP process group that a
unit test does not have.
