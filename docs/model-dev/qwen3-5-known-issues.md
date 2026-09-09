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

### Chunked prefill -- previously listed as unavailable

**This entry used to say chunked prefill was impossible and that the factory
raised on it. Both halves are now wrong.** What is true is narrower: the
*segmented-attention kernel* is unusable at `head_dim=256`, because a head
must fit in one SBUF partition. Chunked prefill does not need that kernel.

`attention.py::cached_prefill_attention` gathers the whole addressable
context, masks by absolute position, and bounds the score matrix by tiling the
**query** axis rather than the key axis -- so a chunk attends to every
previously cached token and a chunk boundary changes nothing. Validated
end-to-end through the full hybrid stack against HuggingFace by
`test_qwen3_5_chunked_prefill_e2e.py`, over seven different chunkings of one
prompt, plus prefix hits, divergent continuations sharing a prefix, and
decode-after-chunking.

The plumbing chunking needs was already correct and is now tested rather than
assumed: the runner carries absolute positions
(`num_computed_tokens + arange`), redirects padding writes to the reserved
null block, and passes `num_valid_tokens`; `_trailing_window` ends the
convolution window at the last real token and `mask_padding` zeroes both
`beta` and `g`, so padding leaves neither state advanced.

**The trap that was actually there.** Selection, not capability. The cached
path was chosen on `meta["kv_segment_size"] > 0`, which covers prefix caching
today only because this runner refuses APC unless segmented prefill is also
on. Nothing about that is a Qwen3.5 property -- and if it is ever relaxed, the
failure is not an exception: prefill runs flash attention over the new tokens
only, attends to a fraction of the prompt, and returns fluent, confident,
wrong output. The condition is now stated directly as
`Qwen3_5TextConfig.has_cached_prefill_context` (chunking **or** prefix
caching), resolved once at construction. It has to be static and it can be:
the cached path masks rather than slices, so it is equally correct with no
prior context.

### Multi-token prediction (MTP) -- previously listed as not implemented

**Also now wrong.** The predictor is built, loaded and driven; see
`vllm_neuron/model/qwen3_5/mtp.py` and `vllm_neuron/vllm/spec_decode/mtp.py`.
It is opt-in through
`speculative_config={"method": "mtp", "num_speculative_tokens": K}`, and with
speculation off the `mtp.*` weights are still skipped by prefix and no
speculative buffers are allocated.

The checkpoint's 15 `mtp.*` tensors are one full-attention decoder layer plus
a fusion projection and three norms, shape-identical to a target layer, so
`Qwen3_5DecoderLayer` is reused unchanged. Numerical parity is against an
oracle assembled from HuggingFace's own `Qwen3_5DecoderLayer` and
`Qwen3_5RMSNorm` in the order the installed vLLM `qwen3_5_mtp.py` composes
them (`transformers` ships no MTP class).

**Two traps worth knowing, both silent.**

*The norm fold.* `pre_fc_norm_embedding` and `pre_fc_norm_hidden` end in
`embedding.weight` and `hidden.weight`, so the `*norm.weight` filter the
target model uses to apply HF's `+1` fold reaches neither. They loaded
unfolded -- computing `x_norm * w` where HF computes `x_norm * (1 + w)` --
and, since the released weights sit near zero, the result stayed finite and
fluent at a much lower acceptance rate. That reads as "MTP is not worth much",
not as a bug. Caught by `tools/qwen3_5/run_mtp_checkpoint_gate.py` against the
real 0.8B; the loader now keys off the fold predicate itself.

*The recurrent state.* Verification runs `K+1` candidates through the target
in one forward, before the rejection sampler has ruled. Full attention needs
no cleanup -- a rejected token's KV sits in a slot the next step overwrites,
hidden by the causal mask until then. **A recurrence has no mask**: every
candidate the delta rule walked over has already folded itself into the state
the next step resumes from, and the rule is not invertible. Accepting two of
five leaves every GatedDeltaNet layer three tokens ahead of the truth, with no
error and no visible corruption. `_update_states_after_model_execute` -- until
now a documented no-op reading "Neuron does not support hybrid models yet" --
selects the state matching the accepted prefix; every candidate's conv state
is a slice of one retained window, while the recurrent accumulators have to be
stored per prefix.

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

## Refused at startup

Configurations this backend rejects rather than half-supports, because each
one's failure mode is wrong output rather than an error.

### Automatic prefix caching is refused

Not a gap to fill opportunistically -- a **startup error**, because the failure
it prevents is silent.

A prefix hit hands the model a request whose first N tokens are already
computed: `num_computed_tokens > 0`, and those tokens are *not* re-presented as
input. The full-attention layers handle that correctly -- the shared KV is in
the block table and `cached_prefill_attention` reads it (see "Chunked prefill"
under Resolved). The GatedDeltaNet layers do not, and cannot yet. Their state
is per **request**: one page spanning `max_model_len`
(`Qwen3_5GatedDeltaNet.state_index`), and `cached_seq_len > 0` is precisely
what tells `forward_paged` to *keep* the page it was handed rather than zero
it. A request inheriting someone else's prefix owns a different page, never
advanced over that prefix, so it resumes the recurrence from stale or zero
state while attention correctly sees the full shared context.

**The two layer kinds then disagree about how much history exists, and nothing
raises.** 16 of the 27B's 64 layers attend to the whole prefix; the other 48
behave as though the sequence just started. The result is fluent output
conditioned on a prefix most of the model never saw -- the same class of
failure as the selection bug above, and equally undetectable from the output.

What would fix it is vLLM's `mamba_cache_mode="align"` state pages, so a
recurrent snapshot can be shared and copied at a page boundary the way KV
blocks are, plus the eviction/preemption/cancellation lifecycle around them.
That is real work, and **on this hardware it is unlikely to repay it**: a
single Trainium2 device with 4 cores and 96 GB leaves a small block pool, so
there is little room to retain a prefix long enough to hit it. The measured KV
sizing on this host is a reminder of the scale involved -- a hybrid request
addresses 9 blocks, not 128, and asking for 1024 blocks instead of 72 reserved
12.50 GiB of 14.71 GiB free and killed the graph load
(`qwen3-8-27b-fp8-tp4-pp1-benchmark.md`).

Serve with `--no-enable-prefix-caching`. Note this is *unrelated to chunked
prefill*, which is supported: a chunk's prior context belongs to its own
request, so the state page it resumes from is the one that wrote it. The
refusal message says so, because "prefix caching is unsupported" otherwise
reads as "long prompts do not work".

For reference, upstream's `Qwen3_5MTP` refuses `mamba_cache_mode="all"`
outright even where align *is* implemented, so a future implementation here
should support align only.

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

### MTP is not yet measured on device, and async MTP is refused

What is implemented and tested is listed above; what is *not* done is a device
ladder. Compile time, peak memory, TTFT, inter-token latency, throughput and
acceptance rate have not been measured for `method="mtp"` on real hardware,
and no MTP-versus-no-MTP serving comparison has been run. Until it is, treat
the throughput benefit as unquantified rather than as demonstrated -- the
correctness argument stands on component and state-lifecycle tests, not on a
served workload.

Async scheduling with MTP **raises at startup**, deliberately.
`MTPProposer._reject_unsupported_scheduling` refuses it because async
scheduling advances `num_computed_tokens` before the rejection sampler's
verdict is known, and the accepted-prefix state selection above has to run
before the next forward reads the state. That ordering is implemented and
tested for synchronous scheduling only. Serve with `--no-async-scheduling`.

Prefix caching is refused outright (see below), so MTP-with-prefix-caching is
not a configuration that can be reached at all.

Also not done: masking rejected KV positions and realigning the *draft's* own
KV history. The target's paged cache does not need it (the causal mask hides a
rejected slot until it is overwritten); whether the draft's does is untested.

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

### Vision input is not served

The text decoder only; no vision tower is built. Every released checkpoint
carries a `vision_config`, so the runner always supplies a
`vision_neuron_config` -- accepted so the checkpoint loads, then discarded
with a warning. `model.visual.*` weights are skipped by prefix. Image and
video inputs do not work.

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
