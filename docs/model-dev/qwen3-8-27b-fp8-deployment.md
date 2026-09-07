# Qwen3.8-27B FP8: what works, what it cost, and what is left

Status of the FP8 deployment of `Qwen/Qwen3.8-27B-FP8` on `trn2.3xlarge`
hardware, and of the plan it was built against
(`distributed_qwen3.8_plan.md`, which asked for TP=4 x PP=4 across four
hosts).

**The plan is implemented and running at its target topology** -- PP=4 x TP=4
across four hosts, from the official FP8 checkpoint -- but two of its premises
changed under measurement on the way there. FP8 prefill was recorded as
impossible on Trn2 and is not. And the TP=4 shard width could not compile its
attention at all, in either precision, until that was fixed -- so the 27B had
never been servable at TP=4, which is the width every PP stage also holds.

## What now works

| | |
|---|---|
| FP8 prefill MLP (packed ROW) | Works. ~2.6% relative error, the e4m3 floor |
| FP8 QKV projection | Works, via width-based output chunking |
| FP8 output projection | **Not possible** -- kernel requires head_dim <= 128 |
| Official block-scaled FP8 checkpoint | Loads. 400/400 quantized keys |
| GatedDeltaNet under an FP8 checkpoint | Dequantized to BF16, exactly |
| TP=4 on one host | Works, after the QKV chunking |
| Qwen3.5 pipeline stages | Implemented; PP=4 == PP=1 token-for-token |
| TP=4 x PP=4 across four hosts | Works. Matches single-host output byte for byte |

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

- **No 2176-wide MLP partition split.** The plan asked for the TP=4 MLP shard
  to be split in two. Measured unnecessary: I=4352 compiles and matches. The
  `ceil(I/512) <= 8` heuristic that predicted otherwise does not describe the
  tiling CTE uses for a pre-quantized input.
- **Output projection in BF16**, per (3). The plan asked for MLP *and*
  full-attention weights; the QKV half is FP8, the o-proj cannot be.
- **Every PP stage must own a full-attention layer.** Only full-attention
  metadata carries the prefill/decode split, and a stage sees metadata for its
  own layers alone. `full_attention_interval` is 4, so [16,16,16,16] gives
  every stage four -- it constrains nothing real, and is checked at
  construction rather than left to fail on the first forward.
- **PP is no longer what makes this servable.** It was chosen because TP=8
  crosses hosts; with the QKV width fixed, TP=4 works on one host too. Both
  topologies are verified, and they produce identical output. PP buys capacity
  and headroom rather than feasibility.

Both topologies, measured, one concurrent request:

| | one host, TP=4 | four hosts, PP=4 x TP=4 |
|---|---|---|
| TTFT | 1517 ms | 1394 ms |
| decode | 181.9 ms/tok (5.5/s) | 248.8 ms/tok (4.0/s) |
| cold start | 24 min 15 s | 15 min 14 s |
| KV per stage | 16 tensors, 0.78 GiB | 4 tensors, 0.39 GiB |

Decode is slower per token under PP because a single in-flight request walks
four stages over TCP with nothing to fill the bubble; cold start is faster
because each host compiles 16 layers instead of 64. Neither is a throughput
measurement.

## Pipeline parallelism, and how it was verified

Qwen3.5 is partitioned the way GPT-OSS is: `layers` is a `ModuleDict` keyed by
the **global** layer ID, the embedding lives on the first stage, the final norm
and LM head on the last, the forward takes `hidden_states_in`, and an
intermediate stage returns activations with no norm, no gather and no logits.

Global IDs matter more here than for a uniform model. `layer_types[i]` decides
whether layer i is full-attention or GatedDeltaNet, so a stage that renumbered
from zero would build the wrong *kind* of layer and load attention weights
into a recurrent one. Both cache groups are stage-filtered, and
`bind_kv_cache` looks caches up by global ID for the same reason. The
four-host run reports `4 tensor(s)` of paged KV per stage -- exactly the four
full-attention layers in each 16-layer run, which is the cheapest available
confirmation that the filtering put the caches where the layers are.

Three levels of verification, because each catches what the others cannot:

1. **In-process** (`test_qwen3_5_pipeline_stages.py`): stages built in one
   process, weights copied across *by name* -- which only works because the
   names are global -- and hidden states handed along as the transport would.
   PP=4 and PP=2 both reproduce PP=1 to 1e-5.
2. **Single host, on device**: the real 0.8B at PP=1 versus PP=4 over 24
   layers, greedy, four prompts. Same token IDs.
3. **Four hosts**: the same comparison across 10.0.7.18, 10.0.9.198,
   10.0.10.222 and 10.0.2.18. Same token IDs; then the 27B FP8 at
   PP=4 x TP=4, whose output matches the single-host TP=4 run byte for byte.

Transport: zero device-barrier failures, world and pp process groups on gloo
with no `neuron` backend near them, cross-stage traffic over TCP. That is what
makes multi-host work at all -- naming `neuron` on the world group makes
torch-neuronx run `_neuron_runtime_setup` over it immediately, and its barrier
would span hosts and need the EFA/RDMA path this design bypasses. None of it is
visible on one host, where every rank shares a loopback address and one core
window, so a passing single-host run says nothing about a multi-host one.

One integration gap had to be closed before any of this ran on a real
checkpoint: pipeline parallelism read `hf_config.num_hidden_layers`, and every
released Qwen3.5-family checkpoint is a multimodal wrapper that keeps the count
under `text_config`. In `platform.py` that rejected every real checkpoint
outright; in `neuron_worker` it was quieter and worse, since `None` there
builds a stage descriptor for one layer.

## What is left

- **Throughput.** Every number here is one concurrent request, which is the
  acceptance configuration and not a benchmark. Measuring what PP is actually
  *for* needs concurrency, and the decode figures above should not be read as
  a comparison of the two topologies' capacity.
- **The untranslated replica-group gap is still open**, and the first attempt
  at closing it did nothing. Under PP=4 x TP=4 the runtime logs, at NEFF load,

      ENC:enc_parse_replica_groups ... replica groups have device_id 4 that is
      out of range (g_comm->ctx_device_id:0)

  192 lines per host: one per rank 4..15, four times, on each of the four
  devices. A replica group naming all sixteen global ranks is baked into the
  NEFF; the runtime keeps the four in range and discards the rest. Generation
  is unaffected, which is the problem -- the symptom is a log line, and it
  cannot appear at PP=1, where every global rank id is already in range.

  The first fix widened `COLLECTIVE_OPS` in `CollectiveReplicaGroupsPass` from
  five ops to sixteen and reported success. Clearing the compile caches on all
  four hosts and recompiling produced a byte-identical warning count. The pass
  writes `node.meta["replica_groups"]`, and that metadata is read in exactly
  two places: a debug header in `fxgraph.txt`, and the compile-cache hash key.
  **Nothing lowers from it.** What reaches the HLO comes from
  `vllm_neuron/overrides/xla_collectives.py`, which already renumbers into
  stage-local space -- and would raise on a cross-stage group, which it never
  did. So the sixteen-wide group does not come from a `_c10d_functional` node
  at all, and neither the op-coverage theory nor the mistranslation theory
  survives contact with the evidence.

  Three checks now stand, at increasing distance from guesswork:

  1. the FX pass audits against the *registered* stage-local lowerings
     (`STAGE_LOCAL_XLA_OVERRIDES`) rather than its own metadata;
  2. `xla_collectives` asserts at import that its registrations match that
     declaration, so the two cannot drift;
  3. `assert_stage_local_replica_groups` reads the emitted HLO -- the artifact
     the compiler actually consumes -- and refuses any replica group naming a
     rank the stage does not have.

  Under a pipeline these refuse rather than warn: a warning is the channel
  that let this go unnoticed.

  **All three are now clean, and the warnings are unchanged.** A cold rebuild
  on four hosts (caches cleared everywhere, 14m08s) came up healthy, generated
  correctly, and logged the same 192 lines. The FX audit named no uncovered op;
  the HLO audit named no escaping replica group. The HLO audit was then checked
  against a real `HloModuleProto` to prove its silence is a result rather than
  an attribute name that never matches — it does flag a sixteen-wide group when
  one is present (`test_the_checker_reads_the_real_proto`).

  So the emitted HLO carries only stage-local replica groups, and the NEFF the
  runtime loads declares device ids up to 15. **The renumbering is lost at or
  below `neuronx-cc`, not in anything this repository emits.** That is where
  the remaining work is, and it is a toolchain question rather than a code
  change here.

  One caveat worth stating rather than glossing: the HLO audit reads
  instruction-level `replica_groups`. A group carried inside a custom-call
  backend config — how a NKI kernel would express one — would not be seen by
  it. Ruling that out needs a dump of a real model HLO, which the compile
  workdir does not retain.

  What is *not* in question: the 192 warnings are real, they are specific to
  multi-host PP, and generation is unaffected because the runtime keeps the
  four in-range ids and discards the rest.
- Vision, MTP and long-context expansion remain out of scope, as the plan
  states.
