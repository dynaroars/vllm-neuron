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
- Native collective validation and recovery results are recorded below.
- Vision, MTP and long-context expansion remain out of scope, as the plan
  states.

## Native collective correction (2026-09-07)

The conclusion at `a543d04` that the defect originated at or below
`neuronx-cc` was incorrect. Serving selects `torch.compile(backend="neuron")`.
The repository's `compile/capture_backend.py` and XLA overrides are a separate,
retired serving path. Their silent audits did not check the running server's
compiler inputs; testing an `HloModuleProto` did not establish otherwise.

A retained **Native StableHLO bytecode** input, parsed with `torch_mlir.ir`,
contains ordinary `stablehlo.reduce_scatter` and `stablehlo.all_gather` replica
groups `[[0,1,2,3],[4,5,6,7],[8,9,10,11],[12,13,14,15]]`. The new Native audit
rejects that real input. These are four stage groups, not evidence of a single
sixteen-participant reduction. Neither warning counts nor plausible output
establish the exact semantics of the runtime's handling of invalid IDs.

`vllm_neuron/native_pipeline.py` now installs adapters **before** constructing
Neuron process groups:

- Native `CollectiveLegalization` resolves each actual c10d group strictly and
  translates its members into stage-local IDs. It cannot fall back to WORLD.
  Cross-stage groups are rejected, not clipped.
- The Native eager C++ backend receives local rank lists and a TP-sized world.
  The surrounding c10d and Gloo process groups retain their global identities.
- The actual `torch_neuronx._C.compile_graph` submission boundary parses the
  StableHLO bytecode, checks explicit replica groups, and retains exact inputs
  and JSON audit records. An embedded custom-call configuration explicitly
  naming replica groups is refused; opaque custom-call attributes are retained
  for inspection rather than claimed to be covered by the instruction check.
- HLO cache directories have a versioned per-stage namespace, excluding artifacts
  produced before the Native translation fix.

These are compatibility adapters for the installed TorchNeuron Native build,
not changes to `neuronx-cc`. Tests exercise the installed Native legalization
pass, the actual patched submission entry point, rejection before C++ submission,
and the eager backend's rank arguments. The repository's older XLA checks may
still be useful for that code path, but are not serving acceptance evidence.

The streaming latency check also now requires integer IDs in every token event.
It rejects missing IDs and batched-token events, timestamps tokens even when
text is empty, and ignores usage/finish-only events. Equal aggregate token and
chunk counts are no longer used as proof of one token per event.

### Measured acceptance of the Native correction

The corrected server is running on port **8500**, PP=4 x TP=4, with the same
FP8 coverage and 2048-token, batch-one configuration described above. Stages
0..3 run on 10.0.7.18, 10.0.9.198, 10.0.10.222, and 10.0.2.18. No SDK source
changes were needed; each host uses `/home/ubuntu/.venv-torch-neuronx-dev`
(torch 2.13.0+cpu, torch-neuronx 2.13.3.0.0+unknown.dev, neuronx-cc
2.27.5334.0+f702b353, vLLM 0.24.0).

| Check | Result |
| --- | --- |
| Native audit executed on real model submissions | 32 records: prefill and decode on all 16 ranks |
| Prefill collective count per rank, by stage | 65, 64, 64, 66; all IDs in 0..3 |
| Decode collective count per rank, by stage | 33, 32, 32, 33; all IDs in 0..3 |
| Out-of-range replica warnings after warmup and generation | **0 on every host**, including the subsequent restart |
| Four prompts, 16 greedy integer token IDs each | Exact before/after-fix match, repeated after restart |
| Long prompt | 2000 input tokens + 32 generated tokens; identical IDs after restart |
| Streaming latency | 1394 ms TTFT, 249.7 ms/token; exactly one integer ID in each of 32 events |
| Peer failure during generation | Stage-2 worker killed; structured stream error in 0.44 s and health HTTP 503 |
| Full-cluster warm restart | HTTP 200 after 231 s; short- and long-prompt equality and latency checks pass |
| Unit tests | 757 passed, 6 skipped |
| Selected Qwen/pipeline CPU integration tests | 219 passed, 32 skipped |

The before/after comparison here uses the previous **four-host** deployment as
its baseline; it does not retroactively replace the earlier PP=1 comparison.
The failure test demonstrates prompt failure propagation followed by an
explicit cluster restart, not automatic recovery of an in-flight request.

Artifacts are retained at `/mnt/s3/fs2/data/qwen38-native-fix/`:

- `audits_node*/` contains exact Native bytecode and JSON audit records;
  `rejected_global_groups.mlirbc` retains the real negative example.
- `cold3_cluster.json`, `cold3_equality.log`, `cold3_latency.log`, and
  `cold3_long.json` record successful validation before failure injection.
- `peer_failure.json`, `warm_*`, and the per-node logs record recovery and the
  final serving process IDs.
- `implementation.patch`, `source.sha256`, and `unit-tests.log` retain the
  implementation and CPU validation evidence.

The successful rebuild reached HTTP 200 in 861 seconds. This is a startup
measurement, **not a fully cold SDK benchmark**: the new local cache root
`/tmp/qwen38-native-fix-v1` retained HLO/NKI work from startup retries. The first
retry fixed a custom-call attribute-reader error in the new audit; the second
cleared followers still holding cores after that failed startup. Previous
cache roots were preserved. The final warm restart used the same configuration
and cache root.

The Native adapters use private toolchain entry points. On SDK upgrades, rerun
the installed-pass and submission-hook tests and verify fresh audit records
from the actual serving path; a silent checker on an unused path is not
acceptance evidence.
