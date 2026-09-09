# Qwen3.5 MTP on device: how far it gets, and what stops it

What happened when the MTP implementation on `feat/qwen3-5-cached-prefill-mtp`
was first taken to hardware, on the `trn2.3xlarge` (one Trainium2 device, 4
cores, 96 GB) described in `AGENTS.md`. Written because several of the
failures below are indistinguishable from something else at a glance, and one
of them is another tenant's fault rather than the code's.

**Scope: TP=4, PP=1.** That is the topology this work targets and the only one
these findings apply to. TP=1 was used for two early bisects and turned out to
be actively misleading -- it has a failure mode of its own that TP=4 does not
(no process group, so a draft sampling path that needs one degrades), and a
conclusion drawn there sent this investigation down a wrong branch. TP=8 is
unreachable on this host regardless: one device, four cores.

The component evidence this rests on is elsewhere:
`tools/qwen3_5/run_mtp_checkpoint_gate.py` (real 0.8B and 27B FP8 checkpoints,
CPU), `test_qwen3_5_mtp_parity.py` (numerical parity against HF primitives
composed in upstream's order) and `test_qwen3_5_spec_state_commit.py`
(verify-then-commit equals ordinary decoding). None of that is in question
here; what is in question is the compiled graph.

## Status

The blocker turned out to be the serve configuration rather than the model:
the KV pool was left to size itself from free HBM, and this model's attention
reads every block its table can address, so the decode graph inherited the
whole oversized pool as graph I/O. Details in failure 4.

| Stage (TP=4, PP=1) | Status |
| --- | --- |
| Config validation, capability dispatch | ok |
| Target loads, `set_return_target_hidden_states` fires | ok, all 4 ranks |
| MTP draft loads, compiles, KV layer `layers.24.self_attn` | ok, all 4 ranks |
| KV cache pool, 4 groups, draft group separate | ok |
| Recurrent-state scratch allocated (1 row x K+1) | ok, all 4 ranks |
| **Prefill** graph extraction (target **and** draft) | ok, all 4 ranks |
| **Decode** graph extraction, KV pool unbounded | fails, `NCC_EOOM002` |
| **Decode** graph extraction, pool bounded | fails, draft tracing |
| Draft tracing, logits gathered | ok, all 4 ranks |
| Draft graph **lowering** (`hlo2penguin`) | **fails**, `NCC_EMOD023` |

So the draft model, the proposer, the capability seam, the hidden-state
contract and the separate draft KV cache all reach the device intact. The
failure is downstream of all of it.

## Check TP before you spend a compile

`tools/qwen3_5/check_mtp_tp4_shapes.py` answers whether a topology can work
without starting a serve. Both ways TP=4 can fail for this family are
resolvable on paper: an indivisible head count, and a fused QKV width the
kernel refuses. Both checkpoints pass at TP=4 --

- 0.8B: 8 heads / 4 = 2 per rank, fused QKV **1536** in one call;
- 27B: 24 heads / 4 = 6 per rank, fused QKV **3584** split into two 1792-wide
  calls, which is the split that exists because 3584 exceeded SBUF and 3072
  *compiled and returned garbage* (see the known-issues entry).

`mtp.fc` shards its output over TP and `hidden_size` divides 4 in both; the
vocabulary divides 4 as well.

## The four failures, in the order they were hit

### 1. Cores held by another tenant -- not a driver fault

```
NRT:nrt_allocate_neuron_cores  Logical Neuron Core(s) not available -
    Requested:lnc0-lnc0 Available:0 Logical Core size:2 (cores busy, ret=-16)
RuntimeError: Failed to initialize Neuron Runtime: status code 1
```

This host has **one** device. A TP=4 serve needs all four cores, so any other
process holding one is fatal, and the message reads like a broken runtime
rather than contention. Here the other process was a different agent's
profiling job (identifiable in `/var/log/kern.log` by its own environment --
`NEURON_COMPILE_CACHE_URL=/tmp/qwen38-layer-probe-cache`), and the contention
went both ways: once the serve held the cores, *its* `nrt_init` started
failing the same way.

`/var/log/kern.log` is where to look, because the NRT infodump goes to the
kernel log and includes the failing process's environment -- which is how you
tell whose failure you are reading. `tools/qwen3_5/run_mtp_benchmark.sh` waits
for `/dev/neuron*` to be free before each serve, reading ownership from
`/proc` rather than matching a process name.

### 2. Meta-tensor copy in the draft loader

```
NotImplementedError: Cannot copy out of meta tensor; no data!
```

The proposer builds the draft under `torch.device("meta")` so the graph can be
traced before weights exist, and `load_state_dict` was copying into
parameters that have shapes and dtypes but no storage. It has to **assign**.

The instructive part is that the checkpoint gate was green throughout: it
built the model on CPU, where parameters have storage and a copy works. A gate
that cannot reproduce the construction the proposer uses cannot catch this, so
it now builds on meta and asserts nothing is left on meta afterwards.

### 3. Capture as graph outputs -- silent worker death

The worker died with **no Python traceback** immediately after the KV cache
pool was allocated, which is where graph extraction begins, at TP=1 and TP=4
alike. Disabling the capture
(`VLLM_NEURON_UNSAFE_DISABLE_SPEC_STATE_CAPTURE=1`, which exists for exactly
this bisect and makes speculation *incorrect* rather than slower) got past it.

The aliasing analysis says why. A captured prefill graph reports:

```
Mutated inputs: [7, 8, 26, 27, ... 363, 364]   (48 of them)
Explicit outputs: 2
```

Every piece of state this model persists is a **mutated input** -- the KV and
state caches are bound as plain attributes and written with `index_copy_`.
Returning the per-prefix states from the forward instead made them extra
*explicit outputs*, and the Native backend's alias-output rewrite did not
survive it.

The fix is the one the plan asked for in the first place: bounded scratch.
The states are copied into buffers bound after the state caches, on their
device and dtype, sized by the padded batch and `K+1`. A buffer mutation is
the same kind of thing as the state-cache write beside it, so the graph's
output signature does not change. Two consequences: the capture can no longer
be enabled at load time (the scratch must exist before tracing, and follows
caches not yet bound then, so it moves to `initialize_kv_cache`), and it is no
longer "consumed once" -- the runner commits once per step instead, and a
duplicate commit re-selects the same prefix and is a no-op.

### 4. Decode graph extraction -- an oversized KV pool, not the model

With the capture fixed, extraction gets much further:

```
Extracting graphs for 1 prefill buckets: [(2048, 0)]
  Capturing prefill graphs for: bucket_size=2048, kv_segment_size=0
  Capturing EAGLE3 prefill graphs for bucket size: 2048     <- the draft
  Successfully extracted graph for prefill bucket 2048       <- all 4 ranks
Capturing decode graphs for batch size: 1
  ... 6 minutes ...
Failed to extract graph for decode (batch=1, seq=2048)
```

and at TP=4 the compiler says exactly why:

```
[ERROR] [NCC_EOOM002] Maximum peak HBM usage of 47.87GB exceeds HBM limit of
24.00GB for Trn2. This consists of 192.00KB model constants, 30.58GB I/O
tensors, 32.56GB internal (scratchpad) tensors, ...
```

**30.58 GB of I/O tensors for a 0.8B model.** The cause is the KV pool, and
the chain is short:

- the serve did not pass `--num-gpu-blocks-override`, so vLLM sized the pool
  from free HBM and allocated **2246 blocks**, reporting
  `Maximum concurrency for 2,048 tokens per request: 204.18x` while
  `max_num_seqs` is **1**;
- the block table's column count follows the pool;
- `Qwen3_5Attention._gather_cache` **deliberately reads every block the table
  can address** rather than `cached_seq_len` blocks, because a
  data-dependent length would be a Dynamo blocker -- validity is applied as a
  mask, never as a slice;
- so an oversized pool becomes an oversized decode graph, directly.

`serve_27b_fp8_tp4.sh` already carries this override, with a comment saying
free-HBM sizing reserved "over four times what this configuration can reach";
`serve_mtp_tp4.sh` simply failed to carry it over. The block count is *not*
`max_num_seqs x max_model_len / block_size`: this model is hybrid, vLLM
unifies its pages into four groups and pads the full-attention block size to
match the Mamba page bytes, giving per-group block sizes
`[2048, 2048, 2048, 288]` at TP=4 and 8 full-attention blocks per request.

**Two lessons worth separating.** The one that generalizes is that the
`_gather_cache`-reads-everything design -- correct, and necessary for
traceability -- makes the KV pool size a *compile-time* cost rather than only
a memory-footprint cost. That is why the same omission is fatal here and
merely wasteful elsewhere.

The other is about diagnosis. TP=1 reported this as an **NRT execution error**
and TP=4 as a **compilation error** with the budget attached. Same root cause,
and only one of the two messages says anything useful -- so when a graph fails
to extract at one topology, it is worth re-running at another before believing
the error class.

### 5. The draft's distributed argmax does not trace at a batch of one

With the pool bounded, the failure moved from compilation to **tracing**:

```
Dynamo failed to run FX node with fake tensors:
  _maybe_view_chunk_cat(FakeTensor(size=(4, 1)), 4, -1)
  RuntimeError: shape '[1, 4, 4, 1]' is invalid for input of size 4
```

from `Sampler` -> `sample(all_greedy=True)` -> `distributed_argmax`, whose
gather is `all_gather_tensor(local_value, gather_dim=-1)`. With one request
the tensor being gathered is `[1, 1]` and torch's own helper miscomputes the
view. `nn/cpl.py` already carries an `allow_in_graph` workaround for that
helper being dynamo-skipped, so this is a known-fragile spot rather than a
surprise; the batch-of-one shape is simply past what the workaround covers.

Fixed by removing the collective: the draft's head gathers the vocabulary
(`gather_output=True`) and the greedy pick is a local `torch.argmax`. One
all-gather of `[bs, vocab]` -- about 1 MB at bs=1 -- against the two the
distributed argmax runs, and one code path with no dependence on a process
group.

### What was wrongly suspected, and one thing I got wrong twice

Recorded because each was plausible, and because two of them cost real runs.

- **`@AwsNeuronArgMax` as the unsupported op behind `NCC_EMOD023`.** It was
  the only custom call present in the draft's module and absent from the three
  target modules that compiled in the same run, which looked conclusive. It
  cannot be the cause: `distributed_argmax` *finishes* with `torch.argmax`, so
  the op lowers or `Sampler` could never work anywhere. The circumstantial
  evidence was strong and wrong, and the target modules were a bad control --
  in this configuration the target does not sample on device at all, so it was
  never going to contain the op.
- **That the draft therefore needed TP>1 to sample.** A startup guard was
  added asserting exactly that, and then removed along with the code path it
  guarded. It followed from the previous mistake.
- **The target's multi-token GatedDeltaNet recurrence.** The leading suspect
  for some time: ordinary decode gives the delta rule one iteration and the
  speculative shape unrolls it over `1+K`. Not the cause. The in-place
  `core_out[:, :, t] = ...` write in that loop was replaced by a stack of
  per-step outputs anyway, which is the better formulation: one
  `select_scatter` per step, invisible at `seq_len == 1`.
- **The extra hidden-states output.** `set_return_target_hidden_states` adds
  one explicit graph output, which after failure 3 was a reasonable
  suspicion. The prefill graph carries the same output and extracts fine.

The general lesson is about controls. Three of these came from comparing the
draft's graph against the target's, and the target is a poor control for
anything the draft does that the target does not do at all.

### 6. The draft's base graph does not lower -- the open blocker

With everything above fixed, at TP=4/PP=1 the draft loads, traces, and has its
prefill *and* decode graphs captured on all four ranks. What fails is the
lowering of the draft's own graph:

```
Failed to warmup for prefill bucket 2048: Compilation error for
    operation=mtp_draft
  [NCC_EMOD023] The StableHLO module could not be converted to HLO.
      Not all StableHLO ops are supported in HLO.
```

Four facts bound it.

**It is the draft's graph, not the target's.** `operation=mtp_draft` is the
`model_name` the MTP proposer sets. Every target graph in the same run
converts.

**It is not the propose loop.** `K=1` fails identically to `K=2`, and at `K=1`
the loop runs `range(K-1) == 0` times, so the unrolled recurrent steps,
`compute_slot_mapping` and the per-step metadata are absent from the graph.
The failure is in the *base* predictor pass.

**It is not any single op that can be named by comparison.**
`probe_lowering_failure.sh` re-runs the lowering pass on the preserved
modules in about a second each and reports **4 failing and 3 converting
partitions of the same graph**. Both sets contain `@AwsNeuronArgMax` and
`@AwsNeuronCustomNativeKernel`, so neither can be the cause, and the op *sets*
of the failing and converting partitions are otherwise identical.

**The compiler will not localize it.** `NCC_EMOD023` says only "not all
StableHLO ops are supported"; the driver classifies it as
`An Internal Compiler Error has occurred`, and re-running `hlo2penguin` by hand
with `--verbose=info --logfile-verbose=debug` adds nothing.

So this is where it stands: a lowering gap that reproduces in one second on a
preserved module, with converting siblings to diff against, and no op-level
message from the tool. The next step is either bisecting inside the 27 KB
binary MLIR partitions (they are bytecode, not text) or handing the preserved
modules to whoever owns `neuronx-cc`, which the probe script exists to make
easy.

## Reproducing

```
# Shapes only, no device, no compile:
PATH=/home/ubuntu/.venv-torch-neuronx-dev/bin:$PATH \
  python tools/qwen3_5/check_mtp_tp4_shapes.py --tp 4

# Real weights, no device:
PATH=/home/ubuntu/.venv-torch-neuronx-dev/bin:$PATH \
  python tools/qwen3_5/run_mtp_checkpoint_gate.py \
    --checkpoint /mnt/s3/fs2/weights/Qwen3.5-0.8B

# Serve (K=0 is the no-MTP comparison run). BLOCKS bounds the KV pool and
# therefore the decode graph; do not drop it.
BLOCKS=16 ./tools/qwen3_5/serve_mtp_tp4.sh 8300 2

# Both runs plus the comparison, once serving works:
./tools/qwen3_5/run_mtp_benchmark.sh 2
```

`run_mtp_benchmark.sh` records cold-start seconds per configuration and
`compare_mtp_runs.py` exits non-zero if the greedy token streams differ, which
is the acceptance criterion: MTP is a throughput optimization, so under greedy
sampling any output difference is a bug.

To work the open blocker:

```
# Preserve the modules, then find the failing partition in ~1s each:
KEEP_ARTIFACTS=1 TORCH_NEURONX_DEBUG_DIR=/tmp/mtp-art \
  ./tools/qwen3_5/serve_mtp_tp4.sh 8300 2
./tools/qwen3_5/probe_lowering_failure.sh /tmp/mtp-art
```
