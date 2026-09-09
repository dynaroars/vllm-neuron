# Qwen3.5 MTP on device: how far it gets, and what stops it

What happened when the MTP implementation on `feat/qwen3-5-cached-prefill-mtp`
was first taken to hardware, on the `trn2.3xlarge` (one Trainium2 device, 4
cores, 96 GB) described in `AGENTS.md`. Written because two of the four
failures below are indistinguishable from something else at a glance, and one
of them is another tenant's fault rather than the code's.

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

| Stage | TP=1 | TP=4 |
| --- | --- | --- |
| Config validation, capability dispatch | ok | ok |
| Target loads, `set_return_target_hidden_states` fires | ok | ok (all 4 ranks) |
| MTP draft loads, compiles, KV layer `layers.24.self_attn` | ok | ok (all 4 ranks) |
| KV cache pool, 4 groups, draft group separate | ok | ok |
| **Prefill** graph extraction (target **and** draft) | ok | ok (all 4 ranks) |
| **Decode** graph extraction, KV pool unbounded | fails (NRT exec) | fails (NCC_EOOM002) |
| Decode graph extraction, `--num-gpu-blocks-override 16` | see below | see below |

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

### What was wrongly suspected

Recorded because these were plausible, investigated, and wrong -- and the next
person will suspect the same things.

- **The target's multi-token GatedDeltaNet recurrence.** The leading suspect
  for some time, on the reasoning that ordinary decode is one token and gives
  the delta rule a single iteration while the speculative shape unrolls it
  over `1+K`. It is not the cause. The in-place `core_out[:, :, t] = ...`
  write in that loop was nonetheless replaced by a stack of per-step outputs,
  which is the better formulation regardless: one `select_scatter` per step,
  invisible at `seq_len == 1` and several once a speculative step verifies
  candidates.
- **The extra hidden-states output.** `set_return_target_hidden_states` adds
  one explicit graph output, and given failure 3 above that was a reasonable
  suspicion. The prefill graph carries the same extra output and extracts
  fine.
- **The draft's unrolled propose loop.** Never reached:
  `Capturing EAGLE3 decode graphs` appears **zero** times against its prefill
  counterpart twice, so nothing MTP-specific about decode had been compiled
  when the failure happened.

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
