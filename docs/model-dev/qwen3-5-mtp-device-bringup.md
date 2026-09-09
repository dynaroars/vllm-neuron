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

**Not yet serving.** The MTP-versus-no-MTP benchmark asked for at TP=4/PP=1
has not been produced, because the decode graph does not extract. Everything
before that point works, at both TP=1 and TP=4:

| Stage | TP=1 | TP=4 |
| --- | --- | --- |
| Config validation, capability dispatch | ok | ok |
| Target loads, `set_return_target_hidden_states` fires | ok | ok (all 4 ranks) |
| MTP draft loads, compiles, KV layer `layers.24.self_attn` | ok | ok (all 4 ranks) |
| KV cache pool, 4 groups, draft group separate | ok | ok |
| **Prefill** graph extraction (target **and** draft) | ok | -- |
| **Decode** graph extraction | **fails** | -- |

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

### 4. Decode graph extraction fails -- the open blocker

With the capture disabled, extraction gets *much* further:

```
Extracting graphs for 1 prefill buckets: [(2048, 0)]
  Capturing prefill graphs for: bucket_size=2048, kv_segment_size=0
  Capturing EAGLE3 prefill graphs for bucket size: 2048     <- the draft
  Successfully extracted graph for prefill bucket 2048
Capturing decode graphs for batch size: 1
  ... 6 minutes ...
Failed to extract graph for decode (batch=1, seq=2048):
    NRT Execution error occurred on Neuron for operation=Qwen3.5-0.8B
RuntimeError: Model graph extraction failed for decode (batch=1, seq=2048)
```

Note three things about this.

It is an **execution** error, not a compile error: the NEFF was built and
failed when extraction ran it once. It is the **decode** graph only -- the
prefill graph for both target and draft extracted successfully. And the
`seq=2048` in the message is the worker's error formatting, not the decode
shape; a decode step here carries `1 + K` tokens per request.

"Capturing EAGLE3 prefill graphs" is also just a stale log string on the
shared drafter path; it was the MTP draft that extracted.

Suspects, in the order worth eliminating:

1. **the draft's unrolled recurrent loop.** At `K=1` the loop runs
   `range(K-1) == 0` times, so `compute_slot_mapping` and the per-step
   metadata never enter the graph at all. If `K=1` extracts and `K=2` does
   not, this is it. Cheapest bisect by a wide margin.
2. **the target's decode graph at `1+K` tokens.** Non-speculative decode is
   one token per request; the speculative shape is new, and
   `forward_decode` reshapes `[tokens] -> [batch, steps]` and masks by
   absolute position over the gathered cache.
3. **the draft's own cache addressing.** Its KV group is unified with the
   target's full-attention group, so its `block_size` is the group's (288 at
   TP=4, 576 at TP=1) rather than the 32 its spec requested.

## Reproducing

```
# Shapes only, no device, no compile:
PATH=/home/ubuntu/.venv-torch-neuronx-dev/bin:$PATH \
  python tools/qwen3_5/check_mtp_tp4_shapes.py --tp 4

# Real weights, no device:
PATH=/home/ubuntu/.venv-torch-neuronx-dev/bin:$PATH \
  python tools/qwen3_5/run_mtp_checkpoint_gate.py \
    --checkpoint /mnt/s3/fs2/weights/Qwen3.5-0.8B

# Serve (K=0 is the no-MTP comparison run):
./tools/qwen3_5/serve_mtp_tp4.sh 8300 2

# Both runs plus the comparison, once serving works:
./tools/qwen3_5/run_mtp_benchmark.sh 2
```

`run_mtp_benchmark.sh` records cold-start seconds per configuration and
`compare_mtp_runs.py` exits non-zero if the greedy token streams differ, which
is the acceptance criterion: MTP is a throughput optimization, so under greedy
sampling any output difference is a bug.
