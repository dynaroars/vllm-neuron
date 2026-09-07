# Pipeline parallelism for GPT-OSS BF16

## What it is for

Pipeline parallelism exists to serve a model that does not fit. It assigns a
contiguous run of decoder layers to each stage, keeps tensor parallelism inside
the stage, and moves the activations between stages over ordinary TCP. Two hosts
with no fast interconnect between them can therefore hold one model.

It is a **capacity** feature, not a throughput one. One scheduled batch traverses
the pipeline at a time: stage *k+1* is idle while stage *k* runs. Nothing here
makes a model that already fits go faster, and the design deliberately does not
claim otherwise. Overlapping batches across stages is future work.

Supported today: **GPT-OSS in BF16**, `pipeline_parallel_size > 1`, tensor
parallelism within each stage, on one host or several. Everything else that
would interact with a stage boundary is refused at startup with the flag to
change — see [Configuration](#configuration).

## The shape of a pipeline

```
                host A                                   host B
  ┌──────────────────────────────┐        ┌──────────────────────────────┐
  │ stage 0          stage 1     │        │ stage 2          stage 3     │
  │ ranks 0..T-1     ranks T..   │        │ ranks 2T..       ranks 3T..  │
  │                              │        │                              │
  │ embed_tokens                 │        │                              │
  │ layers[0:k0]  →  layers[..]  │  TCP   │ layers[..]   →   layers[..]  │
  │                              │ ─────► │                    norm      │
  │                              │        │                    lm_head   │
  │                              │        │                    sampler   │
  └──────────────────────────────┘        └──────────────────────────────┘
     Neuron collectives stay             Neuron collectives stay
     inside each stage                   inside each stage
```

Ranks are laid out **stage-major**, matching vLLM's own reshape of the world
into `[..., PP, TP]`:

```
global_rank = pp_rank * tensor_parallel_size + tp_rank
```

so stage *k* owns the contiguous rank window `[k·TP, (k+1)·TP)`. Rank *t* of
stage *k* sends only to rank *t* of stage *k+1* — matching tensor-parallel
positions — which is what lets the activation shard cross untouched.

Stage 0 owns the token embedding. The last stage owns the final normalization,
the LM head and the sampler. Everything in between owns nothing but its decoder
layers.

## The four things a stage must agree on

A stage is correct only if these agree with each other and with the whole model:

| | keyed by |
|---|---|
| the parameters it instantiates | global decoder-layer ID |
| the checkpoint tensors its loader reads | global decoder-layer ID |
| the KV caches it asks vLLM to allocate | global decoder-layer ID |
| the attention-metadata keys its forward looks up | global decoder-layer ID |

**Global IDs everywhere** is the invariant. `self.layers` is an `nn.ModuleDict`
keyed by the global index rather than an `nn.ModuleList`, so stage 1's second
layer is named `layers.13`, not `layers.1`. At PP=1 the keys are `"0"`…`"N-1"`
and the parameter names are byte-identical to the `ModuleList` they replace —
which is why single-stage models, checkpoints and compile-cache entries are
untouched.

Two consequences worth stating explicitly:

* **Sliding-window parity follows the global index.** GPT-OSS slides the
  attention window on even-indexed layers. A stage that renumbered from its own
  zero would flip every window whenever its run started on an odd layer — a
  wrong answer that still produces plausible text. A stage that owns a single
  odd layer has no sliding-window layer at all, and the mask precompute returns
  `None` for the one it does not need rather than reaching for a `layers.0` that
  is not in its metadata.
* **A stage reads only its own share of the checkpoint.**
  `load_sharded_pipelined` walks `model.named_parameters()`, so restricting the
  HF-name mapping to owned layer IDs is what makes a stage pull its slice off
  disk and nothing more. Strict validation of *required local* weights is
  unaffected: every local parameter still has to find its key.

## The layer partition

By default the layers are split as evenly as possible with the remainder given
to the **earlier** stages:

```
partition_layers(36, 8) -> [5, 5, 5, 5, 4, 4, 4, 4]
```

Front-loading is deliberate. Stage 0 additionally carries the token embedding
and the last stage carries the LM head; of those the LM head is the larger, so
giving the remainder to the front keeps the two ends closer in footprint than
the reverse would.

Override it with `neuron_config.pipeline_layer_counts`: one positive count per
stage, summing to the model's decoder-layer count. Empty stages are refused —
a stage with no layers would forward its input unchanged and waste a host. The
partition is resolved at startup against the model's real layer count, so a bad
list fails in the launcher, not inside a worker subprocess.

## Activation transport

Only two things cross a stage boundary: the decoder hidden states, and the
control messages vLLM's executor already exchanges. Neither goes device to
device.

* The sending rank materializes its activation on the host, which forces the
  Neuron execution that produced it to complete.
* It ships it through a Gloo process group over TCP — one group per *pipeline
  column* (all stages at one TP position), created with a bounded timeout.
* The receiving rank copies it back to its own Neuron device.

**Layout is preserved end to end.** The shard is sent exactly as the model
produced it: sequence-sharded `[T/TP, H]` during prefill, replicated `[T, H]`
during decode. Neither side reshapes, so the receiving stage's first decoder
layer sees precisely what the sending stage's last decoder layer produced.
GPT-OSS closes its residual connections inside each layer, so this one tensor is
the whole boundary state — no separate residual accompanies it.

Every transfer is preceded by a fixed-width header carrying a magic word, the
step identity, and the tensor's dtype and shape. The receiver checks all of it
against the graph it was about to run. Without that check a desynchronized
pipeline would read the right number of bytes from the wrong step and run a
forward pass on stale activations — producing text, and the wrong text.

The transport lives **outside** the compiled forward. Each stage's graph stays a
plain tensor-in/tensor-out function with no collective at its edge, which is
what lets a stage compile and warm up on its own.

### Timeouts are the liveness mechanism

A worker that raises does not die: `MultiprocExecutor`'s busy loop logs the
exception and keeps looping, and only the output rank's reply is ever read. So a
failed upstream stage would leave the downstream stage blocked in `recv` forever
and the engine waiting on a reply that never comes. The Gloo group's bounded
timeout is what converts that into an error on the output rank, which then
propagates through the executor's normal failure path.

## Sampled tokens flow back through the scheduler

Only the last stage projects logits and samples. The earlier stages still need
to know what was sampled, to build the next decode step's input.

They learn it from the **scheduler**, not from a broadcast. Upstream vLLM
populates `SchedulerOutput.new_token_ids` for cached requests exactly when
pipeline parallelism is on and scheduling is synchronous
(`vllm/v1/core/sched/scheduler.py`), and the Neuron runner's `_update_states`
already consumes it on non-last ranks. Adding a per-step collective to
redistribute information the scheduler is already handing every worker would
cost a round trip and buy nothing.

That is why **asynchronous scheduling is disabled** under PP: with async on,
`new_token_ids` is never populated and the earlier stages would build their next
decode input from stale token IDs. A default-enabled async setting is corrected
with a log line; an explicitly requested one is refused.

## Stage-local numbering

Everything the Neuron runtime is told about parallelism is stage-local. A stage
running TP=2 owns a two-participant communicator numbered 0 and 1, whatever
window of global ranks it occupies. Torch's world is global: `dist.get_rank()`
on stage 1 of that pipeline returns 2, and a process group's ranks come back as
`[2, 3]`.

`vllm_neuron/compile/stage_local.py` is the single place that translation
happens, so tracing, collective lowering and executable loading cannot drift
apart on it:

* **executable device ID and count** — `stage_local_device_identity()` gives
  `(tp_rank, TP)` rather than `(global_rank, world_size)`;
* **collective replica groups** — `stage_local_ranks()` renumbers a group into
  its stage, and *refuses* a group that spans stages, because that would be a
  Neuron collective with no transport rather than something to renumber into
  range;
* **artifact namespacing** — `stage_artifact_namespace()`, see below.

All three are the identity at PP=1.

### Bootstrap

Each stage forms its own Neuron communicator, so each needs its own CCOM
bootstrap endpoint. The rendezvous happens inside the stage's own TP group,
rooted at that stage's first rank, on an endpoint derived from the stage's own
host address and core window. `MASTER_ADDR` is deliberately not used: that is
the *engine's* head node, and for a stage living on the second host it would
point the bootstrap at a machine none of the stage's ranks runs on.

### The world group is CPU-only

Naming `neuron` in a process group's backend spec is not a declaration of
intent, it is work done immediately: `init_process_group` routes it to
`torch_neuronx.distributed.backend._create_neuron_process_group`, which runs
`_neuron_runtime_setup` over that group — setting `NEURON_RT_ROOT_COMM_ID`,
pinning NUMA, establishing the process's device numbering, and running an
`_nrt_barrier` across every rank of the group.

Left alone, that group is the **world**, which under PP spans hosts. The
barrier then needs libfabric/OFI RDMA over EFA, which is exactly what this
design bypasses — so it fails, either dialing a root address no other host can
reach or dying in `Failed to execute the device barrier` when pointed at one it
can. So under PP the world and pipeline groups are built with the CPU backend
alone, and the stage's own tensor-parallel group carries `neuron` instead.

`torch_neuronx` guards that setup to run once, on the first neuron group it
sees, so this makes the setup **stage-local**: `rank` and `size` become the
stage's, not the world's. Device indices follow, which is why the worker asks
`_neuron_device_index()` rather than using its local rank — the first rank of
every stage is device 0 on its own host, whichever stage it is.

At `pipeline_parallel_size == 1` none of this applies and the world group
carries `neuron` exactly as before.

### EFA is bypassed

Cross-host pipeline traffic is TCP only. Neuron collectives never leave a stage,
and the NIXL/libfabric transfer paths are refused in configuration validation.
EFA discovery would still probe `/sys/class/infiniband`, pin CPU affinity to an
EFA NUMA node nothing on this path uses, and fail outright on hosts with no EFA
device — so under PP both EFA discovery and EFA-based affinity are skipped.

## Compilation

Each stage compiles independently, for the existing prefill and decode buckets.
Non-first stages are given a **synthetic** hidden-state input during warmup: a
stage that waited for real upstream activations could not compile until the
whole pipeline was already running, and the upstream stage is itself still
warming up. Nothing crosses the wire during warmup.

Two stages of one pipeline can be shape-identical — same layer count, same TP,
same buckets — and would otherwise trace to the same graph, land on the same
compile-cache key, and write captures into the same directory. Two things keep
them apart:

* the compile-cache key gains a `pipeline:<signature>` component naming the
  stage, its global layer interval, its TP degree and the whole partition;
* per-rank capture directories gain the same fragment, because every worker of
  a pipeline shares one `NEURON_VISIBLE_DEVICES` window and `get_server_prefix()`
  alone cannot tell stage 0 rank 0 from stage 1 rank 0.

Both are empty at PP=1, leaving existing cache entries and capture paths exactly
as they were.

The checkpoint page-cache readiness store is namespaced per stage for the same
class of reason: the store is world-wide but the page cache is per host, and
without a prefix stage 1 would see stage 0's "file ready" flag and read a file
its own host has neither paged in nor — for a HuggingFace-backed checkpoint —
downloaded yet.

## KV cache sizing

Each worker declares only the layers its stage owns, under global names. vLLM's
engine core merges the per-worker specs, groups them over the whole model, and
then shrinks every worker's pool to the smallest among them
(`get_kv_cache_configs`, step 5) — so the block count is capped by the most
constrained stage without any Neuron-side arithmetic.

### A stage's pool is fewer, larger tensors

Worth knowing before sizing a deployment. vLLM lays the pool out as
`group_size` tensors, where `group_size` is the largest number of layers in any
one KV group. Splitting the model divides that number by the stage count, so a
stage turns the *same byte budget* into the same total bytes spread over
**PP times fewer, PP times larger** allocations:

| | groups | layers per group | tensors | bytes per tensor |
|---|---|---|---|---|
| PP=1, 8 layers | 2 | 4 | 4 | budget / 4 |
| PP=4, 2 layers each | 2 | 1 | 1 | budget |

The totals match; the shapes do not. A single allocation large enough to exceed
what the Neuron runtime will hand out in one piece fails as an opaque
`NRT_RESOURCE` error from inside `torch.zeros`, naming a byte count that appears
nowhere else. `initialize_kv_cache` therefore logs the whole pool plan — block
count, tensor count and per-tensor size — *before* allocating any of it, so an
over-large pool can be told from a genuinely too-small device.

If a stage cannot allocate its pool, lower `--gpu-memory-utilization` or pin
`--num-gpu-blocks-override`; the addressable ceiling is
`max_num_seqs × max_model_len / block_size` blocks per group, and anything above
it is allocated on every pool and never used.

## Configuration

```
--pipeline-parallel-size N
--tensor-parallel-size T
--additional-config '{"neuron_config": {"quantization": "bf16"}}'
```

Optional explicit partition:

```json
{"neuron_config": {"quantization": "bf16", "pipeline_layer_counts": [10, 9, 9, 8]}}
```

Required, and refused with the flag to change when absent:

| Requirement | Why |
|---|---|
| GPT-OSS (`GptOssForCausalLM`) | the only family partitioned across stages so far |
| `"quantization": "bf16"`, stated explicitly | the factory picks MXFP4 by default on trn3, and MXFP4 has no partitioned form |
| no expert parallelism (`ep_degree` 1) | each stage keeps every expert belonging to its own layers, tensor-sharded |
| `--data-parallel-size 1` | one pipeline per engine |
| component DP degrees 1 | attention / embedding / lm_head / mlp DP columns do not cross stages |
| `sampling_dp_degree` 1 | only the final stage samples |
| context parallelism 1 | decode and prefill CP are not partitioned across stages |
| no speculative decoding | the drafter runs against the full model, which no single stage holds |
| no KV or encoder connector | cross-host pipeline traffic is TCP only |
| synchronous scheduling | earlier stages need the scheduler's token feedback |
| `world_size == TP × PP` | workers must be homogeneous |
| per-host rank count a multiple of TP | a TP group's collectives run on device links, which do not span hosts |

## Launching

### Single host, four stages

Four Neuron cores, one stage each. `NEURON_VISIBLE_DEVICES` covers the whole
engine; each worker narrows itself to one core.

```bash
NEURON_VISIBLE_DEVICES=0,1,2,3 \
vllm serve openai/gpt-oss-20b \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 4 \
  --no-async-scheduling \
  --no-enable-prefix-caching \
  --max-model-len 8192 \
  --additional-config '{"neuron_config": {"quantization": "bf16"}}'
```

### Two hosts, two stages, TP=8 within each

An ordinary network interface between the hosts is enough — no EFA, no NIXL.
`--master-addr` must be an address the second host can reach.

```bash
# host A (stage 0), ranks 0..7
NEURON_VISIBLE_DEVICES=0-7 \
vllm serve openai/gpt-oss-120b \
  --tensor-parallel-size 8 \
  --pipeline-parallel-size 2 \
  --master-addr $HEAD_NODE_IP \
  --no-async-scheduling \
  --additional-config '{"neuron_config": {"quantization": "bf16"}}'

# host B (stage 1), ranks 8..15 — same command, same --master-addr
```

Give the stages an explicit partition when the ends are not balanced by layer
count alone:

```bash
--additional-config '{"neuron_config": {"quantization": "bf16", "pipeline_layer_counts": [19, 17]}}'
```

## Validation

| Level | Where | Runs by default |
|---|---|---|
| Layer partition, stage descriptor, stage-local rank mapping, artifact signatures | `test/unit/parallel/test_pipeline_partition.py`, `test_stage_local_compile.py` | yes |
| Configuration guards and the PP=1 no-op | `test/vllm_neuron/test_pipeline_config_guards.py` | yes |
| Per-stage parameters, KV specs, checkpoint ownership, window parity | `test/vllm_neuron/test_gpt_oss_pipeline_stages.py` | yes |
| Activation transport over real Gloo/TCP, in four processes | `test/vllm_neuron/test_pipeline_transport.py` | yes |
| End-to-end output equality against PP=1, on device | `test/vllm_neuron/test_gpt_oss_pipeline_equivalence.py` | no — `VLLM_NEURON_TEST_PIPELINE_E2E=1` |

The end-to-end gate serves a tiny GPT-OSS BF16 model from one checkpoint and
requires the generated token IDs to match the *unsplit* run **exactly**, for
`PP=2`, `PP=4`, the uneven partition `[1, 5, 1, 1]` — which puts a stage on an
odd global layer boundary and gives two stages a single layer each — and
`TP=2 PP=2`. It also runs one case on the *on-device* sampler -- the plugin's
own default, and the one piece of the tail that moves to the last stage --
comparing on-device `PP=2` against on-device `PP=1`. It needs as many free
Neuron cores as the largest degree under test (four) and compiles every
stage.

Exact equality is the right bar because splitting the model changes *where*
each layer runs, not what it computes: the same layers are applied in the same
order to the same weights, and a bf16 activation copied to the host and back is
bit-identical.

One caveat, learned the hard way: **hold the tensor-parallel degree fixed when
comparing.** Changing TP reassociates the attention and MoE reductions, and in
bf16 that shifts the low bits of the logits — enough to flip a greedy argmax on
a near-tie. Measured on the fixture: `TP=1` and `TP=2` agree on one prompt and
differ on the other by moving a single token boundary one step. That is
tensor parallelism, not the pipeline, so the `TP=2 PP=2` case is compared
against `TP=2 PP=1`, never against `TP=1 PP=1`.

### Not covered

Stated rather than implied:

* **A published GPT-OSS checkpoint in the automated gate.** The end-to-end gate
  still uses a tiny random-weight model with the same structure (alternating
  window/full attention, GQA, MoE with router and sinks). GPT-OSS-20B and -120B
  have been served by hand across hosts (see below), but neither is in CI.
* **Per-stage HBM residency and activation-transfer cost.** Weight footprint
  per core is derived from the checkpoint rather than measured, and the
  per-hop cost of moving activations between stages has not been isolated from
  end-to-end latency.
* **Batching and long context.** The measurements below are batch 1 at a 4096
  context. Nothing is known about how the pipeline behaves under concurrent
  load or at the model's full context length.
* **Chunked prefill across stages.** The gate's prompts fit in one prefill
  bucket. Every stage derives its bucket from the same scheduler output and the
  activation header would catch a disagreement at the boundary, so the
  mechanism is guarded — but a chunked prompt has not been run through a
  pipeline.
* **Concurrency beyond two requests, and cancellation mid-pipeline.** The gate
  runs two requests to completion. Request-state bookkeeping on the earlier
  stages goes through upstream vLLM's existing PP path
  (``SchedulerOutput.new_token_ids``), which is not Neuron-specific, but the
  Neuron runner has not been exercised against a cancelled or preempted
  request while a pipeline is in flight.

## Verified across hosts

PP=4 / TP=1 has been run on four `trn2.3xlarge` instances, one stage per host,
and reproduced the single-host PP=1 baseline's token IDs exactly. Each host ran
one `vllm serve` joined only by `--nnodes 4 --node-rank N --master-addr`, with
the activations crossing hosts over the Gloo transport.

Two things that multi-host run established which a single-host run cannot: that
no Neuron collective spans hosts (a world-spanning one is what the CPU-only
world group exists to prevent, and it fails loudly when it happens), and that
each stage's device numbering is genuinely stage-local rather than coinciding
with a global rank. Both are invisible on one host, where every rank shares a
loopback address and a single core window.

### The capacity claim, on a published checkpoint

**GPT-OSS-120B in bf16 has been served across those same four hosts at
PP=4 x TP=4**, 36 layers partitioned `[9,9,9,9]`, 16 ranks. This is the claim
the feature exists for: ~247 GiB of bf16 weights after padding fit on no single
96 GB host at any tensor-parallel degree, and four hosts hold them at ~15.4 GiB
per logical core. Seven greedy factual and arithmetic prompts answered
correctly. Startup ~16 min (engine init 752.6 s, of which 745.9 s compile); KV
cache 248,485 tokens; decode 217 ms/token (4.6 tok/s) at batch 1, measured from
streaming inter-token gaps; TTFT ~1.2 s on a short prompt.

GPT-OSS-20B was also served this way and should not be: at ~47 GiB it fits on
one host, and spreading it over four made it slower without making anything
possible. A pipeline buys capacity, not speed.

Note the numbers above are batch 1 at a 4096 context, from a single
configuration. See `examples/vllm_neuron/models/gpt_oss/120b/bf16/multinode_PP/`
for the launcher and the memory-budget constraints that decide whether a given
shape starts at all.

### Native replica-group translation

Native serving does not run the repository's XLA collective overrides or its
`compile/capture_backend.py` HLO audit. Under PP, Native's own collective
legalization originally emitted the global stage groups into StableHLO. This
caused out-of-range replica IDs when a NEFF was loaded by a TP-sized runtime.

`vllm_neuron.native_pipeline` installs stage-local adapters before Neuron group
creation. They translate Native compiled and eager collective groups while
leaving the global Gloo groups intact, and reject a collective spanning stages.
The Native C++ compilation submission is audited directly; exact bytecode and
JSON records are retained under the local NEFF cache's `pipeline_audit_*`
directories. See the Qwen3.8 deployment note for measured acceptance and the
limits of the custom-call inspection.

## Deferred

MXFP4 execution, other model families, expert parallelism, overlapping batches
across stages, and EFA transport.
