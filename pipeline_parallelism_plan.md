# GPT-OSS BF16 pipeline parallelism over TCP

  ## Summary

  Support GPT-OSS-20B and GPT-OSS-120B by assigning contiguous decoder-layer groups to pipeline stages, on one or multiple hosts. Keep
  tensor parallelism within each stage and host. Transfer activations through CPU buffers using Gloo over TCP.

  The first release prioritizes model capacity: one scheduled batch traverses the pipeline at a time. Expert parallelism remains disabled;
  each stage retains all experts belonging to its layers, with existing tensor sharding.

  ## Configuration and model changes

  - Reuse vLLM’s pipeline_parallel_size and tensor_parallel_size. Require homogeneous workers, equal TP degree across stages, and
    placement where no TP group crosses a host boundary.

P1+r6B32=1B4F51\P1+r6B33=1B4F52\P1+r6B34=1B4F53\P1+r6B35=1B5B31357E\P1+r6B36=1B5B31377E\P1+r6B37=1B5B31387E\P1+r6B38=1B5B31397E\P1+r6B39=1B5B32307E\P1+r6B3B=1B5B32317E\  - Add optional neuron_config.pipeline_layer_counts: one positive count per stage, summing to the decoder-layer count. Default to equal
    contiguous partitions, assigning remainder layers to earlier stages. Reject empty stages.

  - For PP greater than one, require GPT-OSS BF16, EP degree one, DP and component-DP degrees one, and context parallelism one. Disable
    default asynchronous scheduling; reject explicitly requested asynchronous scheduling, speculative decoding, MXFP4 execution, and
    disaggregated KV/encoder connectors with actionable errors.

  - Add a shared immutable stage descriptor containing stage index, stage count, global layer interval, and first/last-stage ownership.
    Populate it from distributed topology and the partition configuration.

  - Update the GPT-OSS BF16 implementation to instantiate only owned layers. Stage zero owns token embeddings; the final stage owns final
    normalization, the LM head, and sampling.

  - Preserve global layer IDs in module names, checkpoint mappings, KV specifications, cache binding, and sliding-window/full-attention
    selection. Replace assumptions about layers.0 and locally enumerated parity with explicit global IDs and the first owned layer.

  - Load and dequantize only owned checkpoint tensors, including when the BF16 loader consumes packed expert weights. Preserve validation
    of required local weights.

  - Extend the model forward interface with optional incoming hidden states. Intermediate stages return hidden states after complete
    decoder layers, before final normalization. Keep transport outside compiled forwards. GPT-OSS’s residual connections finish within
    each layer, so no separate residual tensor crosses the boundary.

  ## Distributed execution and compilation

  - Retain vLLM’s multiprocessing executor, which already selects the first TP worker of the final PP stage as its output worker.
    Integrate stage execution into the Neuron worker/runner without introducing a second scheduler.

  - Use stage-major rank ordering: global_rank = pp_rank × TP + tp_rank. Connect matching TP positions in adjacent stages through Gloo CPU
    groups.

  - Send each rank’s activation shard without changing its layout: preserve sequence-sharded prefill and replicated decode layouts.
    Materialize device output before sending, then copy the received CPU tensor to the destination device. Carry step identity and tensor
    shape/dtype metadata; validate these before execution.

  - All workers consume the same scheduler output and update request state. Build attention metadata and allocate KV caches only for
    locally owned layers, retaining global layer names. Verify that scheduler cache allocation uses the most constrained stage.

  - Only the final stage projects logits and samples, supporting the existing synchronous on-device and CPU sampling paths. Broadcast
    sampled IDs and the request ordering needed for bookkeeping to earlier stages over CPU groups before completing the step. Return the
    public result only through the executor’s designated output worker.

  - Handle empty batches, partial-prefill chunks, completion, cancellation, and resumed requests consistently across stages. Use bounded
    communication timeouts and existing executor failure propagation; abort the pipeline on a failed peer.

  - Make Neuron executable device IDs/counts, collective replica IDs, and runtime bootstrap stage-local. Use one bootstrap endpoint per
    stage, with collision-free endpoints for colocated stages. Apply the same global-to-stage-local mapping throughout tracing, collective
    lowering, and executable loading.

  - In PP mode, bypass EFA discovery and EFA-based affinity setup. Do not initialize NIXL/libfabric transfer paths. Cross-host traffic
    must consist solely of TCP control messages, activations, and sampled-token feedback; all Neuron collectives remain within a stage.

  - Compile each stage independently for existing prefill/decode buckets, supplying synthetic hidden-state inputs to non-first stages.
    Warmup must exercise stage-local graphs without waiting for pipeline traffic.

  - Namespace capture directories and compile artifacts by partition, stage, TP topology, and boundary signature. Preserve Native cache
    directory conventions and prevent same-shaped stages from sharing stage-specific weight bindings or overwriting captures.

  ## Validation and delivery

  1. CPU tests: Verify even/uneven partitions, invalid configurations, global checkpoint names, local-only weight loading and KV
     allocation, and odd-index staP1+r4631=1B5B32337E\ge boundaries that change attention parity.

  2. Multiprocess TCP tests: Compare a small partitioned GPT-OSS BF16 model against PP=1 for prefill logits and multiple decode steps.
     Cover TP greater than one, both sampling paths, batch changes, chunked prefill, cancellation, empty steps, and peer failure.

  3. First hardware gate: Run a tiny two-stage graph on separate Neuron allocations. Verify host-device transfers, stage-local collective
     IDs and bootstrap, and execution without available EFA devices. Complete this before compiling real GPT-OSS partitions.

  4. Model acceptance: Validate GPT-OSS BF16 on one host and two hosts, comparing against the same model’s PP=1 baseline where it fits.
     Require numerically consistent logits, matching deterministic generation on fixed fixtures, local-only weights/KV residency, and
     successful warm-cache restarts.

  5. Capacity evidence: Measure per-stage host/HBM usage, compile time, activation-transfer time, time to first token, and decode latency.
     Validate 20B first, then 120B on sufficient hardware; do not claim throughput improvement from serialized execution.

  6. Documentation: Provide single-host and two-host launch examples using ordinary network interfaces, reachable master addresses,
     explicit BF16 selection, optional layer counts, and the supported configuration limits.

  Preserve the current dirty worktree. Keep PP=1 behavior unchanged. MXFP4 execution, other model families, expert parallelism,
  overlapping batches, and EFA transport are deferred. Hardware validation requires a compatible TorchNeuron Native environment; the
  recorded /home/ssm-user/.venv-torch-neuronx-dev environment is absent from this workspace.
