# Deploy Qwen3.8 FP8 over four hosts without EFA

  ## Findings and chosen approach

  Three independent blockers prevent the current deployment:

  - Topology: all four hosts have four logical Neuron cores each. TP=8 crosses hosts and requires the unusable collective transport. Use the agreed TP=4 ×
    PP=4, with TCP between stages.

  - Checkpoint loading: the official FP8 checkpoint contains dynamic activation quantization and 128×128 weight scales. The current loader rejects it
    because those scales are not consumed.

  - FP8 execution: fresh isolated tests reproduced the TP=8 prefill transpose dtype failure. At TP=4, the 4,352-wide MLP shard exceeds the wrapper’s tiling
    limit and falls into a scale-unaware BF16/FP8 matmul.

  FP8 is not established as fundamentally impossible. The installed kernel supports packed ROW activations with per-token scales, contrary to the older
  repository notes. A direct packed-input probe still failed compilation, so this route requires validation before full-model compilation. The original
  transpose error agrees with AWS’s matching-dtype requirement
  (https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.nc_transpose.html).

  No source changes, merge, or deployment were performed during this investigation.

  ## FP8 implementation

  - Support the official checkpoint without clearing its quantization metadata. Pair each quantized weight with weight_scale_inv; dequantize the required
    blocks before applying existing sharding, QKV fusion, and padding transformations.

  - Requantize owned MLP and full-attention shards into Neuron-compatible ROW FP8, bounded to ±240 on Trn2. Correctly dequantize GDN and other excluded
    modules into BF16, as agreed. Reject missing, malformed, or nonfinite scales.

  - Use fused post-attention RMSNorm plus dynamic ROW quantization for MLP prefill. Preserve the existing folded norm weights and apply normalization
    exactly once. Gather BF16 sequence shards before packing, so scale bytes never pass through FP8 collectives.

  - Extend the MLP wrapper to recognize [T,H+4] packed ROW inputs, preserve the four scale bytes, and produce BF16 output with matching Native output
    metadata. Make the CPU reference use the same Trn2 range and scale convention.

  - Split each TP=4 MLP shard into two 2,176-wide intermediate partitions. Apply matching gate/up columns, down rows, and weight scales; sum partial
    outputs before the existing TP reduction. Mirror partition-local activation quantization in the numerical reference.

  - Preserve the working BF16-input decode path. Unsupported quantized shapes must raise an actionable error rather than enter the current scale-unaware
    fallback.

  - Replace the blanket Trn2 refusal only after component validation passes. Correct the known-issues documentation to distinguish kernel integration
    defects from hardware limitations.

  ## Pipeline integration

  - Create an isolated integration worktree and merge feat/pipeline_parallelism; preserve both existing dirty worktrees and untracked files. The current
    Qwen HEAD is already an ancestor of that branch.

  - Extend its model-specific guards to permit Qwen FP8 while preserving GPT-OSS restrictions.
  - Partition the 64 decoder layers into [16,16,16,16]. Stage zero owns embeddings; stage three owns final normalization, LM head, and CPU sampling.
  - Adopt the branch’s hidden_states_in interface. Transfer BF16 hidden states after complete decoder layers; intermediate stages return before final
    normalization and logits.

  - Preserve global layer IDs throughout checkpoint mappings, attention metadata, KV caches, and GDN convolution/recurrent state. Allocate and load only
    locally owned tensors, including independent GDN cache storage.

  - Reuse Gloo/TCP transport and synchronous scheduler feedback. Keep every Neuron collective inside one host. Close the branch’s documented untranslated
    replica-group gap rather than accepting out-of-range runtime warnings.

  ## Validation and deployment

  1. Component gate: validate packed ROW prefill, BF16 output metadata, fused normalization, both MLP partitions, QKV/output projections, and decode. Cover
     real TP=4 and TP=8 shard dimensions, zero rows, extreme values, and 2K padding. Compare against a scale-aware CPU reference; successful compilation
     alone is insufficient.

  2. Loader gate: test official block scales, shard boundaries, fused QKV ordering, exclusions, and malformed checkpoints. Confirm FP8 parameter residency
     without persistent BF16 copies of quantized projections.

  3. Pipeline gate: compare a tiny real-weight fixture at TP=4 with PP=1 and PP=4. Check deterministic token equality, logits, GDN state continuity,
     request completion, peer failure, and warm restart. Hold TP and quantization partitioning fixed.

  4. Deployment: launch stages on 10.0.7.18, 10.0.9.198, 10.0.10.222, and 10.0.2.18, respectively. Use the matching /home/ubuntu/.venv-torch-neuronx-dev
     stacks, stage-local cores 0–3, and separate local compilation caches.

  5. Initial acceptance: official FP8 checkpoint, 2,048-token context and prefill bucket, one concurrent request, synchronous scheduling, CPU sampling,
     prefix caching disabled, and no segmented prefill. Require correct multi-step generation, successful warm restart, verified FP8 residency, and no EFA
     initialization or cross-host Neuron collectives. Record memory, compilation time, TTFT, and decode latency.

  ## Defaults and stopping conditions

  FP8 coverage means MLP and full-attention weights; GDN, embeddings, and LM head may remain BF16. Vision, MTP, long-context expansion, and throughput
  optimization are outside this initial deployment.

  Do not launch the full model until component and pipeline gates pass. If packed ROW execution remains blocked, report the isolated compiler/kernel defect
  and required dependency fix. Pipeline parallelism cannot repair FP8 arithmetic, and a BF16 deployment does not satisfy the agreed requirement.
