#!/bin/bash
# Serve a Qwen3.5-family checkpoint with its own MTP predictor, TP=4, PP=1.
#
#   ./serve_mtp_tp4.sh [port] [K]
#
# K=0 means "no speculation": the comparison run. Same script, same buckets,
# same sampling, same everything else, so the only difference between the two
# runs is MTP. That is what makes the throughput numbers comparable and the
# greedy token streams comparable -- under greedy sampling the two must emit
# identical tokens, because MTP is a throughput optimization and any output
# difference is a bug.
#
# Run tools/qwen3_5/check_mtp_tp4_shapes.py first. It answers whether the
# topology can work at all without spending a compile, and both ways TP=4 can
# fail are resolvable on paper: an indivisible head count, or a fused QKV width
# the kernel refuses.
#
# Four settings are load-bearing here and none is discoverable from a failure
# message:
#
#   VLLM_NEURON_ENABLE_QWEN3_5 gates both the target and the MTP draft in the
#   registry. Without it vLLM resolves the checkpoint's declared
#   Qwen3_5ForConditionalGeneration to its own upstream class and fails with
#   "has no attribute 'from_configs'", which says nothing about the gate.
#
#   PATH must include the venv's bin: neuronx-cc lives there, and without it
#   every NKI compile dies with "posix_spawn failed: No such file or
#   directory".
#
#   PYTHONPATH must point at this checkout. The editable install resolves
#   vllm_neuron to the main repo, so a worktree's changes are otherwise
#   silently not what is running.
#
#   --no-async-scheduling is REQUIRED, not a preference. MTP raises at startup
#   under async scheduling: async advances num_computed_tokens before the
#   rejection sampler has ruled, and this target's GatedDeltaNet layers commit
#   a recurrent snapshot every forward, so selecting the snapshot matching the
#   accepted prefix would have to be ordered against a verdict that has not
#   arrived. The refusal is deliberate -- the alternative is decoding from a
#   state conditioned on rejected tokens, which produces fluent, wrong output.
#
# Prefix caching is off and must stay off: it is refused at startup for this
# family, because a prefix hit shares full-attention KV between requests but
# not the per-request GatedDeltaNet state.
#
# Also note --max-model-len 2048: _resolve_vision_auto_config synthesizes a
# vision_attention_block_size of 2048 from the mere presence of vision_config
# in the checkpoint and then rejects any smaller token bucket. Every released
# Qwen3.5 checkpoint carries one, so a text-only run still cannot go below it.
set -euo pipefail

PORT=${1:-8300}
SPEC_TOKENS=${2:-2}
TP=${TP:-4}
MODEL=${MODEL:-/mnt/s3/fs2/weights/Qwen3.5-0.8B}
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV=/home/ubuntu/.venv-torch-neuronx-dev
TAG=${TAG:-$(basename "$MODEL")-tp${TP}-k${SPEC_TOKENS}}
LOG=${LOG:-/mnt/s3/fs2/data/qwen35-mtp/serve_${TAG}.log}

export PATH="$VENV/bin:$PATH"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export NEURON_SKIP_EFA_AFFINITY=1
export VLLM_NEURON_ENABLE_QWEN3_5=1

# An isolated compile cache per configuration, so a cold-start measurement is
# actually cold and the MTP run does not silently reuse the no-MTP NEFFs.
# Not the variable the backend reads. The compile cache location comes from
# `envs.get_neuron_compile_cache_dir()`, i.e. VLLM_CACHE_ROOT, defaulting to
# ~/.cache/vllm/neuron/compile_cache -- which is shared across runs and keyed
# by graph hash, so repeat configurations already hit it. Setting this per-TAG
# created 23 empty directories and looked convincingly like a per-run cache
# that was never populated; it simply does nothing. Left set, and named
# honestly, because unsetting it silently would invite the same wrong
# inference next time.
export NEURON_COMPILE_CACHE_URL_UNUSED=${NEURON_COMPILE_CACHE_URL_UNUSED:-/mnt/s3/fs2/data/qwen35-mtp/cache-${TAG}}

# KEEP_ARTIFACTS=1 retains the StableHLO module the compiler was given.
#
# Worth knowing before you need it: a compile failure names the module it
# choked on --
#   [NCC_EMOD023] The StableHLO module could not be converted to HLO:
#   /tmp/neuron_backend/neuronx-cc/<hash>/module.mlir
#       Not all StableHLO ops are supported in HLO.
# -- and then the temp directory is deleted, so by the time you go looking for
# the offending op the evidence is gone. torch-neuronx sets
# TORCH_NEURONX_PRESERVE_COMPILATION_ARTIFACTS=0 by default
# (torch_neuronx/__init__.py), which is why.
if [[ "${KEEP_ARTIFACTS:-0}" == "1" ]]; then
  export TORCH_NEURONX_PRESERVE_COMPILATION_ARTIFACTS=1
  export TORCH_NEURONX_DEBUG_DIR=${TORCH_NEURONX_DEBUG_DIR:-/mnt/s3/fs2/data/qwen35-mtp/artifacts-${TAG}}
  mkdir -p "$TORCH_NEURONX_DEBUG_DIR"
  echo "preserving compilation artifacts in $TORCH_NEURONX_DEBUG_DIR"
fi

QUANT_FIELD=""
if [[ "$MODEL" == *FP8* ]]; then
  # The FP8 release needs both the quantization setting and the HLO-boundary
  # e4m3fn cast; without the latter neuronx-cc rejects the graph with
  # NCC_EVRF051 after a long compile. See serve_27b_fp8_tp4.sh for why only
  # this pass-through spelling works.
  QUANT_FIELD='"quantization":"fp8",'
  export NEURON_CC_FLAGS="--internal-hlo2tensorizer-options=--experimental-unsafe-fp8e4m3fn-as-fp8e4m3${NEURON_CC_FLAGS:+ $NEURON_CC_FLAGS}"
fi

mkdir -p "$(dirname "$LOG")"
echo "model=$MODEL repo=$REPO tp=$TP pp=1 K=$SPEC_TOKENS port=$PORT -> $LOG"

# CPU sampling for the target. The draft samples greedily either way
# (OnDeviceSamplingConfig(all_greedy=True) inside the proposer); disabling
# on-device sampling for the target keeps the verdict on the host, where the
# runner's RejectionSampler rules on the drafts -- the path
# emits_on_device_rejection=False describes.
NEURON_CONFIG="{\"neuron_config\":{
  ${QUANT_FIELD}
  \"on_device_sampling_config\":null,
  \"num_batched_tokens_buckets\":[2048],
  \"num_seqs_buckets\":[1]
}}"

# For method="mtp" the draft *is* the target checkpoint: speculative_config
# needs no separate model, and MTPProposer builds the predictor from the
# target's own config. Passing a draft model here would be wrong, not
# redundant.
SPEC_ARGS=()
if [[ "$SPEC_TOKENS" -gt 0 ]]; then
  SPEC_ARGS=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${SPEC_TOKENS}}")
fi

# --num-gpu-blocks-override is REQUIRED, and leaving it out is what made the
# decode graph fail to compile the first time:
#
#   [NCC_EOOM002] Maximum peak HBM usage of 47.87GB exceeds HBM limit of
#   24.00GB for Trn2 ... 30.58GB I/O tensors, 32.56GB internal (scratchpad)
#
# Left to size the pool from free HBM, vLLM allocated 2246 blocks -- it
# reported "Maximum concurrency for 2,048 tokens per request: 204.18x" while
# max_num_seqs is 1. The block table's column count follows the pool, and
# `Qwen3_5Attention._gather_cache` deliberately reads *every* block the table
# can address (a data-dependent length would be a Dynamo blocker), so an
# oversized pool turns directly into an oversized decode graph.
#
# The number is not max_num_seqs x max_model_len / block_size. This model is
# hybrid: vLLM unifies its pages into four groups and pads the full-attention
# block size to match the Mamba page bytes, giving per_group block sizes
# [2048, 2048, 2048, 288] at TP=4 and 8 full-attention blocks per request.
# 16 leaves room for the allocator's reserved null page and still bounds the
# graph. serve_27b_fp8_tp4.sh carries the same override for the same reason.
BLOCKS=${BLOCKS:-16}

# Context length, and the block pool that has to cover it. Overridable
# together because they are not independent: the full-attention block size is
# padded to 2048 to match the Mamba page bytes, so a request needs
# ``max_model_len / 2048`` blocks, and `_gather_cache` reads every block the
# table can address -- so the pool sizes the decode graph. 16 blocks covers
# the 2048 default; 16K needs 8x that plus the allocator's null page.
#
# 2048 is a floor, not a ceiling: the vision_attention_block_size synthesized
# above rejects any *smaller* bucket, and every released checkpoint carries a
# vision_config, so a text-only run cannot go below it. Above it is fine.
#
# Note that raising MAX_MODEL_LEN while MAX_BATCHED_TOKENS stays at 2048 turns
# chunked prefill on (`max_num_batched_tokens < max_model_len` is what fills
# `kv_segment_size_buckets`), which selects the cached-prefill attention path.
# Deliberate -- the alternative is a prefill bucket the size of the context --
# but it means long-context runs are not comparing only one variable against
# the 2048 runs.
MAX_MODEL_LEN=${MAX_MODEL_LEN:-2048}
MAX_BATCHED_TOKENS=${MAX_BATCHED_TOKENS:-2048}

exec vllm serve "$MODEL" \
  -tp "$TP" \
  --port "$PORT" \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-seqs 1 \
  --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
  --block-size 32 \
  --num-gpu-blocks-override "$BLOCKS" \
  --gpu-memory-utilization 0.6 \
  --no-async-scheduling \
  --no-enable-prefix-caching \
  "${SPEC_ARGS[@]}" \
  --additional-config "$NEURON_CONFIG" \
  2>&1 | tee "$LOG"
