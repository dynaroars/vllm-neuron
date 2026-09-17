#!/bin/bash
# BF16 generation recipe for Qwen2.5 dense text checkpoints on one trn2 host.
#
#   ./serve_qwen25_bf16.sh [TP] [PORT]
#
# Environment overrides: MODEL, CTX, SEQS, BLOCK_SIZE, BLOCKS, GMU, LOG.
#
# Choosing TP
# -----------
# TP must divide the query-head count, and it must either divide the KV-head
# count or be a whole multiple of it (KV heads are then replicated). The model
# rejects any other layout up front rather than sharding a fractional head:
#
#   Qwen2.5-0.5B           14 Q / 2 KV, hidden 896   -> TP 1 ONLY (see below)
#   Qwen2.5-1.5B           12 Q / 2 KV, hidden 1536  -> TP 1, 2, 4
#   Qwen2.5-3B             16 Q / 2 KV, hidden 2048  -> TP 1, 2, 4, 8
#   Qwen2.5-7B[-Instruct]  28 Q / 4 KV, hidden 3584  -> TP 1, 4   (NOT 2)
#   Qwen2.5-14B / -32B     40 Q / 8 KV, hidden 5120  -> TP 1, 8   (NOT 2 or 4)
#
# 0.5B is TP=1 only, and not because of its head counts. Once a rank holds a
# single KV head (TP >= 2) the fused decode kernel is selected, and it shards
# hidden//128 across an LNC-2 grid -- so hidden must be a multiple of 256.
# 896 = 7 * 128 is not, and a TP=2 device run dies with NCC_INKI016. The model
# now rejects that layout at config time instead.
#
# These are the layouts the implementation *accepts*. See
# docs/model-dev/qwen2.5-support.md for which have actually been run on device.
#
# A TP degree above 1 but below the KV-head count (7B at TP=2, 14B/32B at TP=2
# or 4) shards the KV heads across ranks, and that produces WRONG decode output
# on device -- measured on 7B at TP=2, logit error ratio 7.7x. Those degrees are
# refused at config time. See the open-defect section in
# docs/model-dev/qwen2.5-support.md.
#
# Performance note: when a rank ends up with more than one local KV head --
# which now only happens at TP=1 -- the decode path takes the PyTorch fallback
# rather than the fused megakernel, because the fused kernel wants a single KV
# head per rank. It is correct but slower. TP equal to
# or above the KV-head count (7B at TP=4) keeps decode on the kernel. Fixing
# the multi-KV-head decode route is out of scope for this change.
set -euo pipefail

TP=${1:-1}
PORT=${2:-8300}

MODEL=${MODEL:?set MODEL to the Qwen2.5 checkpoint directory}
CTX=${CTX:-4096}
SEQS=${SEQS:-1}
BLOCK_SIZE=${BLOCK_SIZE:-32}
GMU=${GMU:-0.45}
REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
VENV=${VENV:-/home/ubuntu/.venv-torch-neuronx-dev}
LOG=${LOG:-/tmp/qwen25-tp${TP}-${CTX}.log}

# Size the KV pool to what this configuration can actually address, rather than
# to free HBM. An oversized block pool is not free: decode cost tracks the pool
# size, not the occupancy. vLLM reserves one extra global block as the null page.
if [ "${BLOCKS+x}" != x ]; then
  BLOCKS=$(( SEQS * ((CTX + BLOCK_SIZE - 1) / BLOCK_SIZE) + 1 ))
fi

export PATH="$VENV/bin:$PATH"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export NEURON_SKIP_EFA_AFFINITY=1
export VLLM_NEURON_COMPILATION_TIMEOUT=${VLLM_NEURON_COMPILATION_TIMEOUT:-7200}
export VLLM_ENGINE_READY_TIMEOUT_S=${VLLM_ENGINE_READY_TIMEOUT_S:-7200}

NEURON_CONFIG=$(cat <<EOF
{"neuron_config":{
  "quantization":"bf16",
  "on_device_sampling_config":null,
  "num_batched_tokens_buckets":[${CTX}],
  "num_seqs_buckets":[${SEQS}]
}}
EOF
)

exec vllm serve "$MODEL" \
  -tp "$TP" \
  --port "$PORT" \
  --max-model-len "$CTX" \
  --max-num-seqs "$SEQS" \
  --max-num-batched-tokens "$CTX" \
  --block-size "$BLOCK_SIZE" \
  --num-gpu-blocks-override "$BLOCKS" \
  --gpu-memory-utilization "$GMU" \
  --no-async-scheduling \
  --no-enable-prefix-caching \
  --additional-config "$NEURON_CONFIG" \
  2>&1 | tee "$LOG"
