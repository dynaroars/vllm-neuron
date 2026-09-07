#!/bin/bash
# Serve Qwen3.8-27B from the official FP8 checkpoint, one host, TP=4.
#
#   ./serve_27b_fp8_tp4.sh [port]
#
# This is the single-host form of the acceptance run: 2048-token context and
# prefill bucket, one concurrent request, synchronous scheduling, CPU sampling,
# prefix caching off. Pipeline parallelism is deliberately not used -- with FP8
# working at TP=4 the model fits one trn2.3xlarge, so PP would buy throughput
# and capacity, not feasibility.
#
# Three environment settings are load-bearing and none of them is discoverable
# from a failure message:
#
#   PATH must include the venv's bin, because neuronx-cc lives there and
#   without it every NKI compile dies with "posix_spawn failed".
#
#   NEURON_CC_FLAGS must carry the hlo2tensorizer e4m3fn cast. Torch can only
#   store an FP8 weight as float8_e4m3fn and neuronx-cc rejects that dtype at a
#   graph entry on TRN2 (NCC_EVRF051). Note the flag NCC_EVRF051 itself
#   recommends does not exist in neuronx-cc 2.27.5334.0, and the driver-level
#   "--internal-" spelling is accepted but does nothing; only this
#   pass-through works. The cast is exact -- everything is clamped to 240 and
#   the encodings are bit-identical below it. UNSAFE_FP8FNCAST, which covers
#   only the NKI-internal cast, is set by model_fp8 itself.
#
#   PYTHONPATH must point at this checkout. The editable install resolves
#   vllm_neuron to the main repo, so a worktree's changes are otherwise
#   silently not what is running.
#
# --gpu-memory-utilization *reserves* HBM for weights + KV on Neuron rather
# than capping it, and whatever is left is all the decode NEFF has to load
# into. FP8 weights are ~36 GiB total, ~9 GiB per core of 24, and a
# 2048-token single-sequence KV pool over 16 full-attention layers is small,
# so 0.5 leaves the graph plenty. Raising it is how you get
# "NRT_RESOURCE in nrt_load_util" after a long compile.
set -euo pipefail

PORT=${1:-8200}
MODEL=/mnt/s3/fs2/weights/Qwen3.8-27B-FP8
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV=/home/ubuntu/.venv-torch-neuronx-dev
LOG=${LOG:-/mnt/s3/fs2/data/qwen38-fp8-blocker/serve_tp4.log}

export PATH="$VENV/bin:$PATH"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export NEURON_SKIP_EFA_AFFINITY=1
# The Qwen3.5 family is registered behind this gate (registry.py). Without it
# vLLM resolves the checkpoint's declared Qwen3_5ForConditionalGeneration to
# its own upstream class, which fails with "has no attribute 'from_configs'"
# -- an error that says nothing about the gate being the cause.
export VLLM_NEURON_ENABLE_QWEN3_5=1
export NEURON_CC_FLAGS="--internal-hlo2tensorizer-options=--experimental-unsafe-fp8e4m3fn-as-fp8e4m3${NEURON_CC_FLAGS:+ $NEURON_CC_FLAGS}"

mkdir -p "$(dirname "$LOG")"
echo "model=$MODEL repo=$REPO tp=4 port=$PORT -> $LOG"

# One prefill bucket, not five. Left to itself the runner compiles
# [128, 256, 512, 1024, 2048], and every bucket is another NEFF competing for
# the same HBM the weights and KV pool already hold -- which is how a 27B at
# TP=4 fails to *load* its smallest graph with NRT_RESOURCE. The plan asks for
# a 2048-token prefill bucket, so ask for exactly that.
#
# --num-gpu-blocks-override 64 is 64 x 32 = 2048 tokens, which is all a single
# 2048-token sequence can ever address. Sizing the KV pool from free HBM
# instead reserved 275 blocks / 3.36 GiB per core, over four times what this
# configuration can reach.
NEURON_CONFIG='{"neuron_config":{
  "quantization":"fp8",
  "on_device_sampling_config":null,
  "num_batched_tokens_buckets":[2048],
  "num_seqs_buckets":[1]
}}'

exec vllm serve "$MODEL" \
  -tp 4 \
  --port "$PORT" \
  --max-model-len 2048 \
  --max-num-seqs 1 \
  --max-num-batched-tokens 2048 \
  --block-size 32 \
  --num-gpu-blocks-override 64 \
  --gpu-memory-utilization 0.42 \
  --no-async-scheduling \
  --no-enable-prefix-caching \
  --additional-config "$NEURON_CONFIG" \
  2>&1 | tee "$LOG"
