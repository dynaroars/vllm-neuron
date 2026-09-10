#!/bin/bash
# Experimental reproduction for Qwen3.8-27B FP8 at PP=4 x TP=4 with a
# 65,536-token window and eight scheduler slots. Run once on each of four
# trn2.3xlarge hosts:
#
#   ./serve_27b_fp8_pp4_tp4_65k.sh NODE_RANK MASTER_IP [PORT]
#
# Rank 0 exposes the OpenAI API. Ranks 1-3 are headless pipeline stages.
#
# A 2026-09-10 device run loaded and served a 65,000-token request, but an
# eight-simultaneous-request numerical A/B failed: several concurrent outputs
# diverged from the same requests run serially. The cause was found -- the
# compact KV cache recycled a physical page as soon as its block left the
# input batch, which is exactly what happens to a temporarily unscheduled
# request whose cache is still live -- and is fixed in the runner's block
# ownership tracking. That fix is host-verified only. Until the concurrency
# gate has been run against this deployment and passes,
#
#   python tools/qwen3_5/concurrent_token_equality.py --port 8400 \
#       --prompt-tokens 1024 --requests 8 --tokens 64 --concurrency 1,2,4,8
#
# this configuration stays a reproduction and profiling recipe, not a
# production deployment. See
# docs/model-dev/qwen3-8-27b-fp8-65k-b8-serving-2026-09-10.md.
set -euo pipefail

NODE_RANK=${1:?usage: $0 NODE_RANK MASTER_IP [PORT]}
MASTER_IP=${2:?usage: $0 NODE_RANK MASTER_IP [PORT]}
PORT=${3:-8400}

NNODES=4
TP=4
PP=4
CTX=${CTX:-65536}
SEQS=${SEQS:-8}
MODEL=${MODEL:-/mnt/s3/fs2/weights/Qwen3.8-27B-FP8}
REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
VENV=${VENV:-/home/ubuntu/.venv-torch-neuronx-dev}
GMU=${GMU:-0.35}
LOG=${LOG:-/mnt/s3/fs2/data/qwen38-pp4-tp4-65k-b8/node${NODE_RANK}.log}

# For this model the unified GDN page covers 800 tokens. Each request needs
# three one-page recurrent groups plus ceil(context/800) attention pages.
# vLLM reserves one additional global block as the null page.
if [ "${BLOCKS+x}" != x ]; then
  BLOCKS=$((SEQS * (3 + (CTX + 799) / 800) + 1))
fi

export PATH="$VENV/bin:$PATH"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_NEURON_ENABLE_QWEN3_5=1
export NEURON_SKIP_EFA_AFFINITY=1
export VLLM_NEURON_COMPILATION_TIMEOUT=${VLLM_NEURON_COMPILATION_TIMEOUT:-14400}
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=${VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS:-2400}
export VLLM_ENGINE_READY_TIMEOUT_S=${VLLM_ENGINE_READY_TIMEOUT_S:-14400}
export TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT=${TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT:-14400}
export NEURON_CC_FLAGS="--internal-hlo2tensorizer-options=--experimental-unsafe-fp8e4m3fn-as-fp8e4m3${NEURON_CC_FLAGS:+ $NEURON_CC_FLAGS}"

NEURON_CONFIG=$(cat <<EOF
{"neuron_config":{
  "quantization":"fp8",
  "on_device_sampling_config":null,
  "num_batched_tokens_buckets":[4096],
  "kv_segment_size_buckets":[4096],
  "num_seqs_buckets":[${SEQS}]
}}
EOF
)

ARGS=(
  "$MODEL"
  -pp "$PP" -tp "$TP"
  --nnodes "$NNODES" --node-rank "$NODE_RANK"
  --master-addr "$MASTER_IP" --master-port 29502
  --max-model-len "$CTX"
  --max-num-seqs "$SEQS"
  --max-num-batched-tokens 4096
  --block-size 32
  --gpu-memory-utilization "$GMU"
  --no-async-scheduling
  --no-enable-prefix-caching
  --additional-config "$NEURON_CONFIG"
)
[ -n "$BLOCKS" ] && ARGS+=(--num-gpu-blocks-override "$BLOCKS")
[ "$NODE_RANK" -eq 0 ] && ARGS+=(--host 0.0.0.0 --port "$PORT") || ARGS+=(--headless)

mkdir -p "$(dirname "$LOG")"
echo "node=$NODE_RANK/$NNODES master=$MASTER_IP pp=$PP tp=$TP ctx=$CTX seqs=$SEQS blocks=${BLOCKS:-auto} -> $LOG"
exec vllm serve "${ARGS[@]}" 2>&1 | tee "$LOG"
