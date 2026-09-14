#!/bin/bash
# Serve Qwen3.8-27B FP8 at PP=4 x TP=4 with a 65,536-token window and eight
# scheduler slots. Run once on each of four trn2.3xlarge hosts:
#
#   ./serve_27b_fp8_pp4_tp4_65k.sh NODE_RANK MASTER_IP [PORT]
#
# Rank 0 exposes the OpenAI API. Ranks 1-3 are headless pipeline stages.
# launch_pp4_cluster.sh does all four from one host; stop_pp4_cluster.sh
# tears them down.
#
# The eight-request numerical failure this configuration carried until
# 2026-09-10 is fixed (compact KV cache pages were recycled while a
# temporarily unscheduled request was still using them). Every concurrent
# greedy continuation now matches its serial control. Re-run that gate after
# any change to the cache, scheduler or sampling path:
#
#   tools/qwen3_5/run_concurrency_acceptance.sh 8400 /tmp/gate
#
# See docs/model-dev/qwen3-8-27b-fp8-65k-b8-serving-2026-09-10.md.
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

# OpenAI tool calling. Without these two flags the server rejects
# `tool_choice: auto` outright ("requires --enable-auto-tool-choice and
# --tool-call-parser to be set"), which reads to a client as the model not
# supporting tools at all. This checkpoint's chat template emits Qwen3-Coder
# XML (`<tool_call><function=name><parameter=x>`), not hermes JSON, so the
# parser has to match the template or every call comes back as plain text.
TOOL_PARSER=${TOOL_PARSER:-qwen3_xml}
# The model emits its thinking trace before the answer, and with no reasoning
# parser that text is returned inside `content` (ending in `</think>`).
# Setting this moves it to its own field -- left off by default because it
# changes the response shape that existing clients parse.
REASONING_PARSER=${REASONING_PARSER:-}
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
if [ "$NODE_RANK" -eq 0 ]; then
  ARGS+=(--host 0.0.0.0 --port "$PORT")
  # API-surface flags belong to the rank that serves the API; the headless
  # stages reject them. Written as plain ifs: under `set -e` a trailing
  # `[ -n "$X" ] && ...` whose test fails would take the script down with it.
  if [ -n "$TOOL_PARSER" ]; then
    ARGS+=(--enable-auto-tool-choice --tool-call-parser "$TOOL_PARSER")
  fi
  if [ -n "$REASONING_PARSER" ]; then
    ARGS+=(--reasoning-parser "$REASONING_PARSER")
  fi
else
  ARGS+=(--headless)
fi

mkdir -p "$(dirname "$LOG")"
echo "node=$NODE_RANK/$NNODES master=$MASTER_IP pp=$PP tp=$TP ctx=$CTX seqs=$SEQS blocks=${BLOCKS:-auto} -> $LOG"
exec vllm serve "${ARGS[@]}" 2>&1 | tee "$LOG"
