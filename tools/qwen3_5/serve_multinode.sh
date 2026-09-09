#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
#
# Serve Qwen3.5 at TP=8 across two trn2.3xlarge instances (4 logical cores each).
#
# Run this on BOTH nodes with the same arguments except --node-rank. Node 0
# hosts the OpenAI API server and local ranks 0-3; node 1 runs headless and
# hosts global ranks 4-7. See docs/model-dev/qwen3-5-tp8-multinode.md.
#
# Usage:
#   serve_multinode.sh --node-rank 0 --head-ip 10.0.7.18 [--model PATH] ...
set -euo pipefail

MODEL=/mnt/s3/fs2/weights/Qwen3.8-27B
NODE_RANK=""
HEAD_IP=""
NNODES=2
TP=8
MAX_MODEL_LEN=2048
MAX_NUM_SEQS=1
BLOCK_SIZE=32
NUM_GPU_BLOCKS_OVERRIDE=""
PORT=8000
MASTER_PORT=29500
LOG=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --node-rank) NODE_RANK="$2"; shift 2 ;;
    --head-ip) HEAD_IP="$2"; shift 2 ;;
    --nnodes) NNODES="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --tp) TP="$2"; shift 2 ;;
    --max-model-len) MAX_MODEL_LEN="$2"; shift 2 ;;
    --max-num-seqs) MAX_NUM_SEQS="$2"; shift 2 ;;
    --block-size) BLOCK_SIZE="$2"; shift 2 ;;
    --num-gpu-blocks-override) NUM_GPU_BLOCKS_OVERRIDE="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --master-port) MASTER_PORT="$2"; shift 2 ;;
    --log) LOG="$2"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$NODE_RANK" || -z "$HEAD_IP" ]]; then
  echo "usage: $0 --node-rank N --head-ip IP [options]" >&2
  exit 2
fi

VENV=/home/ubuntu/.venv-torch-neuronx-dev
REPO=/mnt/s3/fs2/repo/vllm-neuron/.claude/worktrees/qwen35-tp8-multinode

# Local cores this node contributes. A trn2.3xlarge has one Trainium2 device =
# 4 logical cores under logical-neuroncore-config 2, so each node supplies 4 of
# the 8 tensor-parallel ranks. The worker maps local_rank -> neuron:<local_rank>,
# so both nodes name cores 0-3; only the global rank differs.
LOCAL_CORES=$((TP / NNODES))
export NEURON_VISIBLE_DEVICES
NEURON_VISIBLE_DEVICES=$(seq -s, 0 $((LOCAL_CORES - 1)))

# vLLM's multiproc executor never exports MASTER_ADDR, but the Neuron CCOM
# bootstrap (rendezvous_ccom_bootstrap) reads it to build
# NEURON_RT_ROOT_COMM_ID and broadcasts that address to every rank. Left unset
# it defaults to "localhost", so node 1's ranks would dial their own loopback
# and the collective bootstrap would hang. Pin it to the head node.
export MASTER_ADDR="$HEAD_IP"
export MASTER_PORT="$MASTER_PORT"

# The compile cache is keyed by LOCAL_RANK, which is 0-3 on BOTH nodes. A cache
# root on the shared NFS mount would therefore have node 0 rank 0 and node 1
# rank 4 writing the same rank_0 directory. Keep it node-local -- also much
# faster than compiling against NFS.
export VLLM_CACHE_ROOT=/home/ubuntu/.cache/vllm-qwen35-tp8
mkdir -p "$VLLM_CACHE_ROOT"

# Cold compile of the 27B at TP=8 is measured in hours; the defaults are 600s.
export VLLM_NEURON_COMPILATION_TIMEOUT=${VLLM_NEURON_COMPILATION_TIMEOUT:-14400}
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=${VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS:-2400}
export VLLM_ENGINE_READY_TIMEOUT_S=${VLLM_ENGINE_READY_TIMEOUT_S:-14400}

export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_LOGGING_LEVEL=${VLLM_LOGGING_LEVEL:-INFO}

# The Qwen3.5 family is gated out of the default model registry
# (vllm_neuron/model/registry.py). Without this the worker falls back to
# vLLM's own multimodal Qwen3_5ForConditionalGeneration and dies with
#   AttributeError: type object 'Qwen3_5ForConditionalGeneration'
#   has no attribute 'from_configs'
export VLLM_NEURON_ENABLE_QWEN3_5=1

# The Neuron compiler is spawned as a subprocess by name, so $VENV/bin must be
# on PATH -- invoking $VENV/bin/vllm directly is not enough. Without this the
# first NKI kernel compile dies with
#   COMPILATION FAILED: posix_spawn failed: No such file or directory
# which names no binary and reads like a missing source file.
export PATH="$VENV/bin:$PATH"

ARGS=(
  serve "$MODEL"
  --tensor-parallel-size "$TP"
  --nnodes "$NNODES"
  --node-rank "$NODE_RANK"
  --master-addr "$HEAD_IP"
  --master-port "$MASTER_PORT"
  --max-model-len "$MAX_MODEL_LEN"
  --max-num-seqs "$MAX_NUM_SEQS"
  --block-size "$BLOCK_SIZE"
  --no-enable-prefix-caching
  --trust-remote-code
)

if [[ -n "$NUM_GPU_BLOCKS_OVERRIDE" ]]; then
  ARGS+=(--num-gpu-blocks-override "$NUM_GPU_BLOCKS_OVERRIDE")
fi

if [[ "$NODE_RANK" == "0" ]]; then
  ARGS+=(--host 0.0.0.0 --port "$PORT")
else
  # Non-leader nodes start workers only: no API server, no engine core.
  ARGS+=(--headless)
fi

echo "node_rank=$NODE_RANK head=$HEAD_IP tp=$TP nnodes=$NNODES cores=$NEURON_VISIBLE_DEVICES model=$MODEL"

if [[ -n "$LOG" ]]; then
  exec "$VENV/bin/vllm" "${ARGS[@]}" > "$LOG" 2>&1
else
  exec "$VENV/bin/vllm" "${ARGS[@]}"
fi
