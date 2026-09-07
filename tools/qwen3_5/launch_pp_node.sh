#!/bin/bash
# Launch one node of a multi-host Qwen3.5 pipeline-parallel server.
#
#   ./launch_pp_node.sh <node_rank> [nnodes] [master_ip] [tp]
#
# Run with node_rank=0 on the leader (it serves the OpenAI API on :8400) and
# node_rank=1..N-1 on each follower (headless). Every node needs the same
# nnodes/master_ip. **Do not** set NEURON_VISIBLE_DEVICES to a shifted range:
# each node's Neuron core window must start at core 0, because under PP the
# device numbering is stage-local.
#
# The model must be on the shared filesystem so every node reads the same
# bytes; /mnt/s3/fs2 is shared, /home/ubuntu is not (hence the per-host venv).
#
# Why this can work at all: under PP>1 the world and pp process groups stay
# CPU-only and only the stage-local TP group carries the `neuron` backend.
# Naming `neuron` on the world group makes torch-neuronx run
# _neuron_runtime_setup over it immediately, and its barrier would span hosts
# and need EFA/RDMA, which this design bypasses. None of that is visible on a
# single host, where all ranks share a loopback address and one core window --
# so a passing single-host run says nothing about a multi-host one.
set -euo pipefail

NODE_RANK=${1:?usage: launch_pp_node.sh <node_rank> [nnodes] [master_ip] [tp]}
NNODES=${2:-4}
MASTER_IP=${3:-10.0.7.18}
TP=${4:-1}
PP=$NNODES

MODEL=${MODEL:-/mnt/s3/fs2/weights/Qwen3.5-0.8B}
QUANT=${QUANT:-bf16}
PORT=${PORT:-8400}
REPO=${REPO:-/mnt/s3/fs2/repo/vllm-neuron/.claude/worktrees/qwen38-fp8-pp-integration}
VENV=/home/ubuntu/.venv-torch-neuronx-dev        # per-host, NOT on the shared fs
LOG=${LOG:-/mnt/s3/fs2/data/qwen38-fp8-blocker/pp_node${NODE_RANK}.log}

export PATH="$VENV/bin:$PATH"                    # neuronx-cc lives here
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_NEURON_ENABLE_QWEN3_5=1
# PP>1 skips EFA on its own; this only silences affinity discovery, which
# raises before the model is built.
export NEURON_SKIP_EFA_AFFINITY=1

if [ "$QUANT" = "fp8" ]; then
  # The HLO *entry boundary* cast. UNSAFE_FP8FNCAST (set by model_fp8 itself)
  # covers only the NKI-internal cast; without this, neuronx-cc rejects the
  # graph with "[NCC_EVRF051] Data type F8E4M3FN is not supported on
  # TRN1/TRN2". The flag NCC_EVRF051 recommends does not exist in neuronx-cc
  # 2.27.5334.0, and the driver-level --internal- spelling is accepted but is
  # a silent no-op; only this pass-through works.
  export NEURON_CC_FLAGS="--internal-hlo2tensorizer-options=--experimental-unsafe-fp8e4m3fn-as-fp8e4m3${NEURON_CC_FLAGS:+ $NEURON_CC_FLAGS}"
fi

ARGS=(
  "$MODEL"
  -pp "$PP" -tp "$TP"
  --nnodes "$NNODES" --node-rank "$NODE_RANK"
  --master-addr "$MASTER_IP" --master-port 29502
  # 2048 because the released checkpoints are multimodal wrappers and
  # platform.py synthesizes a vision_neuron_config whose
  # vision_attention_block_size is 2048; a smaller largest bucket is rejected.
  --max-model-len 2048 --max-num-seqs 1 --max-num-batched-tokens 2048
  --block-size 32 --num-gpu-blocks-override 128
  --gpu-memory-utilization 0.4
  --no-async-scheduling --no-enable-prefix-caching
  # One prefill bucket. Left to itself the runner compiles five, and every
  # extra NEFF competes for the same HBM the weights and KV pool already hold.
  --additional-config "{\"neuron_config\":{\"quantization\":\"$QUANT\",\"on_device_sampling_config\":null,\"num_batched_tokens_buckets\":[2048],\"num_seqs_buckets\":[1]}}"
)
[ "$NODE_RANK" -eq 0 ] && ARGS+=(--port "$PORT") || ARGS+=(--headless)

mkdir -p "$(dirname "$LOG")"
echo "node_rank=$NODE_RANK nnodes=$NNODES pp=$PP tp=$TP master=$MASTER_IP -> $LOG"
exec vllm serve "${ARGS[@]}" 2>&1 | tee "$LOG"
