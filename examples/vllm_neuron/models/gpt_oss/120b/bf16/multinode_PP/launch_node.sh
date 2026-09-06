#!/bin/bash
# gpt-oss-120b BF16 across N instances with pipeline parallelism — one stage
# per host, tensor-parallel within each stage.
#
#   ./launch_node.sh <node_rank> [nnodes] [master_ip] [tp]
#
# Run node_rank=0 on the leader (it serves the OpenAI API) and 1..N-1 on each
# follower (headless). Every node needs the same nnodes/master_ip.
#
# Unlike the other gpt-oss examples here, this one exists because the model
# does not fit otherwise: ~247 GiB of bf16 weights (after the 2880->3072
# padding in gpt_oss/config.py) fit on no single trn2.3xlarge (96 GB) at any
# tensor-parallel degree. Four hosts give 384 GiB. gpt-oss-20b, at ~47 GiB,
# DOES fit on one host — use ../../../20b/ and do not reach for a pipeline.
#
# MXFP4 is Trn3-only (gpt_oss/factory.py raises on Trn2) and has no
# stage-partitioned implementation, so pipeline parallelism requires bf16. The
# published checkpoint is MXFP4 and is consumed directly — weight_loaders_bf16
# dequantizes it at load, so no offline conversion is needed.

set -euo pipefail

NODE_RANK=${1:?usage: launch_node.sh <node_rank> [nnodes] [master_ip] [tp]}
NNODES=${2:-4}
MASTER_IP=${3:-127.0.0.1}
TP=${4:-4}
PP=$NNODES

MODEL_ID="${MODEL_ID:-openai/gpt-oss-120b}"
PORT="${PORT:-8300}"
MASTER_PORT="${MASTER_PORT:-29501}"

# gpt-oss-120b cold compile is large and every stage compiles independently.
export VLLM_NEURON_COMPILATION_TIMEOUT="${VLLM_NEURON_COMPILATION_TIMEOUT:-5400}"
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS="${VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS:-1800}"
# Pipeline parallelism skips EFA discovery on its own; this covers hosts with
# no EFA at all, where the affinity lookup raises before the model is built.
export NEURON_SKIP_EFA_AFFINITY="${NEURON_SKIP_EFA_AFFINITY:-1}"

# Do NOT set NEURON_VISIBLE_DEVICES to a shifted window. Cores are addressed by
# stage-local rank, so each node's window must start at core 0 — the default.

ARGS=(
  --model "$MODEL_ID"
  -pp "$PP" -tp "$TP"
  --nnodes "$NNODES" --node-rank "$NODE_RANK"
  --master-addr "$MASTER_IP" --master-port "$MASTER_PORT"
  --dtype bfloat16
  --hf-overrides '{"quantization_config": {}}'
  --max-model-len 4096
  --max-num-batched-tokens 4096
  --max-num-seqs 4
  # Utilization RESERVES HBM for weights+KV; whatever is left is all the decode
  # NEFF has to load into. At TP=4 x PP=4 weights alone are ~15.4 of each
  # core's 24 GiB, so >= ~0.65 is needed just to hold them and every point above
  # that comes out of the graph's headroom. 0.70 leaves ~7.2 GiB/core, which
  # loads. If NRT reports "Failed to load model with collectives, Failed to
  # allocate resource" (NRT_RESOURCE), lower max-model-len/buckets and
  # max-num-seqs — raising utilization makes it worse.
  --gpu-memory-utilization 0.70
  # Required: earlier stages learn each step's sampled tokens from the
  # scheduler, which upstream only populates under synchronous scheduling.
  --no-async-scheduling
  --no-enable-prefix-caching
  # on_device_sampling_config=null: on-device top-k at TP>1 currently hits a
  # missing torch_to_nki_dtype import in functional/topk.py and
  # all_gather_tensor(gather_dim=-1) in functional/sampling.py. Sampling runs
  # host-side on the last stage until those are fixed.
  --additional-config '{
      "neuron_config": {
          "quantization": "bf16",
          "on_device_sampling_config": null,
          "kv_segment_size_buckets": [4096],
          "num_batched_tokens_buckets": [4096],
          "num_seqs_buckets": [4]
      }
  }'
)
[ "$NODE_RANK" -eq 0 ] && ARGS+=(--port "$PORT") || ARGS+=(--headless)

echo "node_rank=$NODE_RANK nnodes=$NNODES pp=$PP tp=$TP master=$MASTER_IP:$MASTER_PORT"
exec vllm serve "${ARGS[@]}"
