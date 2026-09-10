#!/bin/bash
# Serve the tiny Qwen3.5 fixture, single host, at a chosen PP degree.
#
#   ./serve_tiny_pp.sh <pp> [port] [tp]
#
# The pipeline gate: run PP=1 and PP=4 over the same weights and require the
# same token IDs. Single host, so every rank shares a loopback address and one
# Neuron core window -- which is exactly why this rehearses the *partitioning*
# and not the multi-host transport. A cross-host run additionally needs the
# world and pp process groups to stay CPU-only, or torch-neuronx runs
# _neuron_runtime_setup over the world group and its barrier tries to cross
# hosts over EFA.
#
# Deterministic by construction: greedy sampling on CPU, one sequence, no
# prefix caching, synchronous scheduling.
#
# max-model-len is 2048 rather than something smaller because the released
# checkpoints are multimodal wrappers: platform.py synthesizes a
# vision_neuron_config whose vision_attention_block_size is 2048, and a
# smaller largest bucket is rejected ("Largest bucket (256) is smaller than
# vision_attention_block_size"). No vision tower is built -- this serves the
# text decoder -- but the bucket check still applies.
set -euo pipefail

PP=${1:?usage: serve_tiny_pp.sh <pp> [port] [tp]}
PORT=${2:-8300}
TP=${3:-1}

# One sequence slot by default, because the pipeline gate compares one
# sequence at a time. Raise SEQS to rehearse concurrent serving -- the
# compact-cache block lifecycle only has anything to do when a request can
# leave the input batch while another prefills.
SEQS=${SEQS:-1}
CTX=${CTX:-2048}
# 128 blocks is enough for one 2,048-token sequence. Concurrent slots need
# their own blocks in every hybrid group, and the per-group page sizes are a
# property of the checkpoint, so BLOCKS=auto hands the sizing to vLLM rather
# than guessing a number that silently starves a group.
BLOCKS=${BLOCKS:-128}

# The real 0.8B, not a synthetic fixture. It is the plan's "tiny real-weight
# fixture": 1.7 GiB, 24 layers with full attention at 3/7/11/15/19/23, so PP=4
# gives every stage six layers including one full-attention layer -- which
# every stage needs, since only full-attention metadata carries the
# prefill/decode split.
#
# A synthetic fixture is the harder path here, not the easier one: the
# generator's text-only config is rejected by vLLM (this model_type wants the
# multimodal wrapper config), and its --wrapper-config form then needs an
# image processor and a tokenizer the fixture has none of. The released
# checkpoint has all of it.
MODEL=${MODEL:-/mnt/s3/fs2/weights/Qwen3.5-0.8B}
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV=/home/ubuntu/.venv-torch-neuronx-dev
LOG=${LOG:-/mnt/s3/fs2/data/qwen38-fp8-blocker/qwen35_08b_pp${PP}_b${SEQS}.log}

export PATH="$VENV/bin:$PATH"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export NEURON_SKIP_EFA_AFFINITY=1
export VLLM_NEURON_ENABLE_QWEN3_5=1

mkdir -p "$(dirname "$LOG")"
echo "pp=$PP tp=$TP port=$PORT seqs=$SEQS ctx=$CTX blocks=$BLOCKS model=$MODEL -> $LOG"

ARGS=(
  "$MODEL"
  -pp "$PP" -tp "$TP"
  --port "$PORT"
  --max-model-len "$CTX"
  --max-num-seqs "$SEQS"
  --max-num-batched-tokens "$CTX"
  --block-size 32
  --gpu-memory-utilization 0.4
  --no-async-scheduling
  --no-enable-prefix-caching
  --additional-config '{"neuron_config":{"quantization":"bf16","on_device_sampling_config":null}}'
)
[ "$BLOCKS" = auto ] || ARGS+=(--num-gpu-blocks-override "$BLOCKS")

exec vllm serve "${ARGS[@]}" 2>&1 | tee "$LOG"
