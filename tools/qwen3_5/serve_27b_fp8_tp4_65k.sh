#!/bin/bash
# Serve Qwen3.8-27B FP8 on ONE trn2.3xlarge at TP=4, PP=1, with a 65536-token
# context window.
#
#   ./serve_27b_fp8_tp4_65k.sh [port]
#   BLOCKS="" ./serve_27b_fp8_tp4_65k.sh   # probe: let vLLM size the KV pool
#
# Batch 4, not 8. The budget is physical, not the reservation: each core holds
# 9.3 GiB of FP8 weights out of 24, and at 65536 tokens the KV cost is
#
#   16 full-attention layers x 2 (K,V) x 1 KV head x 256 head_dim x 2 B
#     = 16 KiB per token per core, so 1.00 GiB per sequence
#   + 37.5 MiB per sequence of GDN recurrent state, which does NOT grow with
#     the context window -- 48 of the 64 layers are GDN and cost the same at
#     65536 as at 4096.
#
# That is ~1.04 GiB per sequence: batch 4 spends 4.15 GiB and leaves ~10.5 GiB
# of real HBM for the graphs, close to the 13.8 GiB the 4096-token run had.
# Batch 8 would spend 8.29 GiB and leave 6.4 GiB, and ~6 GiB is the amount
# that has already failed to load a long decode graph on this hardware.
#
# The environment gates are identical to serve_27b_fp8_tp4.sh and explained
# there.
set -euo pipefail

PORT=${1:-8300}
MODEL=${MODEL:-/mnt/s3/fs2/weights/Qwen3.8-27B-FP8}
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV=/home/ubuntu/.venv-torch-neuronx-dev
LOG=${LOG:-/mnt/s3/fs2/data/qwen38-tp4-pp1-65k/serve.log}

# Blocks per request are NOT max_model_len/block_size, and they are not what
# the 4096-token run's geometry would suggest either. Measured here by probing
# with BLOCKS="" and reading the runner back:
#
#   per_group             [65536, 65536, 65536, 800]
#   max_num_blocks_per_req [1, 1, 1, 82]      = 85 blocks per request
#
# The full-attention groups' block size scales with max_model_len, so each
# holds one block per request no matter the window; the GDN group is the one
# that grows in block count. Batch 4 therefore addresses 340, and the pool
# comes out at 4.17 GiB -- against 4.15 GiB predicted from first principles,
# which is the cross-check that the KV model above is right.
#
# Set BLOCKS="" to re-probe on any config change rather than trusting this.
CTX=${CTX:-65536}
SEQS=${SEQS:-1}
# vLLM leaves --host unset by default, which binds loopback only. Serving a
# remote client (this model is usually reached from another host) needs an
# explicit bind address.
HOST=${HOST:-0.0.0.0}
# OpenAI tool calling. Without both flags the server rejects
# `tool_choice: auto` with a 400. The parser must match the chat template:
# this checkpoint emits Qwen3-Coder XML, not hermes JSON.
TOOL_PARSER=${TOOL_PARSER:-qwen3_xml}
# Moves the thinking trace out of `content`; off by default because it
# changes the response shape clients parse.
REASONING_PARSER=${REASONING_PARSER:-}
# Size the reservation to what weights + KV ACTUALLY use, not generously.
# gpu-memory-utilization reserves, and the decode NEFF loads into what is
# left, so every reserved-but-unused GiB is taken directly from the graph.
# batch 2 at 0.58 reserved 13.92 GiB against 11.4 GiB really used and the
# 65536-context decode graph then failed to load with
# "Failed to load model with collectives, Failed to allocate resource".
# weights 9.3 + KV (batch x 1.04) is the number to cover.
GMU=${GMU:-0.44}
# 85 blocks per request, measured above.
BLOCKS=${BLOCKS-}
# PROFILE=1 only *arms* the Neuron NRT profiler. NeuronProfiler is constructed
# lazily on the first /start_profile (neuron_worker.py:_create_profiler), so an
# armed server that is never told to start runs exactly the same workload as an
# unarmed one. That is what lets a clean unprofiled baseline and a profiled
# trace come from a single cold start with no configuration difference between
# them -- which matters, because the whole question is how much of the step the
# profiler itself adds.
# PROFILE=2 instead enables NRT's own inspect capture via environment.
# Use this one. PROFILE=1 (the in-server /start_profile hook) does NOT work on
# this stack: NeuronProfiler calls torch.classes.neuron.Runtime(), which is not
# registered in torch-neuronx 2.34 -- the worker logs "Failed to start
# profiler: Tried to instantiate class 'neuron.Runtime', but it does not
# exist", the API still answers 200 OK, and you get an empty output directory
# and a silently unprofiled run.
#
# The trace is a ring buffer (SYS_TRACE_MAX_EVENTS_PER_NC), so what survives is
# the most recent activity: warm the server, decode briefly, then stop, and the
# retained events are the decode steps rather than the startup compile.
# EVENT_FILTER_NC=0 keeps this to one core's events.
PROFILE=${PROFILE:-0}
PROFILE_DIR=${PROFILE_DIR:-/mnt/s3/fs2/data/qwen38-decode-profile/nrt}
PROFILE_DEVICE=${PROFILE_DEVICE:-1}
PROFILE_SYSTEM=${PROFILE_SYSTEM:-1}
ODS=${ODS:-0}

export PATH="$VENV/bin:$PATH"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export NEURON_SKIP_EFA_AFFINITY=1
export VLLM_NEURON_ENABLE_QWEN3_5=1
export NEURON_CC_FLAGS="--internal-hlo2tensorizer-options=--experimental-unsafe-fp8e4m3fn-as-fp8e4m3${NEURON_CC_FLAGS:+ $NEURON_CC_FLAGS}"
export TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT=${TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT:-14400}

if [ "$PROFILE" = "2" ]; then
  mkdir -p "$PROFILE_DIR"
  export NEURON_RT_INSPECT_ENABLE=1
  export NEURON_RT_INSPECT_OUTPUT_DIR="$PROFILE_DIR"
  export NEURON_RT_INSPECT_DEVICE_PROFILE="$PROFILE_DEVICE"
  export NEURON_RT_INSPECT_SYSTEM_PROFILE="$PROFILE_SYSTEM"
  export NEURON_RT_INSPECT_CPU_UTIL=1
  # Do NOT set NEURON_RT_INSPECT_EVENT_FILTER_NC. Each TP worker is a separate
  # process with exactly one visible NeuronCore, and the filter is expressed in
  # the process's own visible numbering -- so pinning it to 0 is valid only in
  # rank 0 and kills every other rank at startup with
  # "Requested capture for NC 0, but it is not visible". Unset, each process
  # captures the one core it owns, which is what was wanted anyway.
  export NEURON_RT_INSPECT_SYS_TRACE_MAX_EVENTS_PER_NC=${NEURON_RT_INSPECT_SYS_TRACE_MAX_EVENTS_PER_NC:-2000000}
fi

mkdir -p "$(dirname "$LOG")"
echo "model=$MODEL repo=$REPO tp=4 pp=1 ctx=$CTX batch=$SEQS blocks=${BLOCKS:-auto} port=$PORT -> $LOG"

# decode_context_length_buckets is deliberately NOT set. Unset compiles one
# decode graph per batch bucket at max_model_len (neuron_worker.py:1834);
# setting it compiles the cartesian product of batch buckets x (context
# buckets + the max_model_len fallback), which at this context length is how a
# cold start turns into several hours. The cost of leaving it unset is that
# every decode step -- even a short one -- runs the 65536-context graph.
#
# Prefill is chunked: max_num_batched_tokens 4096 against a 65536 window means
# a full-length prompt is 16 sequential segments, so no 65536-token prefill
# graph is ever built. kv_segment_size_buckets must equal
# num_batched_tokens_buckets for the segmented kernel.
NEURON_CONFIG='{"neuron_config":{
  "quantization":"fp8",
  "on_device_sampling_config":ODS_PLACEHOLDER,
  "num_batched_tokens_buckets":[4096],
  "kv_segment_size_buckets":[4096],
  "num_seqs_buckets":[SEQS_PLACEHOLDER]
}}'
NEURON_CONFIG=${NEURON_CONFIG/SEQS_PLACEHOLDER/$SEQS}

# ODS=1 moves sampling onto the device. With a greedy benchmark the outputs are
# unchanged, which is what makes this a clean A/B: the only thing that goes away
# is shipping a 248320-wide logits row to the host and synchronising on it once
# per token. If the decode step is dominated by that host round-trip rather than
# by compute, this is where it shows up.
if [ "$ODS" = "1" ]; then
  NEURON_CONFIG=${NEURON_CONFIG/ODS_PLACEHOLDER/'{"all_greedy":true}'}
else
  NEURON_CONFIG=${NEURON_CONFIG/ODS_PLACEHOLDER/null}
fi

if [ "$PROFILE" = "1" ]; then
  mkdir -p "$PROFILE_DIR"
  # The "cuda" profiler kind is reinterpreted as Neuron NRT profiling here, and
  # only local_rank 0 participates (_should_profile). One core's view is the
  # right view: the four TP ranks run the same graph, and a collective appears
  # on rank 0 as the time it spends waiting for the other three.
  #
  # Merge into the neuron_config object -- both blocks live under the single
  # --additional-config argument, so this must happen before ARGS is built.
  NEURON_CONFIG="${NEURON_CONFIG%\}},\"neuron_profiler\":{\"output_dir\":\"$PROFILE_DIR\"}}"
fi

ARGS=(
  "$MODEL"
  -tp 4
  --host "$HOST"
  --port "$PORT"
  --max-model-len "$CTX"
  --max-num-seqs "$SEQS"
  --max-num-batched-tokens 4096
  --block-size 32
  # Reserve weights (9.3) + KV (4.15) = ~13.5 GiB of each core's 24, leaving
  # the rest for the graphs. gpu-memory-utilization reserves rather than caps.
  --gpu-memory-utilization "$GMU"
  --no-async-scheduling
  --no-enable-prefix-caching
  --additional-config "$NEURON_CONFIG"
)
[ -n "$BLOCKS" ] && ARGS+=(--num-gpu-blocks-override "$BLOCKS")
[ "$PROFILE" = "1" ] && ARGS+=(--profiler-config '{"profiler":"cuda"}')
if [ -n "$TOOL_PARSER" ]; then
  ARGS+=(--enable-auto-tool-choice --tool-call-parser "$TOOL_PARSER")
fi
if [ -n "$REASONING_PARSER" ]; then
  ARGS+=(--reasoning-parser "$REASONING_PARSER")
fi

exec vllm serve "${ARGS[@]}" 2>&1 | tee "$LOG"
