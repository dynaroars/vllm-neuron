#!/bin/bash
# Serve Qwen3.8-27B FP8 on one trn2.3xlarge at TP=4, PP=1.
#
#   ./serve_27b_fp8_tp4_bench.sh [port]
#   SINGLE_REQUEST=1 ./serve_27b_fp8_tp4_bench.sh [port]
#
#   BENCH_PRESET=decode-29.65 ./serve_27b_fp8_tp4_bench.sh [port]
#   QWEN_DECODE_NKILIB_ROOT=/path/to/overlay BENCH_PRESET=decode-mlp-bindings ./serve_27b_fp8_tp4_bench.sh [port]
#   QWEN_DECODE_NKILIB_ROOT=/path/to/overlay BENCH_PRESET=decode-lookahead ./serve_27b_fp8_tp4_bench.sh [port]
#
# The default admits eight active sequences for the throughput sweep.
# SINGLE_REQUEST admits one active sequence and queues additional requests.
# It keeps the 4096-token context and uses 1024- and 4096-token prefill graphs.
#
# The load-bearing environment is identical and is explained at length in
# serve_27b_fp8_tp4.sh: PATH carries neuronx-cc, NEURON_CC_FLAGS carries the
# hlo2tensorizer e4m3fn entry cast, PYTHONPATH pins this checkout over the
# editable install, and VLLM_NEURON_ENABLE_QWEN3_5 opens the registry gate.
set -euo pipefail

single_request=${SINGLE_REQUEST:-0}
decode_layout=''
case ${BENCH_PRESET:-default} in
  default) ;;
  decode-29.65|decode-mlp-bindings|decode-prepared-metadata|decode-lookahead)
    single_request=1
    decode_layout=',"qwen_gdn_output_tile_size":512,"qwen_gdn_direct_pages":true,"qwen_prepack_qkv":true'
    MODEL=${MODEL:-/mnt/s3/fs1/weights/Qwen3.8-27B-FP8}
    VENV=${VENV:-/opt/aws_neuronx_venv_torch_neuronx_2_14_0}
    LOG=${LOG:-./qwen-${BENCH_PRESET}.log}
    if [[ $BENCH_PRESET == decode-prepared-metadata || $BENCH_PRESET == decode-lookahead ]]; then
      decode_layout+=',"reuse_single_token_metadata":true'
    fi
    if [[ $BENCH_PRESET == decode-lookahead ]]; then
      # On-device sampling, the single-page GatedDeltaNet decode graph, direct
      # executor dispatch and the one-step decode lookahead (direct_decode.py):
      # the next decode step is queued on the device behind each step.
      # Staged lookahead inputs: the next steps' small inputs are uploaded in one
      # batch per KV block, so decode graphs run back to back (~26.0 -> ~24.1 ms/token).
      decode_layout+=',"qwen_gdn_single_page_decode":true,"qwen_gdn_static_page_read":true,"direct_decode_dispatch":true,"decode_lookahead":true,"decode_lookahead_stage_steps":32'
      ODS_CONFIG=${ODS_CONFIG:-'{"max_top_k":256}'}
    fi
    if [[ $BENCH_PRESET != decode-29.65 ]]; then
      : "${QWEN_DECODE_NKILIB_ROOT:?Set QWEN_DECODE_NKILIB_ROOT to the directory containing the patched nkilib package}"
      if [[ ! -f "$QWEN_DECODE_NKILIB_ROOT/nkilib/__init__.py" ]]; then
        echo "Missing nkilib package under $QWEN_DECODE_NKILIB_ROOT" >&2
        exit 2
      fi
      export PYTHONPATH="$QWEN_DECODE_NKILIB_ROOT${PYTHONPATH:+:$PYTHONPATH}"
      export NKI_TRACE_CACHE_ROOTS="$QWEN_DECODE_NKILIB_ROOT${NKI_TRACE_CACHE_ROOTS:+:$NKI_TRACE_CACHE_ROOTS}"
      export TORCH_NEURONX_CACHE_IMMUTABLE_WEIGHTS=1
    fi
    export VLLM_USE_V2_MODEL_RUNNER=0
    ;;
  *) echo "Unknown BENCH_PRESET: $BENCH_PRESET" >&2; exit 2 ;;
esac

PORT=${1:-8300}
MODEL=${MODEL:-/mnt/s3/fs2/weights/Qwen3.8-27B-FP8}
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV=${VENV:-/home/ubuntu/.venv-torch-neuronx-dev}
LOG=${LOG:-/mnt/s3/fs2/data/qwen38-tp4-pp1-bench/serve.log}

export PATH="$VENV/bin:$PATH"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
if [[ ${BENCH_PRESET:-} == decode-mlp-bindings || ${BENCH_PRESET:-} == decode-prepared-metadata || ${BENCH_PRESET:-} == decode-lookahead ]]; then
  if ! python -c 'from torch_neuronx.neuron_dynamo_backend.executor import MIN_BULK_WEIGHT_COUNT'; then
    echo "The $BENCH_PRESET preset requires the pinned TorchNeuron bulk weight-binding patch." >&2
    exit 2
  fi
fi
export NEURON_SKIP_EFA_AFFINITY=1
export VLLM_NEURON_ENABLE_QWEN3_5=1
export NEURON_CC_FLAGS="--internal-hlo2tensorizer-options=--experimental-unsafe-fp8e4m3fn-as-fp8e4m3${NEURON_CC_FLAGS:+ $NEURON_CC_FLAGS}"
# A 4096-token prefill graph for a 27B can take well over 20 minutes. Native's
# default cache-lock timeout would expire mid-compile, be treated as a stale
# lock, and start duplicate compilations on the other three TP ranks.
export TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT=${TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT:-7200}

mkdir -p "$(dirname "$LOG")"
echo "model=$MODEL repo=$REPO tp=4 pp=1 port=$PORT -> $LOG"

# One prefill bucket and one batch bucket. Left to itself the runner compiles
# a ladder of five, and every extra NEFF competes for the same HBM the weights
# and the KV pool already hold -- which is how a 27B at TP=4 fails to *load*
# its smallest graph with NRT_RESOURCE rather than failing to compile.
# SEQS_BUCKETS is the decode batch ladder. It defaults to a single bucket of 8
# because that is what a throughput sweep needs -- but note what a single
# bucket costs a *latency* measurement: with only an 8 bucket, one in-flight
# request is padded to 8 rows and pays the batch-8 decode cost. Measured
# 2026-09-12 on this server: 814.8 ms per token at concurrency 1 against
# 818.1 ms at concurrency 8 -- indistinguishable, because both ran the same
# graph, and wrong by ~4x against the real batch-1 cost. To measure batch 1
# honestly it needs its own bucket: SEQS_BUCKETS='[1,8]'.
SEQS_BUCKETS=${SEQS_BUCKETS:-'[8]'}

# TOKENS_BUCKETS is the prefill ladder, and it has the same shape of trap as
# SEQS_BUCKETS: a prompt is padded up to the smallest bucket that fits, and
# then the graph computes the whole bucket. With a single 4096 bucket every
# prompt costs a 4096-token prefill no matter how short it is. Measured
# 2026-09-12: TTFT for a 1024-token prompt was 2.75 s in every run, to three
# decimals, across four separate servers -- invariant because the work is
# invariant. That is 372 effective tok/s for the prompt against ~1489 tok/s
# for the tokens actually computed.
#
# Each extra bucket is another NEFF competing for the same HBM as the weights
# and the KV pool, which is the reason the default is a single bucket. Add the
# small one when short prompts matter and there is headroom.
TOKENS_BUCKETS=${TOKENS_BUCKETS:-'[4096]'}
MAX_BATCHED_TOKENS=${MAX_BATCHED_TOKENS:-4096}
max_seqs=8
optimize_single_request=false
cli=(vllm)
extra_args=()
if [[ -n ${BIND_HOST:-} ]]; then
  extra_args+=(--host "$BIND_HOST")
fi
# EXTRA_SERVE_ARGS: further vLLM serve flags, e.g. "--max-logprobs 0".
if [[ -n ${EXTRA_SERVE_ARGS:-} ]]; then
  read -r -a extra_serve <<< "$EXTRA_SERVE_ARGS"
  extra_args+=("${extra_serve[@]}")
fi
case $single_request in
  0) ;;
  1)
    max_seqs=1
    optimize_single_request=true
    cli=(python -m vllm.entrypoints.cli.main)
    SEQS_BUCKETS='[1]'
    TOKENS_BUCKETS=${PREFILL_BUCKETS:-'[1024,4096]'}
    MAX_BATCHED_TOKENS=${PREFILL_MAX_TOKENS:-4096}
    extra_args+=(--optimization-level 1)
    ;;
  *) echo 'SINGLE_REQUEST must be 0 or 1' >&2; exit 2 ;;
esac

# ASYNC=1 overlaps host scheduling/output processing with device execution.
# The runner requires on-device sampling for it (set ODS_CONFIG).
sched_flag=--no-async-scheduling
if [[ ${ASYNC:-0} == 1 ]]; then
  sched_flag=--async-scheduling
fi

NEURON_CONFIG='{"neuron_config":{
  "quantization":"fp8",
  "on_device_sampling_config":'"${ODS_CONFIG:-null}"',
  "optimize_single_request_decode":'$optimize_single_request',
  "num_batched_tokens_buckets":'"$TOKENS_BUCKETS"',
  "num_seqs_buckets":'"${SEQS_BUCKETS}${decode_layout}${EXTRA_NEURON_CONFIG:-}"'
}}'

# 72 blocks. Do NOT compute this as max_num_seqs x max_model_len / block_size:
# that arithmetic assumes a flat KV pool and this model does not have one. It
# is hybrid -- 16 full-attention layers plus 48 GDN layers -- so vLLM unifies
# the pages into four groups with per-group block sizes [4096, 4096, 4096, 800]
# and a single request addresses [1, 1, 1, 6] = 9 blocks, not 128. Eight
# sequences therefore address 72, and the runner says so in a warning.
#
# The excess is not merely wasted, it is fatal: every block is allocated on all
# 16 pools, so an override of 1024 reserved a 12.50 GiB KV pool out of the
# 14.71 GiB left after weights and the first graph load then died with
# "Failed to allocate DEVICE memory (838860800 bytes) ... ret=-12".
#
# --gpu-memory-utilization *reserves* on Neuron rather than capping: FP8
# weights are ~9 GiB of each core's 24, and 16 full-attention layers x 32768
# tokens x 1 KiB/token is another ~0.5 GiB, so 0.5 covers both with ~12 GiB
# left for the graphs.
exec "${cli[@]}" serve "$MODEL" \
  -tp 4 \
  --port "$PORT" \
  --max-model-len 4096 \
  --max-num-seqs "$max_seqs" \
  --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
  --block-size 32 \
  --num-gpu-blocks-override 72 \
  --gpu-memory-utilization 0.5 \
  "$sched_flag" \
  --no-enable-prefix-caching \
  "${extra_args[@]}" \
  --additional-config "$NEURON_CONFIG" \
  2>&1 | tee "$LOG"
