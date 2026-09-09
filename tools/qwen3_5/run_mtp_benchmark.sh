#!/bin/bash
# Benchmark MTP against no-MTP at TP=4, PP=1, and compare the two.
#
#   ./run_mtp_benchmark.sh [K] [port]
#
# Serves with speculation, benchmarks, stops; serves without, benchmarks,
# stops; then compares. Sequential and not concurrent, because this host has
# one Trainium2 device with 4 cores and a TP=4 serve needs all four -- two at
# once means the second dies with
# "Logical Neuron Core(s) not available ... (cores busy, ret=-16)", which
# reads like a driver fault rather than contention.
#
# For the same reason it waits for the device to be free before each serve:
# another agent's profiling job on this host will hold all four cores, and the
# failure is indistinguishable from a real one at a glance.
#
# Every setting is shared between the two runs except --speculative-config, so
# the difference in the numbers is MTP and nothing else, and the greedy token
# streams are directly comparable. compare_mtp_runs.py exits non-zero if they
# differ, because a faster run that drifts is not a faster run.
set -euo pipefail

K=${1:-2}
PORT=${2:-8300}
MODEL=${MODEL:-/mnt/s3/fs2/weights/Qwen3.5-0.8B}
TP=${TP:-4}
# Both of these pad to the single 2048-token prefill bucket the serve script
# compiles, so their prefill cost is identical and only the decode differs.
# That is deliberate -- MTP acts on decode -- but it makes the `total tok/s`
# column meaningless (it is padding accounting over identical computation).
# Read `output_tokens_per_s` and `tpot_mean_ms`, which is what
# compare_mtp_runs.py reports.
INPUT_LENS=${INPUT_LENS:-128,512}
# Long enough that the decode phase dominates and an acceptance rate has room
# to show up: at K=2 a fully-accepted step advances 3 tokens, so 64 output
# tokens is ~22 steps rather than a handful.
OUTPUT_LEN=${OUTPUT_LEN:-64}
REQUESTS=${REQUESTS:-4}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
VENV=/home/ubuntu/.venv-torch-neuronx-dev
RESULTS=${RESULTS:-/mnt/s3/fs2/data/qwen35-mtp/bench-$(basename "$MODEL")-tp${TP}}

export PATH="$VENV/bin:$PATH"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$RESULTS"

wait_for_device() {
  local waited=0
  while :; do
    local busy=""
    for link in /proc/[0-9]*/fd/*; do
      local pid=${link#/proc/}
      pid=${pid%%/*}
      if [[ "$(readlink -f "$link" 2>/dev/null)" == /dev/neuron* ]]; then
        busy="$pid"
        break
      fi
    done
    [[ -z "$busy" ]] && return 0
    if (( waited > 10800 )); then
      echo "device still held by pid $busy after 3h; giving up" >&2
      return 1
    fi
    echo "waiting for /dev/neuron* (held by pid $busy), ${waited}s so far"
    sleep 20
    waited=$(( waited + 20 ))
  done
}

serve_and_bench() {
  local spec=$1 label=$2
  local out="$RESULTS/$label"
  local log="$RESULTS/serve_$label.log"
  rm -rf "$out"

  wait_for_device
  echo "=== serving $label (K=$spec) ==="
  LOG="$log" TAG="$(basename "$MODEL")-tp${TP}-k${spec}" \
    "$HERE/serve_mtp_tp4.sh" "$PORT" "$spec" >/dev/null 2>&1 &
  local serve_pid=$!

  # Ready when the port answers /health. Also give up if the serve process
  # dies, so a startup failure is reported instead of waited out.
  local waited=0
  until curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; do
    if ! kill -0 "$serve_pid" 2>/dev/null; then
      echo "serve for $label exited during startup; see $log" >&2
      tail -40 "$log" >&2 || true
      return 1
    fi
    if (( waited > 5400 )); then
      echo "serve for $label did not become ready in 90m; see $log" >&2
      kill "$serve_pid" 2>/dev/null || true
      return 1
    fi
    sleep 10
    waited=$(( waited + 10 ))
  done
  echo "$label ready after ${waited}s (cold start incl. compile)"
  echo "$waited" > "$RESULTS/cold_start_seconds_$label.txt"

  python "$HERE/benchmark_throughput.py" \
    --url "http://127.0.0.1:${PORT}" \
    --model "$MODEL" \
    --output "$out" \
    --output-len "$OUTPUT_LEN" \
    --requests "$REQUESTS" \
    --input-lens ${INPUT_LENS//,/ } \
    --concurrency 1

  echo "=== stopping $label ==="
  kill "$serve_pid" 2>/dev/null || true
  stop_all_vllm
}

stop_all_vllm() {
  # Kill the engine and its workers, not just the launch command.
  #
  # A failed graph extraction leaves `VLLM::EngineCore` and its
  # `VLLM::Worker_TP*` children reparented to init and **still holding the
  # Neuron device**. Their cmdline is "VLLM::Worker_TP0", not
  # "vllm serve ...", so matching the launch command misses them entirely --
  # and the next TP=4 serve then waits forever for four cores nothing will
  # release. Observed exactly that between the two runs of this script.
  #
  # Patterns are built at runtime because a pkill whose pattern appears in the
  # invoking shell's own argv kills that shell too (seen as a bare exit 144).
  local serve_pat="vllm"$'\x20'"serve"
  local vllm_prefix="VLLM"$'\x3a\x3a'
  local pid cmd
  for round in TERM KILL; do
    for pid in $(
      pgrep -f "$serve_pat" 2>/dev/null
      pgrep -f "$vllm_prefix" 2>/dev/null
    ); do
      [[ "$pid" == "$$" ]] && continue
      cmd=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null)
      case "$cmd" in
        *run_mtp_benchmark.sh*|*pgrep*) continue ;;
      esac
      kill "-$round" "$pid" 2>/dev/null || true
    done
    sleep 10
  done
}

serve_and_bench "$K" "k${K}"
serve_and_bench 0 "k0"

python "$HERE/compare_mtp_runs.py" \
  --mtp "$RESULTS/k${K}" \
  --baseline "$RESULTS/k0" \
  --output "$RESULTS/comparison_k${K}.json"

echo "results in $RESULTS"
