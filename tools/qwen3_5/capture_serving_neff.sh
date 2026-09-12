#!/bin/bash
# Device time of the *serving* decode graph, measured rather than inferred.
#
#   ./capture_serving_neff.sh [port] [outdir]
#
# The tier-1 gap -- what a serving step costs beyond the model it runs -- is a
# subtraction, and a subtraction is only as good as the number being taken
# away. Estimating the device side from layer probes requires assuming a probe
# stack resembles the serving graph. This does not assume it: it starts the
# real server under NRT inspect, which dumps every NEFF the runtime loads, then
# replays the decode NEFFs standalone and reads their execution time.
#
# Two traps, both previously paid for:
#
#  * `neuron-explorer capture` on a TP=4 NEFF exits 0 and writes nothing unless
#    told the collective topology. The four flags below are not optional.
#  * The runtime loads several NEFFs; the interesting one is not the first or
#    the largest by filename order. They are listed by size so the decode
#    graphs can be told from the small auxiliary ones.
set -euo pipefail

PORT=${1:-8317}
OUT=${2:-/mnt/s3/fs2/data/qwen38-serving-neff}
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV=/home/ubuntu/.venv-torch-neuronx-dev

export PATH="$VENV/bin:$PATH"
export NEURON_RT_INSPECT_ENABLE=1
export NEURON_RT_INSPECT_DEVICE_PROFILE=1
export NEURON_RT_INSPECT_SYSTEM_PROFILE=0
export NEURON_RT_INSPECT_OUTPUT_DIR="$OUT/inspect"
export SEQS_BUCKETS=${SEQS_BUCKETS:-'[1,8]'}
export TOKENS_BUCKETS=${TOKENS_BUCKETS:-'[1024,4096]'}
export LOG="$OUT/serve.log"

mkdir -p "$OUT/inspect"
echo "=== starting server on $PORT under NRT inspect -> $OUT ==="
setsid nohup "$REPO/tools/qwen3_5/serve_27b_fp8_tp4_bench.sh" "$PORT" \
  > "$OUT/launch.out" 2>&1 < /dev/null &
echo $! > "$OUT/server.pid"

for i in $(seq 1 180); do
  if curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null 2>&1; then
    echo "server ready after ${i}0s"; break
  fi
  sleep 10
done

# Drive a decode at each batch so both decode NEFFs are loaded and executed.
echo "=== driving decode at concurrency 1 and 8 ==="
"$VENV/bin/python" "$REPO/tools/qwen3_5/benchmark_throughput.py" \
  --url "http://127.0.0.1:$PORT" --output "$OUT/bench" \
  --input-lens 1024 --output-len 64 --requests 8 --concurrency 1 8 \
  > "$OUT/bench.log" 2>&1 || echo "bench FAILED, see $OUT/bench.log"

echo "=== NEFFs dumped (by size) ==="
find "$OUT/inspect" -name "*.neff" -printf "%s %p\n" | sort -rn | head -12
echo
echo "Next: replay one with"
echo "  neuron-explorer capture -n <neff> -s $OUT/decode.ntff \\"
echo "    --collectives-worker-start-id=0 --collectives-worker-count=4 -r 4 -i 0"
