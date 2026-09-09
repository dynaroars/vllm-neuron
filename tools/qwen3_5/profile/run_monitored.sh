#!/bin/bash
# Run a steady single-stream decode with neuron-monitor sampling alongside it.
#
#   run_monitored.sh <outdir> <output_len> [extra benchmark args...]
#
# neuron-monitor is the low-perturbation instrument here: it reads NRT's own
# counters rather than instrumenting the graph, so it answers "how much of the
# inter-token interval was the device actually executing" without changing the
# interval it is measuring. --skip-warmup is deliberate; the caller warms first,
# and a warmup inside the measured window would pollute the counters.
set -uo pipefail

OUT=$1; shift
LEN=$1; shift

VENV=/home/ubuntu/.venv-torch-neuronx-dev
REPO=/mnt/s3/fs2/repo/vllm-neuron/.claude/worktrees/qwen38-tp4-pp1-bench
CFG=/home/ubuntu/.claude/jobs/72202b33/tmp/nmon.json

rm -rf "$OUT"; mkdir -p "$OUT"

neuron-monitor -c "$CFG" > "$OUT/nmon.jsonl" 2>/dev/null &
MON=$!
sleep 2

PATH="$VENV/bin:$PATH" "$VENV/bin/python" "$REPO/tools/qwen3_5/benchmark_throughput.py" \
  --url http://127.0.0.1:8300 \
  --model /mnt/s3/fs2/weights/Qwen3.8-27B-FP8 \
  --output "$OUT/bench" \
  --concurrency 1 --output-len "$LEN" --skip-warmup "$@" \
  > "$OUT/bench.out" 2>&1
RC=$?

sleep 2
kill "$MON" 2>/dev/null
wait "$MON" 2>/dev/null

echo "benchmark rc=$RC"
tail -2 "$OUT/bench.out"
echo "--- neuron-monitor ---"
python3 /home/ubuntu/.claude/jobs/72202b33/tmp/nmon.py < "$OUT/nmon.jsonl"
