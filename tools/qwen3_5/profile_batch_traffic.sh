#!/bin/bash
# Capture device traffic for one probe at one batch, via the NRT inspect path.
#
#   ./profile_batch_traffic.sh <probe> <batch> [context] [outdir]
#
# This installed runtime has no torch.classes.neuron.Runtime, so profiling goes
# through NEURON_RT_INSPECT_*. Those are read by the *worker* processes, so they
# must be exported before MPExecutor forks -- setting them inside the probe
# would be too late for the ranks that actually own the cores.
#
# Each of the 4 TP ranks writes its own NEFF/NTFF pair under a
# <instance>_pid_<pid> subdirectory. They are symmetric shards of one model, so
# one rank's traffic is the per-core figure; multiply by 4 for the device.
set -euo pipefail

PROBE=${1:?probe}
BATCH=${2:?batch}
CTX=${3:-4096}
OUT=${4:-/mnt/s3/fs2/data/qwen38-batch-traffic}/$PROBE-b$BATCH
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV=/home/ubuntu/.venv-torch-neuronx-dev

export PATH="$VENV/bin:$PATH"
export NEURON_SKIP_EFA_AFFINITY=1
export NEURON_RT_INSPECT_ENABLE=1
export NEURON_RT_INSPECT_DEVICE_PROFILE=1
export NEURON_RT_INSPECT_OUTPUT_DIR="$OUT/inspect"

rm -rf "$OUT"
mkdir -p "$OUT/inspect"

echo "=== $PROBE batch=$BATCH context=$CTX -> $OUT ==="
# Few steps: the inspect ring buffer keeps the last executions, and a long run
# only overwrites them with more of the same.
"$VENV/bin/python" "$REPO/tools/qwen3_5/profile_decode_layers.py" \
  --probe "$PROBE" --context "$CTX" --batch "$BATCH" --capacity-rows 8 \
  --warmup 4 --steps 4 --output "$OUT/probe" \
  > "$OUT/run.log" 2>&1 || { echo "probe FAILED, see $OUT/run.log"; exit 1; }

echo "--- captured artefacts ---"
find "$OUT/inspect" -name "*.neff" -o -name "*.ntff" | head -20
