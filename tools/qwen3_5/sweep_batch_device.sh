#!/bin/bash
# Device probe sweep: batch 1 vs batch 8, identical cache capacity and context.
#
#   ./sweep_batch_device.sh [context] [outdir]
#
# Every run allocates caches for --capacity-rows 8 regardless of the active
# batch, so a batch-1/batch-8 pair differs only in how many rows are live. That
# is what makes the pair a measurement of batching rather than of cache size.
#
# Each (probe, batch) is a distinct compiled NEFF, so this takes a while on a
# cold NEFF cache -- budget 10-20 minutes per configuration.
set -euo pipefail

CTX=${1:-4096}
OUT=${2:-/mnt/s3/fs2/data/qwen38-batch-device}
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV=/home/ubuntu/.venv-torch-neuronx-dev

export PATH="$VENV/bin:$PATH"
export NEURON_SKIP_EFA_AFFINITY=1
export TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT=${TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT:-7200}

mkdir -p "$OUT"

for probe in gdn attention; do
  for batch in 1 8; do
    tag="$probe-b$batch"
    echo "=== $tag (context=$CTX, capacity=8) ==="
    "$VENV/bin/python" "$REPO/tools/qwen3_5/profile_decode_layers.py" \
      --probe "$probe" \
      --context "$CTX" \
      --batch "$batch" \
      --capacity-rows 8 \
      --warmup 8 \
      --steps 32 \
      --output "$OUT/$tag" \
      > "$OUT/$tag.log" 2>&1 || echo "FAILED: $tag (see $OUT/$tag.log)"
    python3 - "$OUT/$tag/result.json" <<'PY' || true
import json, sys
try:
    r = json.load(open(sys.argv[1]))
except Exception as e:
    print(f"  no result: {e}"); raise SystemExit
print(f"  {r['probe']:<10} batch={r['batch']} mean={r['mean_ms']:.2f} ms "
      f"median={r['median_ms']:.2f} finite={r['finite']}")
PY
  done
done
echo "=== done -> $OUT ==="
