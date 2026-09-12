#!/bin/bash
# Depth ladder for the full-model -> layers gap (tier 1).
#
#   ./sweep_stack_depth.sh [context] [outdir]
#
# A single-layer probe number cannot be multiplied by 64: roughly half of a
# 4-layer probe is per-call overhead that does not repeat per layer. The only
# way to recover a marginal per-layer cost is to run several depths and fit
#
#     latency(L) = fixed + per_layer * L
#
# then use the slope. This sweep provides the points for that fit, plus the
# embedding/lm_head probes needed to account for the work outside the layers.
set -euo pipefail

CTX=${1:-2048}
OUT=${2:-/mnt/s3/fs2/data/qwen38-tier1-depth}
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV=/home/ubuntu/.venv-torch-neuronx-dev

export PATH="$VENV/bin:$PATH"
export NEURON_SKIP_EFA_AFFINITY=1
export TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT=${TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT:-7200}

mkdir -p "$OUT"

run() {  # run <tag> <args...>
  local tag=$1; shift
  if [ -f "$OUT/$tag/result.json" ]; then echo "=== $tag (cached) ==="; return; fi
  echo "=== $tag ==="
  "$VENV/bin/python" "$REPO/tools/qwen3_5/profile_decode_layers.py" \
    --context "$CTX" --capacity-rows 8 --warmup 8 --steps 32 \
    --output "$OUT/$tag" "$@" > "$OUT/$tag.log" 2>&1 \
    || echo "FAILED: $tag (see $OUT/$tag.log)"
}

# The ladder. Depth is what the fit needs; batch 8 is the configuration the
# serving comparison is made at, batch 1 is carried at the ends only so the
# fixed/marginal split can be checked for batch dependence.
for L in 4 16 32 64; do
  run "stack$L-b8" --probe stack --layers "$L" --batch 8
done
for L in 4 64; do
  run "stack$L-b1" --probe stack --layers "$L" --batch 1
done

# Work outside the layers. head-tail is embedding + final norm + lm_head;
# decoder-head is the 64 layers + final norm + lm_head. The difference against
# head-tail isolates the embedding, and against stack64 isolates norm+lm_head.
for B in 1 8; do
  run "headtail-b$B" --probe head-tail --batch "$B"
  run "decoderhead64-b$B" --probe decoder-head --layers 64 --batch "$B"
done

echo "=== done -> $OUT ==="
