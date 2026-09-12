#!/bin/bash
# Two controls the tier-1 comparison needs, and one profile it is missing.
#
#   ./sweep_tier1_controls.sh
#
# 1. Context. The depth ladder runs at context 2048; the serving benchmark it
#    is compared against runs at max_model_len 4096. The 48 GDN layers do not
#    care -- their state is fixed size -- but an attention layer gathers the
#    whole *addressable* window every step, so the 16 of them do. Running one
#    4-layer stack (3 GDN + 1 attention) at both contexts prices that
#    difference instead of assuming it away.
#
# 2. A post-fix batch-1 GDN profile. The weight re-read shows up at batch 8
#    (1.90x) and not at batch 1 (1.01x) -- but the batch-1 capture predates the
#    decode-conv fix, so that contrast confounds batch with build. This
#    captures batch 1 on the current build so the pair is matched.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV=/home/ubuntu/.venv-torch-neuronx-dev
OUT=${OUT:-/mnt/s3/fs2/data/qwen38-tier1-controls}

export PATH="$VENV/bin:$PATH"
export NEURON_SKIP_EFA_AFFINITY=1
export TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT=${TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT:-7200}

mkdir -p "$OUT"

echo "=== context control: stack4 at 4096 (ladder ran at 2048) ==="
"$VENV/bin/python" "$REPO/tools/qwen3_5/profile_decode_layers.py" \
  --probe stack --layers 4 --batch 8 --context 4096 --capacity-rows 8 \
  --warmup 8 --steps 32 --output "$OUT/stack4-b8-ctx4096" \
  > "$OUT/stack4-b8-ctx4096.log" 2>&1 || echo "FAILED: context control"

echo "=== matched batch-1 GDN profile on the current build ==="
DEBUG=1 "$REPO/tools/qwen3_5/profile_batch_traffic.sh" gdn 1 4096 "$OUT/traffic" \
  > "$OUT/gdn-b1-capture.log" 2>&1 || echo "FAILED: gdn b1 capture"

echo "=== done -> $OUT ==="
