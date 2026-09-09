#!/bin/bash
# Name the op behind an NCC_EMOD023, which the compiler will not.
#
#   KEEP_ARTIFACTS=1 TORCH_NEURONX_DEBUG_DIR=/tmp/art ./serve_mtp_tp4.sh 8300 2
#   ./name_lowering_failure.sh /tmp/art
#
# `hlo2penguin` reports only "Not all StableHLO ops are supported in HLO", and
# the driver classifies it as an Internal Compiler Error; `--verbose=info
# --logfile-verbose=debug` adds nothing. But `hlo_convert`, reading the same
# module, *does* emit a diagnostic naming the operation and -- because
# torch-neuronx preserves source locations -- the file and line that produced
# it. For example:
#
#   mhlo.dynamic_broadcast_in_dim ... -> tensor<1x?xi32>
#     at vllm_neuron/model/llama3/eagle3_model.py:65
#
# A `?` dimension is the usual answer: HLO has no dynamic shapes, so anything
# Dynamo left symbolic fails here. The fix is invariably to make the offending
# extent a Python int at its source.
set -uo pipefail

DIR=${1:?usage: name_lowering_failure.sh <TORCH_NEURONX_DEBUG_DIR>}
BINDIR=${BINDIR:-/home/ubuntu/.venv-torch-neuronx-dev/lib/python3.12/site-packages/neuronxcc/starfish/bin}
H2P="$BINDIR/hlo2penguin"
CONV="$BINDIR/hlo_convert"
WORK=${WORK:-$(mktemp -d)}

for m in $(find "$DIR/neuronx-cc" -name module.mlir 2>/dev/null | sort); do
  hash=$(basename "$(dirname "$m")")
  d="$WORK/$hash"; mkdir -p "$d"
  if ( cd "$d" && "$H2P" --input "$m" --out-dir ./ --output penguin.py --remat \
        --target-instance=trn2 --logical-nc-config=2 --verbose=error \
        --launch-directory="$d" --ml-dtypes-version=0.6.0 \
        --implicit-integer-downcast=all --modular-flow-mac-target=200000000000 \
        --partition --emit-tensor-level-dropout-ops --native-to-custom-softmax \
        --partitioner-opts='--transformer' >"$d/lower.log" 2>&1 ); then
    continue
  fi

  echo "=============================================================="
  echo "FAILS TO LOWER: $hash"
  echo "  $m"
  echo "--- what hlo_convert says about it ---"
  "$CONV" --input "$m" --input-type stablehlo --output-type stablehlo \
    --output "$d/text.mlir" 2>&1 |
    grep -iE 'error|note: see current operation|note: called from|\.py:[0-9]+' |
    head -20
done

echo
echo "work dir: $WORK"
