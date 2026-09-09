#!/bin/bash
# Find which preserved module fails `hlo2penguin` lowering, in about a second.
#
#   KEEP_ARTIFACTS=1 TORCH_NEURONX_DEBUG_DIR=/some/dir ./serve_mtp_tp4.sh 8300 2
#   ./probe_lowering_failure.sh /some/dir
#
# Why this exists. A serve that dies with
#
#   [NCC_EMOD023] The StableHLO module could not be converted to HLO.
#       Not all StableHLO ops are supported in HLO.
#
# takes eight minutes to reach that point and does not name the op -- the
# compiler classifies it as "An Internal Compiler Error" and stays silent even
# at --logfile-verbose=debug. But the module it rejected can be re-fed to the
# lowering pass directly, which turns an eight-minute loop into a one-second
# one and, more importantly, gives both failing and *converting* modules from
# the same run to compare.
#
# Two traps this encodes, both of which cost an experiment here:
#
#   * Test `<debug_dir>/neuronx-cc/<hash>/module.mlir`, the compiler's real
#     input -- NOT the `<run>/stablehlo/*.mlir` dump. The dump converts fine
#     even when the run failed, so testing it produces a "baseline converts"
#     result that invalidates whatever you were bisecting.
#   * Those modules are MLIR **bytecode**, not text. `grep` treats them as
#     binary; use `strings`.
set -uo pipefail

DIR=${1:?usage: probe_lowering_failure.sh <TORCH_NEURONX_DEBUG_DIR>}
BIN=${HLO2PENGUIN:-/home/ubuntu/.venv-torch-neuronx-dev/lib/python3.12/site-packages/neuronxcc/starfish/bin/hlo2penguin}
WORK=${WORK:-$(mktemp -d)}

if [[ ! -x "$BIN" ]]; then
  echo "hlo2penguin not found at $BIN; set HLO2PENGUIN" >&2
  exit 2
fi

convert() { # workdir, module
  ( cd "$1" && "$BIN" --input "$2" --out-dir ./ --output penguin.py --remat \
      --target-instance=trn2 --logical-nc-config=2 --verbose=error \
      --launch-directory="$1" --ml-dtypes-version=0.6.0 \
      --implicit-integer-downcast=all --modular-flow-mac-target=200000000000 \
      --partition --emit-tensor-level-dropout-ops --native-to-custom-softmax \
      --partitioner-opts='--transformer' >"$1/out.log" 2>&1 )
}

n=0; failed=0
for m in $(find "$DIR/neuronx-cc" -name module.mlir 2>/dev/null | sort); do
  n=$((n + 1))
  d="$WORK/m$n"; mkdir -p "$d"
  hash=$(basename "$(dirname "$m")")
  if convert "$d" "$m"; then
    echo "CONVERTS  $hash"
  else
    failed=$((failed + 1))
    echo "FAILS     $hash  $(grep -oE 'NCC_[A-Z0-9]+' "$d/out.log" | sort -u | tr '\n' ' ')"
    echo "          $m"
    echo "          ops/calls: $(strings "$m" | grep -oE 'AwsNeuron[A-Za-z]+|stablehlo\.[a-z_0-9]+' | sort -u | tr '\n' ' ')"
  fi
done

echo
echo "$n module(s) scanned, $failed failing; work dir $WORK"
if (( failed > 0 && failed < n )); then
  echo "Both failing and converting modules are present -- compare them, and"
  echo "note that an op appearing in a *converting* module cannot be the cause."
fi
