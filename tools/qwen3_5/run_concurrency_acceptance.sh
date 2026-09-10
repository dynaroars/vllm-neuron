#!/bin/bash
# The concurrency acceptance ladder for a running server.
#
#   ./run_concurrency_acceptance.sh PORT OUTDIR [--tiny]
#
# Every case compares concurrent greedy token IDs against a serial control
# taken on the same server (tools/qwen3_5/concurrent_token_equality.py). All
# of them must pass before a launcher loses its experimental warning:
#
#   1. eight identical prompts, concurrency 1/2/4/8
#   2. eight distinct prompts, concurrency 1/2/4/8
#   3. staggered arrivals plus a second wave, so requests land mid-decode
#      and reuse freed slots
#   4. prompts either side of the segmented-prefill bucket boundary
#   5. the near-window smoke test (full model only)
#
# --tiny scales the prompt lengths and the boundary to the 2,048-token tiny
# fixture and skips the near-window case. Every case's JSON is kept in OUTDIR
# so a later divergence can be diffed against a passing run.
set -uo pipefail

PORT=${1:?usage: $0 PORT OUTDIR [--tiny]}
OUTDIR=${2:?usage: $0 PORT OUTDIR [--tiny]}
MODE=${3:-full}

GATE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/concurrent_token_equality.py"
PY=${PY:-python}
mkdir -p "$OUTDIR"

if [ "$MODE" = "--tiny" ]; then
  LEN=256          # comfortably inside the 2,048-token window
  BOUNDARY=120,136 # either side of the 128-token prefill bucket
  TOKENS=24
  NEAR_WINDOW=0
else
  LEN=1024
  BOUNDARY=4000,4200 # either side of the 4,096-token prefill bucket
  TOKENS=64
  NEAR_WINDOW=1
fi

failed=()
run() {
  local name=$1; shift
  echo
  echo "################ $name"
  if "$PY" "$GATE" --port "$PORT" --save "$OUTDIR/$name.json" "$@"; then
    echo "################ $name PASS"
  else
    echo "################ $name FAIL"
    failed+=("$name")
  fi
}

run identical --prompt-tokens "$LEN" --requests 8 --tokens "$TOKENS" \
  --concurrency 1,2,4,8 --identical
run distinct --prompt-tokens "$LEN" --requests 8 --tokens "$TOKENS" \
  --concurrency 1,2,4,8
run staggered --prompt-tokens "$LEN" --requests 8 --tokens "$TOKENS" \
  --concurrency 4,8 --stagger-ms 250 --waves 2
run prefill-boundary --prompt-tokens "$BOUNDARY" --requests 8 \
  --tokens "$((TOKENS / 2))" --concurrency 8

if [ "$NEAR_WINDOW" = 1 ]; then
  # One request near the context window, to confirm the fix did not disturb
  # the long-context path this deployment was built for.
  run near-window --prompt-tokens 64000 --requests 1 --tokens 8 --concurrency 1
fi

echo
if [ ${#failed[@]} -eq 0 ]; then
  echo "ACCEPTANCE: all cases match their serial control ($OUTDIR)"
  exit 0
fi
echo "ACCEPTANCE: FAILED -- ${failed[*]}"
echo "Compare the saved JSON in $OUTDIR against a passing run."
exit 1
