#!/bin/bash
# Bring up the Qwen3.8-27B FP8 PP=4 x TP=4 deployment across four hosts.
#
#   ./launch_pp4_cluster.sh [LOGDIR]
#
# Starts the three headless pipeline stages over ssh, then the rank-0 API
# server locally, all detached. Every host runs *this* checkout's launcher, so
# PYTHONPATH points at this tree and the code under test is the code that
# serves -- the venv's editable install would otherwise win.
#
# Stages are started ~20s apart and rank 0 last, because the followers must be
# listening before the leader's rendezvous. Cold startup is around 45 minutes
# with a warm NEFF cache; watch LOGDIR/node0.log for "Application startup
# complete".
#
# Stop it with stop_pp4_cluster.sh. Acceptance is
# run_concurrency_acceptance.sh, which must pass before this configuration is
# anything more than a reproduction recipe.
set -uo pipefail

LOGDIR=${1:-/mnt/s3/fs2/data/qwen38-pp4-tp4-65k-b8-fix}
MASTER=${MASTER:-10.0.7.18}
PORT=${PORT:-8400}
FOLLOWERS=(${FOLLOWERS:-10.0.9.198 10.0.10.222 10.0.2.18})

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SCRIPT="$REPO/tools/qwen3_5/serve_27b_fp8_pp4_tp4_65k.sh"
KEY=${KEY:-/home/ubuntu/.ssh/cluster_key}
SSH_OPTS=(-o ConnectTimeout=10 -o StrictHostKeyChecking=no -o BatchMode=yes)
[ -r "$KEY" ] && SSH_OPTS+=(-i "$KEY")

mkdir -p "$LOGDIR"
echo "repo=$REPO"
echo "master=$MASTER port=$PORT logdir=$LOGDIR"

# Every stage must serve the SAME configuration: the pipeline stages have to
# agree on context length, slot count and block pool or they build mismatched
# graphs. Rank 0 inherits these from this shell, so anything overridden here
# has to be forwarded over ssh explicitly -- `CTX=16384 launch_pp4_cluster.sh`
# otherwise starts one 16K leader and three 65K followers, and you find out
# forty minutes into a cold compile.
FORWARD_VARS=(MODEL CTX SEQS BLOCKS GMU TOOL_PARSER REASONING_PARSER VENV)
FORWARDED=""
for var in "${FORWARD_VARS[@]}"; do
  if [ -n "${!var:-}" ]; then
    FORWARDED+="$var=$(printf %q "${!var}") "
  fi
done
[ -n "$FORWARDED" ] && echo "forwarding to every stage: $FORWARDED"

rank=1
for host in "${FOLLOWERS[@]}"; do
  echo "starting rank $rank on $host"
  # -f -n: ssh backgrounds itself once the remote stage is launched. Without
  # them the session can sit waiting on the detached process's channel and
  # never return, which stalls the whole bring-up after the first follower.
  # `timeout` bounds the connect, and the process check below -- not ssh's
  # exit status -- is what says the stage actually started.
  timeout 60 ssh -f -n "${SSH_OPTS[@]}" "$host" \
    "mkdir -p '$LOGDIR' && $FORWARDED LOG='$LOGDIR/node$rank.log' setsid nohup \
     '$SCRIPT' $rank $MASTER $PORT > '$LOGDIR/launch$rank.out' 2>&1 < /dev/null &"
  sleep 20
  started=$(timeout 30 ssh -n "${SSH_OPTS[@]}" "$host" \
    'pgrep -c -f "[v]llm serve"' 2>/dev/null)
  if [ "${started:-0}" = 0 ]; then
    echo "  FAILED to start rank $rank on $host (see $LOGDIR/launch$rank.out)"
    exit 1
  fi
  echo "  rank $rank up"
  rank=$((rank + 1))
done

echo "starting rank 0 (API server) locally"
LOG="$LOGDIR/node0.log" setsid nohup \
  "$SCRIPT" 0 "$MASTER" "$PORT" > "$LOGDIR/launch0.out" 2>&1 < /dev/null &

sleep 10
# Each stage logs its own ctx/seqs/blocks on its first line. They must agree:
# mismatched stages compile mismatched graphs and fail late, or worse, serve.
echo
echo "configuration per stage:"
CONFIGS=$(for r in 0 1 2 3; do
  head -1 "$LOGDIR/launch$r.out" 2>/dev/null |
    grep -o "ctx=[0-9]* seqs=[0-9]* blocks=[0-9a-z]*"
done)
echo "$CONFIGS" | sed 's/^/  /'
if [ "$(echo "$CONFIGS" | sort -u | wc -l)" != 1 ]; then
  echo "MISMATCH: the stages do not agree. Stop them (stop_pp4_cluster.sh)" >&2
  echo "and check that every override reached the followers." >&2
  exit 1
fi

echo
echo "all four stages started. Readiness:"
echo "  grep -m1 'Application startup complete' $LOGDIR/launch0.out"
echo "  curl -s http://127.0.0.1:$PORT/v1/models"
