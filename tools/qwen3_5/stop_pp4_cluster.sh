#!/bin/bash
# Stop a multi-host vLLM-Neuron deployment and leave the devices free.
#
#   ./stop_pp4_cluster.sh                      # the recorded four hosts
#   ./stop_pp4_cluster.sh --dry-run            # show what would be killed
#   ./stop_pp4_cluster.sh 10.0.7.18 10.0.9.198 # an explicit host list
#
# A pipeline stage that outlives its peers keeps its Neuron cores allocated,
# and the next launch then fails to acquire them -- so this sweeps every host,
# escalates to SIGKILL for anything that ignores SIGTERM, and reports what
# still holds a device at the end. Hosts that are not this one are reached
# over ssh with the cluster key.
#
# The process patterns are written as '[v]llm serve' and '[V]LLM::' so pgrep
# cannot match the shell command carrying them, which over ssh would otherwise
# make every sweep look like it still had a live server.
set -uo pipefail

DRY_RUN=0
HOSTS=()
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help) sed -n '2,17p' "$0"; exit 0 ;;
    -*) echo "unknown option: $arg" >&2; exit 2 ;;
    *) HOSTS+=("$arg") ;;
  esac
done

# The 2026-09-10 PP=4 x TP=4 deployment: leader first, then the three stages.
if [ ${#HOSTS[@]} -eq 0 ]; then
  HOSTS=(10.0.7.18 10.0.9.198 10.0.10.222 10.0.2.18)
fi

KEY=${KEY:-/home/ubuntu/.ssh/cluster_key}
SSH_OPTS=(-o ConnectTimeout=10 -o StrictHostKeyChecking=no -o BatchMode=yes)
[ -r "$KEY" ] && SSH_OPTS+=(-i "$KEY")

LOCAL_IPS=" $(hostname -I 2>/dev/null) 127.0.0.1 localhost "

# Runs on each host. Kept as one string so the local and remote paths cannot
# drift apart.
SWEEP='
set -uo pipefail
PAT="[v]llm serve|[V]LLM::|[V]LLM::EngineCore"
echo "--- $(hostname)"
LIVE=$(pgrep -f "$PAT" || true)
if [ -z "$LIVE" ]; then
  echo "    nothing to stop"
else
  pgrep -af "$PAT" | cut -c1-110 | sed "s/^/    /"
  if [ "${DRY_RUN:-0}" = 1 ]; then
    echo "    (dry run: nothing signalled)"
    exit 0
  fi
  # The API server first, so it stops accepting work before its workers go.
  pgrep -f "[v]llm serve" | xargs -r kill -TERM 2>/dev/null
  sleep 5
  pgrep -f "$PAT" | xargs -r kill -TERM 2>/dev/null
  for _ in $(seq 1 30); do
    pgrep -f "$PAT" >/dev/null 2>&1 || break
    sleep 1
  done
  if pgrep -f "$PAT" >/dev/null 2>&1; then
    echo "    still up after 35s, sending SIGKILL"
    pgrep -f "$PAT" | xargs -r kill -KILL 2>/dev/null
    sleep 5
  fi
fi
STRAGGLERS=$(pgrep -cf "$PAT" 2>/dev/null || true)
[ "${STRAGGLERS:-0}" != 0 ] && echo "    WARNING: $STRAGGLERS process(es) survived"
# Anything still named in neuron-ls holds cores the next launch needs.
NL=/opt/aws/neuron/bin/neuron-ls
if [ -x "$NL" ]; then
  HELD=$("$NL" 2>/dev/null | grep -cE "VLLM|python" || true)
  if [ "${HELD:-0}" = 0 ]; then
    echo "    devices free"
  else
    echo "    WARNING: neuron-ls still shows $HELD process row(s):"
    "$NL" 2>/dev/null | grep -E "VLLM|python" | cut -c1-110 | sed "s/^/      /"
  fi
fi
'

status=0
for host in "${HOSTS[@]}"; do
  if [[ "$LOCAL_IPS" == *" $host "* ]]; then
    DRY_RUN=$DRY_RUN bash -c "$SWEEP" || status=1
  else
    ssh "${SSH_OPTS[@]}" "$host" "DRY_RUN=$DRY_RUN bash -s" <<<"$SWEEP" || {
      echo "--- $host"
      echo "    WARNING: could not reach this host over ssh"
      status=1
    }
  fi
done

echo
if [ "$DRY_RUN" = 1 ]; then
  echo "dry run only; nothing was signalled"
elif [ "$status" = 0 ]; then
  echo "all hosts swept. Relaunch (followers first, then rank 0) with:"
  echo "  tools/qwen3_5/serve_27b_fp8_pp4_tp4_65k.sh <rank> 10.0.7.18 8400"
else
  echo "one or more hosts need attention -- see the WARNINGs above"
fi
exit "$status"
