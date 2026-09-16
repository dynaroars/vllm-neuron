#!/bin/bash
# Forward a remote vLLM server to a local port on this host.
#
#   ./forward_serving_port.sh                      # 8401 here -> 10.0.9.198:8400
#   ./forward_serving_port.sh 8401 10.0.9.198 8400
#   ./forward_serving_port.sh --status | --stop
#
# The model server runs on another host so this one keeps its Neuron device
# free for development. Clients that expect a local endpoint reach it through
# this tunnel.
#
# Binds loopback only. To let other machines reach the model through this
# host, set BIND=0.0.0.0 -- that exposes the model to anything that can route
# here, so do it deliberately.
set -uo pipefail

if [ "${1:-}" = "--status" ] || [ "${1:-}" = "--stop" ]; then
  ACTION=$1; shift
else
  ACTION=start
fi

LOCAL_PORT=${1:-8401}
REMOTE_HOST=${2:-10.0.9.198}
REMOTE_PORT=${3:-8400}
BIND=${BIND:-127.0.0.1}
KEY=${KEY:-/home/ubuntu/.ssh/cluster_key}

PATTERN="ssh.*-L $BIND:$LOCAL_PORT:|ssh.*-L $LOCAL_PORT:"

case "$ACTION" in
  --status)
    if pgrep -af "$PATTERN" >/dev/null 2>&1; then
      pgrep -af "$PATTERN"
      curl -s -m 5 -o /dev/null -w "  http://127.0.0.1:$LOCAL_PORT -> %{http_code}\n" \
        "http://127.0.0.1:$LOCAL_PORT/v1/models"
    else
      echo "no tunnel on $LOCAL_PORT"
      exit 1
    fi
    exit 0
    ;;
  --stop)
    pkill -f "$PATTERN" && echo "tunnel on $LOCAL_PORT stopped" ||
      echo "no tunnel on $LOCAL_PORT"
    exit 0
    ;;
esac

if pgrep -f "$PATTERN" >/dev/null 2>&1; then
  echo "a tunnel already listens on $LOCAL_PORT; --stop it first"
  exit 1
fi

SSH_OPTS=(
  -f -N
  # Fail loudly rather than sitting there with a dead forward.
  -o ExitOnForwardFailure=yes
  # Drop and exit on a wedged link instead of silently black-holing requests.
  -o ServerAliveInterval=30 -o ServerAliveCountMax=3
  -o ConnectTimeout=10 -o StrictHostKeyChecking=no -o BatchMode=yes
)
[ -r "$KEY" ] && SSH_OPTS+=(-i "$KEY")

ssh "${SSH_OPTS[@]}" -L "$BIND:$LOCAL_PORT:127.0.0.1:$REMOTE_PORT" "$REMOTE_HOST"
echo "forwarding $BIND:$LOCAL_PORT -> $REMOTE_HOST:$REMOTE_PORT"
echo "  curl http://127.0.0.1:$LOCAL_PORT/v1/models"
echo "  stop with: $0 --stop $LOCAL_PORT"
