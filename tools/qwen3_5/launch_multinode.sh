#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
#
# Bring up a two-node TP=8 Qwen3.5 server from the head node.
#
# Starts the headless worker node over ssh, then runs the head node's API
# server in the FOREGROUND so this script's lifetime is the server's lifetime.
# Both nodes read the same worktree and the same checkpoint off the shared NFS
# mount, so no code or weights need copying.
#
# Usage:
#   launch_multinode.sh --head-ip 10.0.7.18 --worker-ip 10.0.9.198 [options]
set -uo pipefail

HEAD_IP=""
WORKER_IP=""
KEY=/home/ubuntu/.ssh/cluster_key
REPO=/mnt/s3/fs2/repo/vllm-neuron/.claude/worktrees/qwen35-tp8-multinode
LOGDIR=/home/ubuntu/qwen35-tp8-logs
PASSTHRU=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --head-ip) HEAD_IP="$2"; shift 2 ;;
    --worker-ip) WORKER_IP="$2"; shift 2 ;;
    --key) KEY="$2"; shift 2 ;;
    --logdir) LOGDIR="$2"; shift 2 ;;
    *) PASSTHRU+=("$1"); shift ;;
  esac
done

if [[ -z "$HEAD_IP" || -z "$WORKER_IP" ]]; then
  echo "usage: $0 --head-ip IP --worker-ip IP [serve_multinode.sh options]" >&2
  exit 2
fi

mkdir -p "$LOGDIR"
SSH="ssh -i $KEY -o StrictHostKeyChecking=no -o BatchMode=yes"
SERVE="$REPO/tools/qwen3_5/serve_multinode.sh"

echo "== clearing stray Neuron workers on both nodes =="
# A failed compile can leave EngineCore and its workers alive holding the
# devices; the next launch then fails with "Failed to initialize Neuron
# Runtime: status code 1", which reads like a new bug.
pkill -f "VLLM::Work[e]r" || true
pkill -f "bin/vll[m]" || true
$SSH "ubuntu@$WORKER_IP" 'pkill -f "VLLM::Work[e]r"; pkill -f "bin/vll[m]"; exit 0' || true
sleep 5

echo "== starting worker node ($WORKER_IP, node_rank=1) =="
$SSH "ubuntu@$WORKER_IP" "mkdir -p $LOGDIR" || true
$SSH -n -f "ubuntu@$WORKER_IP" \
  "setsid nohup bash $SERVE --node-rank 1 --head-ip $HEAD_IP ${PASSTHRU[*]} --log $LOGDIR/node1.log < /dev/null > $LOGDIR/node1.boot 2>&1 &"

sleep 5
echo "== starting head node ($HEAD_IP, node_rank=0), foreground =="
exec bash "$SERVE" --node-rank 0 --head-ip "$HEAD_IP" "${PASSTHRU[@]}" --log "$LOGDIR/node0.log"
