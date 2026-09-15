#!/bin/bash
# Run the Qwen3 parity check on a Neuron device, on whichever host has one free.
#
# This host's device is often fully occupied by a long-running server; the other
# cluster hosts (~/ssh_list.txt) share the same /mnt/s3/fs2 mount, so the repo,
# the worktree and the checkpoints are all visible there and nothing needs
# copying. Pick a host whose `neuron-ls` shows no PID column and run there.
#
#   ssh -i ~/.ssh/cluster_key ubuntu@<host> \
#       'cd /mnt/s3/fs2/repo/vllm-neuron && nohup tools/qwen3/run_parity_on_device.sh \
#            teacher /mnt/s3/fs2/data/qwen3-parity > /tmp/parity.log 2>&1 &'
#
# Then compare from anywhere on the mount:
#   python tools/qwen3/parity_vs_hf.py compare <hf_full> <hf_prefix> <device>
#
# Note the ssh invocation itself will appear to time out while the job keeps
# running; poll the output directory rather than waiting on the connection.
set -u

MODE="${1:-teacher}"
OUT="${2:-/mnt/s3/fs2/data/qwen3-parity}"
SRC="${VLLM_NEURON_SRC:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"

# neuronx-cc lives in this venv's bin; calling its python by absolute path is
# not enough, or every NKI compile dies with "posix_spawn failed".
export PATH=/home/ubuntu/.venv-torch-neuronx-dev/bin:$PATH
# EFA affinity discovery raises before the model is built on a 3xlarge.
export NEURON_SKIP_EFA_AFFINITY=1
export VLLM_NEURON_SRC="$SRC"
export VLLM_ENABLE_V1_MULTIPROCESSING=0
# Deliberately NOT setting VLLM_NEURON_CPU_MODE: the point is the real kernels.

mkdir -p "$OUT"
cd "$SRC"

echo "host=$(hostname) src=$SRC mode=$MODE"
/opt/aws/neuron/bin/neuron-ls | tail -4

python tools/qwen3/parity_vs_hf.py "$MODE" "$OUT/device_${MODE}.json"
rc=$?
echo "RUN_DONE rc=$rc"
exit $rc
