#!/bin/bash
# gpt-oss-120b single-instance (non-DI) server for this trn2.48xlarge host.
#
# Deviations from docs/tutorials/tutorial-gpt-oss.md "Deploy on a single
# instance (non-DI)", all forced by this host's constraints:
#
#   * BF16, not MXFP4 -- MXFP4 is Trn3-only (vllm_neuron/model/gpt_oss/factory.py
#     raises on Trn2). Hence --dtype bfloat16 + neuron_config.quantization=bf16.
#
#   * TP16, not TP8 -- BF16 gpt-oss-120b is ~247 GiB of weights after the
#     hidden/intermediate 2880->3072 padding in gpt_oss/config.py. TP8 = 2
#     devices = 192 GiB HBM, which cannot hold them. TP16 = 4 devices = 384 GiB,
#     ~62 GiB of weights per device (~15.6 GiB per logical core).
#
#   * NEURON_VISIBLE_DEVICES="16-31" (Neuron devices 4-7) -- device 0 (cores
#     0-3) is reserved for other testing on this shared host and must not be
#     touched. Devices 4-7 form a fully connected HBM ring on NUMA node 0.
#     Check `neuron-ls` before reusing this script to confirm devices 4-7 are
#     still free and device 0 is still the one to avoid -- both can change.
#
#   * NEURON_SKIP_EFA_AFFINITY=1 -- this host has no EFA (no
#     /sys/class/infiniband, no PCI node with an 'infiniband' dir), so the
#     EFA->NUMA affinity lookup in vllm_neuron/utils/hardware_config.py:
#     get_efa_interface_from_bdf() raises. That lookup is a CPU-affinity
#     performance optimization, not a correctness requirement
#     (neuron_worker.py gates it on this var), and this is a single-instance
#     non-DI deployment with no NIXL KV transfer.
#
#   * --gpu-memory-utilization 0.75, not the 0.9 default -- at TP16 each
#     logical core only has 24 GiB HBM (96 GiB device / 4 cores), and weights
#     alone already take ~15.6 GiB/core (65%). At 0.9 the KV-cache budget
#     (neuron_worker.py:_compute_kv_budget) claims most of the remaining
#     ~8.4 GiB free, leaving too little for the decode (batch=4, seq=16384)
#     NEFF's own buffers to load -- NRT then fails with "Failed to load model
#     with collectives, Failed to allocate resource". 0.75 leaves the KV
#     budget at ~2.4 GiB/core (still ~400K tokens' worth, far more than the
#     4 seqs x 16384 tokens = 65536 tokens actually needed) and frees ~6 GiB
#     per core for graph loading.
#
# Also requires (already applied on this checkout, not toggled by this
# script): a fix in vllm_neuron/functional/topk.py for a pre-existing bug
# (missing torch_to_nki_dtype import) and a negative-dim bug in
# all_gather_tensor(gather_dim=-1) that any multi-rank on-device top-k
# sampling hits, independent of TP degree.
set -x

cd /home/ubuntu/vllm-neuron
source .venv/bin/activate

export VLLM_NEURON_COMPILATION_TIMEOUT=2400
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1200
export NEURON_VISIBLE_DEVICES="32-63"
export NEURON_SKIP_EFA_AFFINITY=1

exec vllm serve openai/gpt-oss-120b \
    --tensor-parallel-size 32 \
    --dtype bfloat16 \
    --enable-prefix-caching \
    --no-disable-hybrid-kv-cache-manager \
    --max-model-len 65536 \
    --max-num-batched-tokens 8192 \
    --max-num-seqs 8 \
    --gpu-memory-utilization 0.75 \
    --port 8000 \
    --hf-overrides '{"quantization_config": {}}' \
    --additional-config '{
        "neuron_config": {
            "quantization": "bf16",
            "kv_segment_size_buckets": [8192],
            "num_batched_tokens_buckets": [8192],
            "num_seqs_buckets": [8]
        }
    }'
