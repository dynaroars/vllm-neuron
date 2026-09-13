# SPDX-License-Identifier: Apache-2.0
"""Checkpoint loaders specific to Qwen2.

The shared ``fused_qkv_weight_loader`` asserts two-dimensional slices, so the
three one-dimensional Q/K/V bias tensors need their own loader. The rank
arithmetic below is deliberately identical to the weight loader's: query biases
shard by TP rank, KV biases replicate or shard exactly like the KV weights. A
divergence between the two would misalign bias and weight on the same rank --
which compiles cleanly and produces wrong logits.
"""

import torch

from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader


def fused_qkv_bias_loader(
    q_size: int,
    kv_size: int,
    num_shards: int,
    num_kv_replicas: int = 1,
) -> SafetensorsWeightLoader:
    """Fuse the Q, K and V bias vectors into this rank's ``[qkv_size]`` slice.

    Args:
        q_size: Query bias width per rank (``num_heads_per_rank * head_dim``).
        kv_size: Key/value bias width per rank
            (``num_kv_heads_per_rank * head_dim``).
        num_shards: TP world size.
        num_kv_replicas: How many consecutive ranks share one KV head. This is
            ``world_size // num_key_value_heads`` when TP meets or exceeds the
            KV head count, and 1 otherwise -- matching
            ``fused_qkv_weight_loader``.

    Returns:
        SafetensorsWeightLoader expecting ``[q_bias, k_bias, v_bias]`` slices.
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        assert len(slices) == 3, (
            "fused_qkv_bias_loader expects [Q, K, V] bias slices in order"
        )
        for label, slice_obj in zip("QKV", slices):
            assert len(slice_obj.get_shape()) == 1, (
                f"{label} bias slice must be 1 dimensional, got shape "
                f"{tuple(slice_obj.get_shape())}"
            )

        local_rank = rank % num_shards
        q_rank = local_rank
        kv_rank = local_rank // num_kv_replicas

        parts = []
        for slice_obj, size, shard_rank in zip(
            slices, (q_size, kv_size, kv_size), (q_rank, kv_rank, kv_rank)
        ):
            start = shard_rank * size
            parts.append(slice_obj[start : start + size])

        return torch.cat(parts, dim=0)

    return SafetensorsWeightLoader(transform=transform)
