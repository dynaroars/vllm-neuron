# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
from vllm.v1.worker.block_table import MultiGroupBlockTable

from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner


def _metadata(table, slots, block_size=4):
    table = torch.tensor(table)
    return {
        "block_table_tensor": table,
        "slot_mapping": torch.tensor(slots),
        "block_size": block_size,
        "max_blocks_per_seq": table.shape[1],
    }


def _runner(**caches):
    return SimpleNamespace(_kv_cache_full_tensors=caches)


def test_validator_allows_minus_one_padding_and_heterogeneous_capacities():
    runner = _runner(mla=torch.zeros(3, 1, 8, 2), kv=torch.zeros(2, 2, 1, 4, 2))
    metadata = {
        "mla": _metadata([[0, 2, -1]], [0, 11, -1]),
        "kv": _metadata([[0, 1, -1]], [0, 7, -1]),
    }
    NeuronModelRunner._validate_attention_metadata(runner, metadata)


@pytest.mark.parametrize(
    ("metadata", "match"),
    [
        (_metadata([[0, -2]], [0]), "physical block id"),
        (_metadata([[0, 3]], [0]), "physical block id"),
        (_metadata([[0]], [-2]), "slot mapping"),
        (_metadata([[0]], [12]), "slot mapping"),
        (_metadata([[0]], [0], block_size=0), "logical page width"),
    ],
)
def test_validator_rejects_invalid_bounds(metadata, match):
    runner = _runner(mla=torch.zeros(3, 1, 8, 2))
    with pytest.raises(ValueError, match=match):
        NeuronModelRunner._validate_attention_metadata(runner, {"mla": metadata})


@pytest.mark.parametrize(
    ("num_tokens", "decode_buckets", "ctx_bucket", "expected_width"),
    [(2048, None, None, 4), (1, None, None, 4), (1, [800], 800, 1)],
)
def test_warmup_matches_serving_block_table_alignment(
    num_tokens, decode_buckets, ctx_bucket, expected_width
):
    device = torch.device("cpu")
    block_table = MultiGroupBlockTable(
        max_num_reqs=1,
        max_num_batched_tokens=2048,
        pin_memory=False,
        device=device,
        block_sizes=[800],
        kernel_block_sizes=[800],
        max_num_blocks=[3],
    )
    runner = NeuronModelRunner.__new__(NeuronModelRunner)
    runner.device = device
    runner.drafter = None
    runner.max_model_len = 2048
    runner._dcp_size = runner.cp_world_size = 1
    runner._is_synthetic_model = runner.is_dflash_spec = False
    runner._constant_tensors = None
    runner.neuron_config = SimpleNamespace(
        kv_segment_size_buckets=None,
        decode_context_length_buckets=decode_buckets,
    )
    runner.input_batch = SimpleNamespace(block_table=block_table)
    runner.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(
                kv_cache_spec=SimpleNamespace(block_size=800), layer_names=["attn"]
            )
        ]
    )

    warmup = runner._build_warmup_attention_metadata(
        num_tokens=num_tokens, num_reqs=1, ctx_bucket=ctx_bucket
    )["attn"]
    serving = runner._build_attention_metadata(
        padded_num_reqs=1,
        total_num_scheduled_tokens=num_tokens,
        max_query_len=num_tokens,
        max_num_draft_tokens=0,
        max_decode_ctx_len=128,
    )["attn"]

    assert warmup.keys() == serving.keys()
    assert warmup["max_blocks_per_seq"] == serving["max_blocks_per_seq"] == expected_width
    for key in ("block_table_tensor", "full_block_table_tensor"):
        assert warmup[key].shape == serving[key].shape
        assert warmup[key].stride() == serving[key].stride()
    assert warmup["full_block_table_tensor"].tolist() == [[0, 1, 2, -1]]
