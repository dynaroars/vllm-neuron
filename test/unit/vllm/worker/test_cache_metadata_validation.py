# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
from vllm.v1.worker.block_table import MultiGroupBlockTable

from vllm_neuron.vllm.worker.neuron_model_runner import (
    _BLOCK_TABLE_STAGE_DEPTH,
    NeuronModelRunner,
    _CompactKVBlockMapper,
)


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


@pytest.mark.parametrize("compact", [False, True])
def test_block_table_upload_tracks_physical_pages(compact):
    device = torch.device("cpu")
    tables = MultiGroupBlockTable(
        max_num_reqs=1,
        max_num_batched_tokens=32,
        pin_memory=False,
        device=device,
        block_sizes=[16],
        kernel_block_sizes=[16],
        max_num_blocks=[2],
    )
    runner = NeuronModelRunner.__new__(NeuronModelRunner)
    runner.device = device
    runner.input_batch = SimpleNamespace(block_table=tables, num_reqs=1)
    runner.single_request_decode = True
    runner._block_table_groups = {}
    runner._kv_snapshot_enabled = True
    mapper = _CompactKVBlockMapper(max_live_blocks=3, scheduler_num_blocks=16)
    runner._compact_kv_block_mappers = [mapper] if compact else None
    buffer = tables[0].block_table
    buffer.cpu.zero_()
    buffer.cpu[0, 0] = 7
    tables[0].num_blocks_per_row[0] = 1
    mapper.sync([7, 8])

    runner._save_block_table_to_device()
    first = buffer.gpu
    original_page = 1 if compact else 7
    assert first[0, 0].item() == original_page
    assert (first[0, 1:] == -1).all()
    runner._save_block_table_to_device()
    assert buffer.gpu is first

    if compact:
        # Scheduler ID 7 is reused after another request acquires its old page.
        mapper.sync([8])
        with pytest.raises(ValueError, match="no page for live scheduler"):
            runner._save_block_table_to_device()
        mapper.sync([6, 7, 8])
    else:
        buffer.cpu[0, 0] = 3
    runner._save_block_table_to_device()
    assert buffer.gpu is not first
    assert buffer.gpu[0, 0].item() == 3
    assert first[0, 0].item() == original_page
    assert runner._block_table_snapshot[0][0, 0].item() == (7 if compact else 3)

    # A CPU-mode caller can still hold a table after the host ring wraps.
    for i in range(_BLOCK_TABLE_STAGE_DEPTH):
        buffer.cpu[0, 0] = 7 if i % 2 else 8
        runner._save_block_table_to_device()
    assert first[0, 0].item() == original_page


def _single_request_metadata_runner(*layer_names):
    device = torch.device("cpu")
    tables = MultiGroupBlockTable(
        max_num_reqs=1,
        max_num_batched_tokens=32,
        pin_memory=False,
        device=device,
        block_sizes=[16] * len(layer_names),
        kernel_block_sizes=[16] * len(layer_names),
        max_num_blocks=[2] * len(layer_names),
    )
    runner = NeuronModelRunner.__new__(NeuronModelRunner)
    runner.device = device
    runner.single_request_decode = True
    runner.max_model_len = 16
    runner._dcp_size = runner.cp_world_size = 1
    runner._is_synthetic_model = runner.is_dflash_spec = False
    runner._kv_snapshot_enabled = False
    runner._compact_kv_block_mappers = None
    runner.neuron_config = SimpleNamespace(
        kv_segment_size_buckets=None, decode_context_length_buckets=None
    )
    runner.input_batch = SimpleNamespace(block_table=tables)
    runner.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(
                kv_cache_spec=SimpleNamespace(block_size=16), layer_names=[name]
            )
            for name in layer_names
        ]
    )
    return runner


def test_compact_slot_upload_grows_after_single_token_decode():
    runner = _single_request_metadata_runner("attn")
    mapper = _CompactKVBlockMapper(max_live_blocks=2, scheduler_num_blocks=16)
    runner._compact_kv_block_mappers = [mapper]
    mapper.sync([7, 8])
    slots = runner.input_batch.block_table[0].slot_mapping
    slots.cpu.zero_()
    slots.cpu[:3] = torch.tensor([7 * 16 + 2, 8 * 16 + 1, 12 * 16])
    runner._save_slot_mapping_to_device(num_valid_tokens=1)
    first = slots.gpu
    assert first.tolist() == [18]
    meta = runner._build_attention_metadata(1, 2, 2, 0)["attn"]
    assert meta["slot_mapping"].tolist() == [18, 33]
    assert first.tolist() == [18]
    with pytest.raises(ValueError, match="no page for live scheduler"):
        runner._save_slot_mapping_to_device(3)


def test_steady_decode_metadata_preserves_per_group_values():
    runner = _single_request_metadata_runner("attn", "gdn")
    tables = runner.input_batch.block_table
    for table in tables.block_tables:
        table.block_table.cpu.fill_(1)
    runner._save_block_table_to_device()
    first = runner._build_attention_metadata(1, 1, 1, 0)
    next_step = runner._build_attention_metadata(1, 1, 1, 0)
    for key, value in (("token_to_request", 0), ("num_valid_tokens", 1)):
        assert first["attn"][key].tolist() == [value]
        assert first["attn"][key] is next_step["attn"][key]
        assert first["attn"][key] is not first["gdn"][key]

    explicit = runner._build_attention_metadata(
        1, 1, 1, 0, valid_token_counts=torch.tensor([0], dtype=torch.int32)
    )
    assert explicit["attn"]["num_valid_tokens"].tolist() == [0]

    full = first["attn"]["full_block_table_tensor"]
    assert full.data_ptr() != first["attn"]["block_table_tensor"].data_ptr()
    assert full.data_ptr() == next_step["attn"]["full_block_table_tensor"].data_ptr()
    tables[0].block_table.cpu.fill_(2)
    runner._save_block_table_to_device()
    changed = runner._build_attention_metadata(1, 1, 1, 0)
    assert torch.all(full == 1)
    assert torch.all(changed["attn"]["full_block_table_tensor"] == 2)


def test_prepared_metadata_rebuilds_on_scheduler_page_remap():
    from vllm_neuron.vllm.worker.single_token_metadata import SingleTokenMetadata

    runner = _single_request_metadata_runner("attn", "gdn")
    runner.model = torch.nn.Identity()
    runner.input_batch.req_ids = ["request"]
    tables = runner.input_batch.block_table.block_tables
    for table in tables:
        table.block_table.cpu.fill_(1)
        table.slot_mapping.cpu[0] = 16
    runner._save_block_table_to_device()
    runner._save_slot_mapping_to_device(1)
    build = SingleTokenMetadata(runner, runner._build_attention_metadata)
    first = build(1, 1, 1, 0)
    for table in tables:
        table.slot_mapping.cpu[0] = 17
    runner._save_slot_mapping_to_device(1)
    assert build(1, 1, 1, 0, 1) is first
    assert first["attn"]["slot_mapping"].item() == 17
    assert first["gdn"]["cached_seq_len"].item() == 1

    tables[0].block_table.cpu.fill_(2)
    tables[0].slot_mapping.cpu[0] = 34
    runner._save_block_table_to_device()
    runner._save_slot_mapping_to_device(1)
    remapped = build(1, 1, 1, 0, 2)
    assert remapped is not first
    assert remapped["attn"]["slot_mapping"].item() == 34
    for key in ("block_table_tensor", "full_block_table_tensor"):
        assert torch.all(first["attn"][key] == 1)
        assert torch.all(remapped["attn"][key] == 2)
        assert torch.all(remapped["gdn"][key] == 1)
