import numpy as np
import pytest
import torch

from vllm_neuron.vllm.worker.neuron_model_runner import _CompactKVBlockMapper


def test_compact_mapping_is_stable_and_recycles_only_inactive_blocks():
    mapper = _CompactKVBlockMapper(max_live_blocks=3, scheduler_num_blocks=92)

    first = mapper.remap_block_table(torch.tensor([[70, 12, 0]], dtype=torch.int32))
    assert first.tolist() == [[2, 1, 0]]

    # Request-row movement does not change physical cache identity.
    moved = mapper.remap_block_table(torch.tensor([[0, 12, 70]], dtype=torch.int32))
    assert moved.tolist() == [[0, 1, 2]]

    # 12 disappeared, so its local page can be reused; live block 70 stays put.
    reused = mapper.remap_block_table(torch.tensor([[71, 70, 0]], dtype=torch.int32))
    assert reused.tolist() == [[1, 2, 0]]


def test_slot_mapping_uses_the_same_physical_pages_and_preserves_padding():
    mapper = _CompactKVBlockMapper(max_live_blocks=2, scheduler_num_blocks=92)
    mapper.remap_block_table(torch.tensor([[40, 81]], dtype=torch.int32))

    slots = np.array([40 * 32 + 7, 81 * 32 + 31, 0], dtype=np.int64)
    assert mapper.remap_slot_mapping(slots, 32).tolist() == [39, 95, 0]


def test_compact_mapping_rejects_more_concurrent_blocks_than_the_extent():
    mapper = _CompactKVBlockMapper(max_live_blocks=2, scheduler_num_blocks=92)
    with pytest.raises(RuntimeError, match="needs 3 live blocks"):
        mapper.remap_block_table(torch.tensor([[1, 2, 3]], dtype=torch.int32))


def test_concurrent_request_rows_receive_disjoint_physical_pages():
    mapper = _CompactKVBlockMapper(max_live_blocks=4, scheduler_num_blocks=92)
    table = mapper.remap_block_table(
        torch.tensor([[50, 51], [80, 81]], dtype=torch.int32)
    )
    assert table.tolist() == [[1, 2], [3, 4]]
    assert len(set(table.reshape(-1).tolist())) == 4
