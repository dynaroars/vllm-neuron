# SPDX-License-Identifier: Apache-2.0
"""The compact-cache scheduler-block to physical-page mapping.

The mapper is a pure lookup keyed by *ownership*: pages are recycled only
once ``sync()`` is told a block is no longer owned by any live request. The
input batch is not ownership — the runner drops temporarily unscheduled
requests from it while their caches stay live — so the tests here always
drive ``sync()`` with the owned set and check that remapping alone never
moves a page.
"""

import numpy as np
import pytest
import torch

from vllm_neuron.vllm.worker.neuron_model_runner import _CompactKVBlockMapper


def _remap(mapper, rows, owned=None, live_row_lengths=None):
    table = torch.tensor(rows, dtype=torch.int32)
    if owned is None:
        owned = [b for row in rows for b in row]
    mapper.sync(owned)
    return mapper.remap_block_table(table, live_row_lengths=live_row_lengths)


def test_compact_mapping_is_stable_and_recycles_only_unowned_blocks():
    mapper = _CompactKVBlockMapper(max_live_blocks=3, scheduler_num_blocks=92)

    first = _remap(mapper, [[70, 12, 0]])
    assert first.tolist() == [[2, 1, 0]]

    # Request-row movement does not change physical cache identity.
    moved = _remap(mapper, [[0, 12, 70]])
    assert moved.tolist() == [[0, 1, 2]]

    # 12 is no longer owned, so its page can be reused; 70 stays put.
    reused = _remap(mapper, [[71, 70, 0]])
    assert reused.tolist() == [[1, 2, 0]]


def test_pages_survive_a_request_leaving_the_input_batch():
    """The lifecycle regression: paused request A keeps its physical pages.

    A is prefilled, then temporarily removed from the input batch while B is
    prefilled, then both decode together. A's pages must be untouched and
    disjoint from B's throughout.
    """
    mapper = _CompactKVBlockMapper(max_live_blocks=8, scheduler_num_blocks=92)

    owned_a = [21, 22]
    _remap(mapper, [[21, 22]], owned=owned_a)
    pages_a = [mapper.local_block_id(b) for b in owned_a]

    # A is out of the batch but still owns its blocks; B prefills alongside.
    owned_b = [40, 41, 42]
    b_table = _remap(mapper, [[40, 41, 42]], owned=owned_a + owned_b)
    pages_b = [mapper.local_block_id(b) for b in owned_b]

    assert [mapper.local_block_id(b) for b in owned_a] == pages_a
    assert not set(pages_a) & set(pages_b)
    assert b_table.tolist() == [pages_b]

    # Both decode together: A's row still points at A's original pages.
    together = _remap(mapper, [[21, 22, 0], [40, 41, 42]], owned=owned_a + owned_b)
    assert together.tolist()[0][:2] == pages_a
    assert together.tolist()[1] == pages_b


def test_batch_only_remapping_never_releases_a_page():
    """Remapping is a pure lookup; only ``sync`` may recycle."""
    mapper = _CompactKVBlockMapper(max_live_blocks=4, scheduler_num_blocks=92)
    mapper.sync([50, 51])
    before = mapper.mapping

    # A batch that shows only one of the two owned blocks, repeatedly.
    for _ in range(3):
        mapper.remap_block_table(torch.tensor([[50, 0]], dtype=torch.int32))
    assert mapper.mapping == before


def test_slot_mapping_uses_the_same_physical_pages_and_preserves_padding():
    mapper = _CompactKVBlockMapper(max_live_blocks=2, scheduler_num_blocks=92)
    mapper.sync([40, 81])

    slots = np.array([40 * 32 + 7, 81 * 32 + 31, 0], dtype=np.int64)
    assert mapper.remap_slot_mapping(slots, 32).tolist() == [39, 95, 0]
    # The null page stays the null page even inside the validated region.
    assert mapper.remap_slot_mapping(slots, 32, num_valid_tokens=3).tolist() == [
        39,
        95,
        0,
    ]


def test_block_table_and_slot_mapping_agree_on_pages():
    mapper = _CompactKVBlockMapper(max_live_blocks=6, scheduler_num_blocks=92)
    mapper.sync([7, 8, 60])
    table = mapper.remap_block_table(
        torch.tensor([[7, 8], [60, 0]], dtype=torch.int32), live_row_lengths=[2, 1]
    )
    slots = np.array([7 * 16 + 3, 8 * 16 + 0, 60 * 16 + 15], dtype=np.int64)
    remapped = mapper.remap_slot_mapping(slots, 16, num_valid_tokens=3)
    assert (remapped // 16).tolist() == [
        table[0][0].item(),
        table[0][1].item(),
        table[1][0].item(),
    ]


def test_compact_mapping_rejects_more_concurrent_blocks_than_the_extent():
    mapper = _CompactKVBlockMapper(max_live_blocks=2, scheduler_num_blocks=92)
    with pytest.raises(RuntimeError, match="needs 3 live blocks"):
        mapper.sync([1, 2, 3])


def test_out_of_range_scheduler_blocks_are_rejected():
    mapper = _CompactKVBlockMapper(max_live_blocks=4, scheduler_num_blocks=92)
    with pytest.raises(ValueError, match="out of range"):
        mapper.sync([92])


def test_unmapped_live_blocks_are_rejected_rather_than_nulled():
    mapper = _CompactKVBlockMapper(max_live_blocks=4, scheduler_num_blocks=92)
    mapper.sync([5])
    table = torch.tensor([[5, 6]], dtype=torch.int32)

    # Row length 1: block 6 is stale padding, quietly nulled.
    assert mapper.remap_block_table(table, live_row_lengths=[1]).tolist() == [[1, 0]]

    # Row length 2 claims block 6 is live, but nothing owns it.
    with pytest.raises(ValueError, match="no page for live scheduler"):
        mapper.remap_block_table(table, live_row_lengths=[2])

    with pytest.raises(ValueError, match="no page for live scheduler"):
        mapper.remap_slot_mapping(
            np.array([6 * 32 + 1], dtype=np.int64), 32, num_valid_tokens=1
        )


def test_stale_and_padded_batch_rows_cannot_define_ownership():
    mapper = _CompactKVBlockMapper(max_live_blocks=4, scheduler_num_blocks=92)
    mapper.sync([30])
    page = mapper.local_block_id(30)

    # Row 1 is batch padding holding a previous occupant's block IDs.
    table = torch.tensor([[30, 0], [77, 78]], dtype=torch.int32)
    remapped = mapper.remap_block_table(table, live_row_lengths=[1])
    assert remapped.tolist() == [[page, 0], [0, 0]]
    assert mapper.mapping == {30: page}


def test_concurrent_request_rows_receive_disjoint_physical_pages():
    mapper = _CompactKVBlockMapper(max_live_blocks=4, scheduler_num_blocks=92)
    table = _remap(mapper, [[50, 51], [80, 81]])
    assert table.tolist() == [[1, 2], [3, 4]]
    assert len(set(table.reshape(-1).tolist())) == 4


def test_page_assignment_is_deterministic_across_replayed_ranks():
    """Every rank replays the same sync sequence and must agree page-for-page."""
    steps = [[9, 4], [9, 4, 30], [4, 30], [4, 30, 31, 12], [31, 12]]

    def replay(order):
        mapper = _CompactKVBlockMapper(max_live_blocks=5, scheduler_num_blocks=92)
        history = []
        for owned in steps:
            mapper.sync(order(owned))
            history.append(mapper.mapping)
        return history

    assert replay(list) == replay(lambda owned: sorted(owned, reverse=True))
    assert replay(list) == replay(lambda owned: list(reversed(owned)))


def test_recycled_and_reused_block_ids_get_fresh_pages():
    mapper = _CompactKVBlockMapper(max_live_blocks=2, scheduler_num_blocks=92)
    mapper.sync([11, 12])
    first = mapper.local_block_id(11)

    # Both released, then the scheduler hands block 11 to a new request.
    mapper.sync([])
    assert mapper.mapping == {}
    mapper.sync([11])
    assert mapper.local_block_id(11) == 1
    assert first == 1
