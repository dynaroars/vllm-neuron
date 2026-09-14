# SPDX-License-Identifier: Apache-2.0
"""Compact-cache block ownership, driven by real scheduler output.

The mapper-only tests are handed an owned set directly; they cannot model the
defect this file exists for. The runner deliberately drops temporarily
unscheduled requests from the persistent input batch while their KV caches
stay live, so ownership has to come from request lifetimes in the scheduler
output instead. These tests drive the runner's own lifecycle and remap
helpers with ``SchedulerOutput`` values built from the real vLLM dataclasses,
across two hybrid cache groups with different block sizes.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from vllm.v1.core.sched.output import (  # noqa: E402
    CachedRequestData,
    NewRequestData,
    SchedulerOutput,
)

from vllm_neuron.vllm.worker.neuron_model_runner import (  # noqa: E402
    NeuronModelRunner,
    _CompactKVBlockMapper,
    _CompactKVBlockOwnership,
)

NUM_GROUPS = 2
BLOCK_SIZES = (16, 32)
SCHEDULER_NUM_BLOCKS = 128
MAX_BLOCKS_PER_ROW = 6


class _FakeBlockTable:
    """The slice of vLLM's per-group BlockTable that remapping reads."""

    def __init__(self, max_num_reqs: int, block_size: int):
        self.block_size = block_size
        self.cpu = torch.zeros(
            (max_num_reqs, MAX_BLOCKS_PER_ROW), dtype=torch.int32
        )
        self.num_blocks_per_row = np.zeros(max_num_reqs, dtype=np.int32)

    def set_row(self, row: int, block_ids: list[int]) -> None:
        # Leave whatever the previous occupant wrote past the new length: the
        # runner does the same, and stale tails must not define ownership.
        self.cpu[row, : len(block_ids)] = torch.tensor(block_ids, dtype=torch.int32)
        self.num_blocks_per_row[row] = len(block_ids)


class _FakeInputBatch:
    def __init__(self, max_num_reqs: int):
        self.max_num_reqs = max_num_reqs
        self.num_reqs = 0
        self.block_tables = [
            _FakeBlockTable(max_num_reqs, size) for size in BLOCK_SIZES
        ]
        # Mirrors input_batch.block_table.block_tables[group].block_table.cpu
        self.block_table = type(
            "_MultiGroup",
            (),
            {
                "block_tables": [
                    type(
                        "_Group",
                        (),
                        {"block_table": table, "num_blocks_per_row": None},
                    )()
                    for table in self.block_tables
                ]
            },
        )()
        for group, table in zip(self.block_table.block_tables, self.block_tables):
            group.num_blocks_per_row = table.num_blocks_per_row

    def occupy(self, rows: dict[int, dict[int, list[int]]]) -> None:
        """Place ``{row: {group: block_ids}}`` into the batch."""
        self.num_reqs = len(rows)
        for row, per_group in rows.items():
            for group_id, block_ids in per_group.items():
                self.block_tables[group_id].set_row(row, block_ids)


class _FakeReqState:
    """The slice of CachedRequestState that ownership reads."""

    def __init__(self, block_ids):
        self.block_ids = [list(group) for group in block_ids]


class _Runner:
    """Duck-typed ``self`` for the runner's compact-cache helpers."""

    _update_compact_kv_ownership = NeuronModelRunner._update_compact_kv_ownership
    _sync_compact_kv_mappers = NeuronModelRunner._sync_compact_kv_mappers
    _compact_live_row_lengths = NeuronModelRunner._compact_live_row_lengths

    def __init__(self, max_num_reqs: int = 8, max_live_blocks: int | None = None):
        if max_live_blocks is None:
            max_live_blocks = max_num_reqs * MAX_BLOCKS_PER_ROW
        self.requests: dict[str, object] = {}
        self.input_batch = _FakeInputBatch(max_num_reqs)
        self._compact_kv_ownership = _CompactKVBlockOwnership(NUM_GROUPS)
        self._compact_kv_block_mappers = [
            _CompactKVBlockMapper(max_live_blocks, SCHEDULER_NUM_BLOCKS)
            for _ in range(NUM_GROUPS)
        ]

    # -- the two halves of a step ------------------------------------------
    def step(self, scheduler_output: SchedulerOutput) -> None:
        """What execute_model does: update states, then ownership.

        The cached-state bookkeeping mirrors upstream ``_update_states``:
        finished IDs are dropped first (so a resubmission of the same ID
        re-registers as a new request), new blocks are appended, and a
        resumption replaces the whole block list.
        """
        for req_id in scheduler_output.finished_req_ids:
            self.requests.pop(req_id, None)
        for req in scheduler_output.scheduled_new_reqs:
            self.requests[req.req_id] = _FakeReqState(req.block_ids)
        cached = scheduler_output.scheduled_cached_reqs
        for i, req_id in enumerate(cached.req_ids):
            new_block_ids = cached.new_block_ids[i]
            if req_id in cached.resumed_req_ids:
                self.requests[req_id] = _FakeReqState(new_block_ids)
            elif new_block_ids is not None:
                for owned, new in zip(self.requests[req_id].block_ids, new_block_ids):
                    owned.extend(new)
        self._update_compact_kv_ownership(scheduler_output)

    def prepare(self, rows: dict[int, dict[int, list[int]]]) -> list[torch.Tensor]:
        """What _prepare_model_input does: sync, then remap block tables."""
        self.input_batch.occupy(rows)
        self._sync_compact_kv_mappers()
        return [
            mapper.remap_block_table(
                self.input_batch.block_tables[group_id].cpu,
                live_row_lengths=self._compact_live_row_lengths(group_id),
            )
            for group_id, mapper in enumerate(self._compact_kv_block_mappers)
        ]

    def pages(self, req_id: str, group_id: int, block_ids: list[int]) -> list[int]:
        mapper = self._compact_kv_block_mappers[group_id]
        return [mapper.local_block_id(b) for b in block_ids]


def _new(req_id: str, blocks: tuple[list[int], ...]) -> NewRequestData:
    return NewRequestData(
        req_id=req_id,
        prompt_token_ids=[1, 2, 3],
        mm_features=[],
        sampling_params=None,
        pooling_params=None,
        block_ids=blocks,
        num_computed_tokens=0,
        lora_request=None,
    )


def _cached(
    entries: list[tuple[str, tuple[list[int], ...] | None]],
    resumed: set[str] | None = None,
) -> CachedRequestData:
    return CachedRequestData(
        req_ids=[req_id for req_id, _ in entries],
        resumed_req_ids=resumed or set(),
        new_token_ids=[],
        all_token_ids={},
        new_block_ids=[blocks for _, blocks in entries],
        num_computed_tokens=[0] * len(entries),
        num_output_tokens=[0] * len(entries),
    )


def _output(
    new_reqs: list[NewRequestData] | None = None,
    cached: CachedRequestData | None = None,
    finished: set[str] | None = None,
    preempted: set[str] | None = None,
    scheduled: dict[str, int] | None = None,
) -> SchedulerOutput:
    new_reqs = new_reqs or []
    cached = cached or CachedRequestData.make_empty()
    if scheduled is None:
        scheduled = {req.req_id: 1 for req in new_reqs}
        scheduled.update({req_id: 1 for req_id in cached.req_ids})
    return SchedulerOutput(
        scheduled_new_reqs=new_reqs,
        scheduled_cached_reqs=cached,
        num_scheduled_tokens=scheduled,
        total_num_scheduled_tokens=sum(scheduled.values()),
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        num_common_prefix_blocks=[0] * NUM_GROUPS,
        finished_req_ids=finished or set(),
        free_encoder_mm_hashes=[],
        preempted_req_ids=preempted,
    )


# ---------------------------------------------------------------------------
# The lifecycle regression this fix exists for.
# ---------------------------------------------------------------------------


def test_paused_request_keeps_its_pages_while_another_prefills():
    """Prefill A, drop A from the batch to prefill B, then decode A and B.

    With ownership taken from the input batch, B's prefill recycled A's pages
    and overwrote A's live cache. A's pages must be stable and disjoint.
    """
    runner = _Runner()
    a_blocks = ([11, 12], [40])
    b_blocks = ([21, 22, 23], [50, 51])

    runner.step(_output([_new("A", a_blocks)]))
    runner.prepare({0: {0: a_blocks[0], 1: a_blocks[1]}})
    a_pages = [runner.pages("A", g, a_blocks[g]) for g in range(NUM_GROUPS)]

    # B prefills; A is temporarily unscheduled, so it is not in the batch.
    runner.step(_output([_new("B", b_blocks)], scheduled={"B": 3}))
    runner.prepare({0: {0: b_blocks[0], 1: b_blocks[1]}})

    assert [runner.pages("A", g, a_blocks[g]) for g in range(NUM_GROUPS)] == a_pages
    for group_id in range(NUM_GROUPS):
        b_pages = runner.pages("B", group_id, b_blocks[group_id])
        assert not set(a_pages[group_id]) & set(b_pages)

    # Both decode together: A's row must still address A's original pages.
    tables = runner.prepare(
        {
            0: {0: a_blocks[0], 1: a_blocks[1]},
            1: {0: b_blocks[0], 1: b_blocks[1]},
        }
    )
    for group_id in range(NUM_GROUPS):
        row = tables[group_id][0].tolist()
        assert row[: len(a_blocks[group_id])] == a_pages[group_id]


def test_eight_successive_admissions_get_disjoint_stable_pages():
    runner = _Runner(max_num_reqs=8)
    expected: dict[str, list[list[int]]] = {}
    rows: dict[int, dict[int, list[int]]] = {}

    for i in range(8):
        req_id = f"R{i}"
        blocks = ([2 + 2 * i, 3 + 2 * i], [60 + i])
        runner.step(_output([_new(req_id, blocks)]))
        rows[i] = {0: blocks[0], 1: blocks[1]}
        runner.prepare(dict(rows))
        expected[req_id] = [runner.pages(req_id, g, blocks[g]) for g in range(2)]
        # Every earlier admission keeps the pages it started with.
        for prev in range(i):
            prev_id = f"R{prev}"
            prev_blocks = ([2 + 2 * prev, 3 + 2 * prev], [60 + prev])
            assert [
                runner.pages(prev_id, g, prev_blocks[g]) for g in range(2)
            ] == expected[prev_id]

    for group_id in range(NUM_GROUPS):
        allocated = [p for pages in expected.values() for p in pages[group_id]]
        assert len(set(allocated)) == len(allocated)
        assert 0 not in allocated


def test_batch_reordering_and_partial_batches_do_not_move_pages():
    runner = _Runner()
    a = ([11, 12], [40])
    b = ([21], [50])
    runner.step(_output([_new("A", a), _new("B", b)]))
    runner.prepare({0: {0: a[0], 1: a[1]}, 1: {0: b[0], 1: b[1]}})
    before = {
        "A": [runner.pages("A", g, a[g]) for g in range(2)],
        "B": [runner.pages("B", g, b[g]) for g in range(2)],
    }

    # B first, A second (condense() reorders surviving requests).
    tables = runner.prepare({0: {0: b[0], 1: b[1]}, 1: {0: a[0], 1: a[1]}})
    for group_id in range(NUM_GROUPS):
        assert tables[group_id][0].tolist()[: len(b[group_id])] == before["B"][group_id]
        assert tables[group_id][1].tolist()[: len(a[group_id])] == before["A"][group_id]

    # Only A scheduled; B is out of the batch but still owns its pages.
    runner.prepare({0: {0: a[0], 1: a[1]}})
    assert [runner.pages("B", g, b[g]) for g in range(2)] == before["B"]


def test_segmented_prefill_extends_ownership_without_moving_pages():
    runner = _Runner()
    first = ([11, 12], [40])
    runner.step(_output([_new("A", first)]))
    runner.prepare({0: {0: first[0], 1: first[1]}})
    before = [runner.pages("A", g, first[g]) for g in range(2)]

    # Next prefill chunk allocates more blocks for the same request.
    runner.step(_output(cached=_cached([("A", ([13], [41]))])))
    tables = runner.prepare({0: {0: first[0] + [13], 1: first[1] + [41]}})

    assert [runner.pages("A", g, first[g]) for g in range(2)] == before
    assert runner._compact_kv_ownership.block_count("A", 0) == 3
    assert runner._compact_kv_ownership.block_count("A", 1) == 2
    for group_id in range(NUM_GROUPS):
        assert 0 not in tables[group_id][0].tolist()[: 3 - group_id]


def test_completion_releases_pages_for_the_next_request():
    runner = _Runner(max_live_blocks=2)
    runner.step(_output([_new("A", ([11, 12], [40, 41]))]))
    runner.prepare({0: {0: [11, 12], 1: [40, 41]}})
    assert runner._compact_kv_ownership.live_blocks(0) == {11, 12}

    runner.step(_output(finished={"A"}))
    assert runner._compact_kv_ownership.live_blocks(0) == set()

    # The freed pages are now available to a new request.
    runner.step(_output([_new("B", ([11, 30], [40, 60]))]))
    tables = runner.prepare({0: {0: [11, 30], 1: [40, 60]}})
    for group_id in range(NUM_GROUPS):
        assert sorted(tables[group_id][0].tolist()[:2]) == [1, 2]


def test_resubmitted_request_id_is_a_separate_lifetime():
    runner = _Runner()
    runner.step(_output([_new("A", ([11], [40]))]))
    runner.prepare({0: {0: [11], 1: [40]}})

    # Aborted and resubmitted with the same ID in one step: the finished
    # lifetime is released before the new allocation is recorded.
    runner.step(_output([_new("A", ([77], [90]))], finished={"A"}))
    assert runner._compact_kv_ownership.live_blocks(0) == {77}
    assert runner._compact_kv_ownership.live_blocks(1) == {90}
    runner.prepare({0: {0: [77], 1: [90]}})
    assert runner._compact_kv_block_mappers[0].local_block_id(11) == 0


def test_preemption_releases_and_resumption_replaces_the_allocation():
    runner = _Runner()
    runner.step(_output([_new("A", ([11, 12], [40]))]))
    runner.prepare({0: {0: [11, 12], 1: [40]}})

    runner.step(_output(preempted={"A"}, scheduled={}))
    assert runner._compact_kv_ownership.live_blocks(0) == set()

    # Resumption reports the whole new allocation, not an addition.
    runner.step(
        _output(cached=_cached([("A", ([31, 32, 33], [70]))], resumed={"A"}))
    )
    assert runner._compact_kv_ownership.live_blocks(0) == {31, 32, 33}
    runner.prepare({0: {0: [31, 32, 33], 1: [70]}})
    assert runner._compact_kv_block_mappers[0].local_block_id(11) == 0


def test_cancellation_without_a_finished_id_still_releases():
    runner = _Runner()
    runner.step(_output([_new("A", ([11], [40])), _new("B", ([21], [50]))]))
    runner.prepare({0: {0: [11], 1: [40]}, 1: {0: [21], 1: [50]}})

    # An abort path that drops the cached state without reporting the ID.
    runner.requests.pop("A")
    runner.step(_output(scheduled={"B": 1}))
    assert runner._compact_kv_ownership.live_blocks(0) == {21}


def test_stale_batch_rows_cannot_keep_a_finished_request_alive():
    runner = _Runner()
    runner.step(_output([_new("A", ([11, 12], [40]))]))
    runner.prepare({0: {0: [11, 12], 1: [40]}})

    runner.step(_output(finished={"A"}))
    runner.step(_output([_new("B", ([21], [50]))]))
    # Row 0 still holds A's block IDs past B's shorter row; row 1 is padding.
    tables = runner.prepare({0: {0: [21], 1: [50]}})
    assert runner._compact_kv_ownership.live_blocks(0) == {21}
    assert tables[0][0].tolist()[1:] == [0] * (MAX_BLOCKS_PER_ROW - 1)


def test_block_table_and_slot_mapping_agree_for_every_group():
    runner = _Runner()
    a = ([11, 12], [40])
    b = ([21], [50])
    runner.step(_output([_new("A", a), _new("B", b)]))
    tables = runner.prepare({0: {0: a[0], 1: a[1]}, 1: {0: b[0], 1: b[1]}})

    for group_id, mapper in enumerate(runner._compact_kv_block_mappers):
        block_size = BLOCK_SIZES[group_id]
        for row, blocks in enumerate((a[group_id], b[group_id])):
            slots = np.array(
                [block * block_size + 1 for block in blocks], dtype=np.int64
            )
            remapped = mapper.remap_slot_mapping(
                slots, block_size, num_valid_tokens=len(blocks)
            )
            assert (remapped // block_size).tolist() == tables[group_id][
                row
            ].tolist()[: len(blocks)]


def test_capacity_overflow_is_rejected_explicitly():
    runner = _Runner(max_live_blocks=2)
    runner.step(_output([_new("A", ([11, 12], [40]))]))
    runner.prepare({0: {0: [11, 12], 1: [40]}})

    # A is paused (still owning both pages) while B needs a third.
    runner.step(_output([_new("B", ([21], [50]))], scheduled={"B": 1}))
    with pytest.raises(RuntimeError, match="needs 3 live blocks"):
        runner.prepare({0: {0: [21], 1: [50]}})


def test_randomized_lifecycles_preserve_page_identity_and_disjointness():
    """The two invariants, checked after every step of a long random mix.

    A live request's physical pages never move, and no two live requests ever
    share one. The mix admits, pauses (drops from the batch without
    unscheduling), preempts, resumes, finishes and resubmits, which is the
    space the eight-slot deployment actually walks through.
    """
    import random

    rng = random.Random(20260910)
    runner = _Runner(max_num_reqs=8)
    # A private slice of the scheduler's block space per lifetime, so the
    # "scheduler never double-allocates" guarantee holds without modelling a
    # block allocator here.
    next_block = 1
    live: dict[str, tuple[list[int], list[int]]] = {}
    paused: set[str] = set()
    seen_pages: dict[str, list[list[int]]] = {}
    admissions = 0

    for _ in range(120):
        finished, new_reqs, cached_entries, resumed, preempted = set(), [], [], set(), set()
        action = rng.choice(
            ["admit", "grow", "pause", "wake", "preempt", "finish", "resubmit"]
        )
        candidates = sorted(live)

        if action == "admit" and len(live) < 8:
            req_id = f"R{admissions}"
            admissions += 1
            blocks = ([next_block, next_block + 1], [next_block + 2])
            next_block += 3
            new_reqs.append(_new(req_id, blocks))
            live[req_id] = ([*blocks[0]], [*blocks[1]])
        elif action == "grow" and candidates:
            req_id = rng.choice(candidates)
            if req_id not in paused:
                cached_entries.append((req_id, ([next_block], [])))
                live[req_id][0].append(next_block)
                next_block += 1
        elif action == "pause" and candidates:
            # Not scheduled this step, but still cached and still live.
            pass
        elif action == "wake" and paused:
            req_id = rng.choice(sorted(paused))
            resumed.add(req_id)
            blocks = ([next_block, next_block + 1], [next_block + 2])
            next_block += 3
            cached_entries.append((req_id, blocks))
            live[req_id] = ([*blocks[0]], [*blocks[1]])
            paused.discard(req_id)
            seen_pages.pop(req_id, None)
        elif action == "preempt" and candidates:
            req_id = rng.choice(candidates)
            preempted.add(req_id)
            paused.add(req_id)
            seen_pages.pop(req_id, None)
        elif action == "finish" and candidates:
            req_id = rng.choice(candidates)
            finished.add(req_id)
            live.pop(req_id)
            paused.discard(req_id)
            seen_pages.pop(req_id, None)
        elif action == "resubmit" and candidates:
            req_id = rng.choice(candidates)
            finished.add(req_id)
            blocks = ([next_block, next_block + 1], [next_block + 2])
            next_block += 3
            new_reqs.append(_new(req_id, blocks))
            live[req_id] = ([*blocks[0]], [*blocks[1]])
            paused.discard(req_id)
            seen_pages.pop(req_id, None)

        if next_block + 4 >= SCHEDULER_NUM_BLOCKS:
            break

        scheduled = {req.req_id: 1 for req in new_reqs}
        scheduled.update({req_id: 1 for req_id, _ in cached_entries})
        runner.step(
            _output(
                new_reqs,
                _cached(cached_entries, resumed=resumed) if cached_entries else None,
                finished=finished,
                preempted=preempted or None,
                scheduled=scheduled,
            )
        )

        # Only the scheduled requests are in the batch; everything else is
        # live but absent, which is the case the fix is about.
        rows = {}
        for row, req_id in enumerate(sorted(scheduled)):
            if req_id in live:
                rows[row] = {0: live[req_id][0], 1: live[req_id][1]}
        runner.prepare(rows)

        active = [r for r in live if r not in paused]
        for req_id in active:
            pages = [
                runner.pages(req_id, group, live[req_id][group]) for group in range(2)
            ]
            assert all(0 not in group_pages for group_pages in pages), req_id
            previous = seen_pages.get(req_id)
            if previous is not None:
                # Growth appends pages; it must never move the ones the
                # request is already using.
                for group, before in enumerate(previous):
                    assert pages[group][: len(before)] == before, (
                        f"{req_id} group {group} pages moved: "
                        f"{before} -> {pages[group]}"
                    )
            seen_pages[req_id] = pages

        # Per group: each cache group has its own physical extent, so page 1
        # of group 0 and page 1 of group 1 are different pages.
        for group in range(NUM_GROUPS):
            flat = [p for req_id in active for p in seen_pages[req_id][group]]
            assert len(set(flat)) == len(flat), (
                f"two live requests share a page in group {group}"
            )

    assert admissions > 8, "the mix never got past the first eight admissions"


def test_ownership_rejects_a_group_count_mismatch():
    ownership = _CompactKVBlockOwnership(NUM_GROUPS)
    with pytest.raises(ValueError, match="expected block IDs for 2"):
        ownership.refresh({"A": ([1, 2],)})


def test_a_preempted_request_stays_released_until_it_resumes():
    """Its cached state survives preemption, but its block IDs are stale."""
    runner = _Runner()
    runner.step(_output([_new("A", ([11, 12], [40])), _new("B", ([21], [50]))]))
    runner.prepare({0: {0: [11, 12], 1: [40]}, 1: {0: [21], 1: [50]}})

    runner.step(_output(preempted={"A"}, scheduled={"B": 1}))
    assert runner._compact_kv_ownership.live_blocks(0) == {21}

    # Several steps pass with A cached but not scheduled; it must not creep
    # back into the live set off its stale block IDs.
    runner.step(_output(cached=_cached([("B", None)]), scheduled={"B": 1}))
    assert runner._compact_kv_ownership.live_blocks(0) == {21}
    assert "A" in runner.requests
