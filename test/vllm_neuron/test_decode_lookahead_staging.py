# SPDX-License-Identifier: Apache-2.0
"""Staged decode-lookahead inputs (``decode_lookahead_stage_steps``).

The per-step lookahead uploaded each next step's position, cached length, M-RoPE
position and KV slots on a side stream and made the next graph wait on that copy.
Copies only run once the current graph retires, so every step paid the copy plus
TorchNeuron noticing it (most of the ~1.6 ms between decode graphs). Staging uploads
the inputs for a whole run of future steps at once. These tests pin what is staged:
the same values the per-step path computes, never across a KV-block boundary or past
max_model_len, one wait per batch, and a rebuild when the request or position changes.
The streams and events are replaced by recording fakes, so this runs on the CPU.
"""

import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from vllm_neuron.vllm.worker import direct_decode  # noqa: E402
from vllm_neuron.vllm.worker.direct_decode import DirectDecodeDispatch  # noqa: E402


class _Events:
    def __init__(self):
        self.recorded = 0
        self.waits = []


@pytest.fixture
def neuron(monkeypatch):
    log = _Events()

    class Event:
        def record(self):
            log.recorded += 1

    class Stream:
        def wait_event(self, event):
            log.waits.append(event)

    main = Stream()

    class _Ctx:
        def __init__(self, s):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    fake = types.SimpleNamespace(Event=Event, Stream=Stream, stream=_Ctx, current_stream=lambda: main)
    monkeypatch.setattr(torch, "neuron", fake, raising=False)
    return log


BLOCK = 32
MAX_LEN = 4096


def _dispatch(position, slot0, groups=(0, 1), max_model_len=MAX_LEN, delta=0, steps=32):
    runner = types.SimpleNamespace(
        input_batch=types.SimpleNamespace(block_table=types.SimpleNamespace(block_tables=[
            types.SimpleNamespace(block_size=BLOCK, slot_mapping=types.SimpleNamespace(np=[slot0 + 1000 * g]))
            for g in groups])),
        _compact_kv_block_mappers=None,
        max_model_len=max_model_len,
        requests={"r": types.SimpleNamespace(mrope_position_delta=delta, sampling_params=None, output_token_ids=[])},
        neuron_config=types.SimpleNamespace(decode_lookahead_stage_steps=steps),
        host_sampling_reasons=lambda req: (),
    )
    d = DirectDecodeDispatch()
    d.runner = runner
    d.stats = {"hits": 0, "launched": 0, "discarded": 0, "skipped": 0, "host_sampled": 0}
    # args: 0 token, 1 position, 2 cached, 3 rotary (3 sections), 4/5 slots of groups 0/1, 6 a constant
    d.lookahead = [(0, "token", None), (1, "position", None), (2, "cached", None), (3, "rotary", None),
                   (4, "slot", 0), (5, "slot", 1), (6, "const", None)]
    args = [torch.tensor([7], dtype=torch.int32), torch.tensor([position], dtype=torch.int32),
            torch.tensor([position], dtype=torch.int32), torch.full((3, 1), position + delta, dtype=torch.int32),
            torch.tensor([slot0]), torch.tensor([slot0 + 1000]), torch.tensor([42.0])]
    launched = []
    d.executor = lambda *a: (launched.append(a), (torch.tensor([9], dtype=torch.int32),))[1]
    d.output_spec = [(0, (1,))]
    return d, args, launched


def test_stages_the_values_the_per_step_path_would_upload(neuron):
    d, args, launched = _dispatch(position=100, slot0=5100, delta=3)
    sampled = torch.tensor([11], dtype=torch.int32)
    pending = d._queue_next(args, sampled, "r", 100)
    assert pending.position == 101
    nxt = launched[-1]
    assert int(nxt[0]) == 11  # the device token
    assert int(nxt[1]) == 101 and int(nxt[2]) == 101
    assert nxt[3].tolist() == [[104]] * 3  # position + mrope delta, every section
    assert int(nxt[4]) == 5101 and int(nxt[5]) == 6101
    assert pending.slots == {0: 5101, 1: 6101}
    assert nxt[6] is args[6]  # constants pass through


def test_one_wait_per_batch_then_none(neuron):
    d, args, launched = _dispatch(position=100, slot0=5100)
    sampled = torch.tensor([11], dtype=torch.int32)
    for position in range(100, 104):
        d._queue_next(args, sampled, "r", position)
    assert len(neuron.waits) == 1  # the batch upload, waited on once
    assert d.stats["staged_batches"] == 1
    assert [int(a[1]) for a in launched] == [101, 102, 103, 104]
    assert [int(a[4]) for a in launched] == [5101, 5102, 5103, 5104]


def test_never_stages_across_a_block_boundary(neuron):
    d, args, launched = _dispatch(position=60, slot0=60)  # positions 61..63, then 64 starts a block
    sampled = torch.tensor([11], dtype=torch.int32)
    d._queue_next(args, sampled, "r", 60)
    assert sorted(d._stage["inputs"]) == [61, 62, 63]
    assert d._queue_next(args, sampled, "r", 63) is None  # 64 % 32 == 0: skipped, as per step
    assert d.stats["skipped"] == 1


def test_never_stages_past_max_model_len(neuron):
    d, args, _ = _dispatch(position=4090, slot0=4090, max_model_len=4094)
    d._queue_next(args, torch.tensor([11], dtype=torch.int32), "r", 4090)
    assert max(d._stage["inputs"]) == 4093


def test_a_new_request_or_an_unstaged_position_rebuilds(neuron):
    d, args, _ = _dispatch(position=100, slot0=5100)
    sampled = torch.tensor([11], dtype=torch.int32)
    d._queue_next(args, sampled, "r", 100)
    first = d._stage
    d.runner.requests["s"] = d.runner.requests["r"]
    d._queue_next(args, sampled, "s", 100)
    assert d._stage is not first and d._stage["request"] == "s"
    second = d._stage
    d._queue_next(args, sampled, "s", 110)  # position 111 is staged: reuse
    assert d._stage is second
    d.runner.input_batch.block_table.block_tables[0].slot_mapping.np[0] = 5140
    d.runner.input_batch.block_table.block_tables[1].slot_mapping.np[0] = 6140
    d._queue_next(args, sampled, "s", 140)  # 141 was never staged (past the boundary at 128)
    assert d._stage is not second and min(d._stage["inputs"]) == 141
    assert len(neuron.waits) == 3


def test_per_step_path_is_unchanged_when_staging_is_off(neuron):
    d, args, launched = _dispatch(position=100, slot0=5100, steps=0)
    d._queue_next(args, torch.tensor([11], dtype=torch.int32), "r", 100)
    assert d._stage is None
    assert int(launched[-1][1]) == 101 and len(neuron.waits) == 1
