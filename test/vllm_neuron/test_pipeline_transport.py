# SPDX-License-Identifier: Apache-2.0
"""The activation transport between pipeline stages, over real Gloo/TCP.

These run four actual processes with a real ``torch.distributed`` rendezvous, so
the sends and receives really cross process boundaries. That matters: a
single-process fake would exercise the header encoding and nothing else, and the
questions worth asking here -- does rank *t* of stage *k* reach rank *t* of stage
*k+1*, does a step-count skew get caught at the boundary, does a stalled peer
surface as an error instead of a hang -- are all questions about two processes
disagreeing.

No Neuron device is involved. The transport moves host tensors by construction:
the sender materializes its activation on the CPU and the receiver copies back to
its own device, precisely so a stage boundary can fall across a host boundary
with nothing but TCP between them.
"""

import os

import pytest

torch = pytest.importorskip("torch")

import torch.distributed as dist  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402

from vllm_neuron.parallel.pipeline import PipelineStage  # noqa: E402
from vllm_neuron.parallel.pipeline_transport import (  # noqa: E402
    PipelineTransport,
    PipelineTransportError,
)

HIDDEN = 16
TOKENS = 8


def _make_transport(rank: int, pp_size: int, tp_size: int, timeout_s: float = 30.0):
    """Build this rank's column group and transport, mirroring production setup."""
    from datetime import timedelta

    pp_rank = rank // tp_size
    tp_position = rank % tp_size
    stage = PipelineStage.build(
        pp_rank, pp_size, num_layers=pp_size * 2, tensor_parallel_size=tp_size
    )

    my_group = None
    for t in range(tp_size):
        ranks = [pp * tp_size + t for pp in range(pp_size)]
        group = dist.new_group(
            ranks=ranks, backend="gloo", timeout=timedelta(seconds=timeout_s)
        )
        if rank in ranks:
            my_group = group

    prev = None if stage.is_first else (pp_rank - 1) * tp_size + tp_position
    nxt = None if stage.is_last else (pp_rank + 1) * tp_size + tp_position
    return stage, PipelineTransport(my_group, prev, nxt, timeout_s)


def _run(fn, world_size: int, port: int, *args):
    """Spawn ``world_size`` processes running ``fn`` and assert all succeeded."""
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    procs = [
        ctx.Process(target=_entry, args=(fn, rank, world_size, port, queue, args))
        for rank in range(world_size)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=180)

    results = {}
    while not queue.empty():
        rank, ok, payload = queue.get()
        results[rank] = (ok, payload)

    for p in procs:
        if p.is_alive():  # pragma: no cover - only on a hang
            p.terminate()
            pytest.fail("a pipeline worker hung")

    assert len(results) == world_size, f"only {sorted(results)} reported"
    for rank, (ok, payload) in sorted(results.items()):
        assert ok, f"rank {rank} failed: {payload}"
    return {rank: payload for rank, (_, payload) in results.items()}


def _entry(fn, rank, world_size, port, queue, args):  # pragma: no cover - subprocess
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        dist.init_process_group("gloo", rank=rank, world_size=world_size)
        payload = fn(rank, world_size, *args)
        queue.put((rank, True, payload))
    except Exception as exc:  # noqa: BLE001 - reported to the parent
        import traceback

        queue.put((rank, False, f"{exc}\n{traceback.format_exc()}"))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


# ---------------------------------------------------------------------------
# The happy path: a chain of stages, layout preserved
# ---------------------------------------------------------------------------


def _chain(rank, world_size, pp_size, tp_size, steps):  # pragma: no cover - subprocess
    """Each stage adds 1 to what it receives; the last reports the total."""
    stage, transport = _make_transport(rank, pp_size, tp_size)
    device = torch.device("cpu")
    seen = []
    for step in range(steps):
        if stage.is_first:
            hidden = torch.full(
                (TOKENS, HIDDEN), float(step), dtype=torch.bfloat16
            )
        else:
            hidden = transport.recv_activations(
                (TOKENS, HIDDEN), torch.bfloat16, device, step
            )
        hidden = hidden + 1
        if stage.is_last:
            seen.append(float(hidden[0, 0]))
        else:
            transport.send_activations(hidden, step)
    return seen


@pytest.mark.parametrize("pp_size, tp_size", [(2, 1), (4, 1), (2, 2)])
def test_activations_traverse_every_stage_in_order(pp_size, tp_size):
    results = _run(
        _chain, pp_size * tp_size, 29610 + pp_size * 10 + tp_size, pp_size, tp_size, 3
    )
    # Only the last stage's ranks report. Each of the pp_size stages added 1,
    # so step s arrives at the end as s + pp_size.
    last_stage_ranks = range((pp_size - 1) * tp_size, pp_size * tp_size)
    for rank in last_stage_ranks:
        assert results[rank] == [float(s + pp_size) for s in range(3)], rank
    # Earlier stages report nothing: they never produce a final value.
    for rank in range((pp_size - 1) * tp_size):
        assert results[rank] == []


def _layout(rank, world_size, shape):  # pragma: no cover - subprocess
    """Send an arbitrary-shaped tensor through and return what came out."""
    stage, transport = _make_transport(rank, 2, 1)
    torch.manual_seed(7)
    reference = torch.randn(*shape, dtype=torch.float32).to(torch.bfloat16)
    if stage.is_first:
        transport.send_activations(reference, 0)
        return None
    got = transport.recv_activations(shape, torch.bfloat16, torch.device("cpu"), 0)
    assert got.shape == reference.shape
    assert got.dtype == reference.dtype
    assert torch.equal(got, reference), "the transport must not alter the payload"
    return "ok"


@pytest.mark.parametrize(
    "shape",
    [
        (TOKENS, HIDDEN),  # decode: replicated rows
        (TOKENS // 2, HIDDEN),  # prefill under TP=2: this rank's sequence shard
    ],
)
def test_payload_crosses_unchanged_in_both_layouts(shape):
    """Sequence-sharded prefill and replicated decode are both passed through as-is."""
    results = _run(_layout, 2, 29650 + shape[0], shape)
    assert results[1] == "ok"


# ---------------------------------------------------------------------------
# Metadata validation
# ---------------------------------------------------------------------------


def _mismatch(rank, world_size, kind):  # pragma: no cover - subprocess
    stage, transport = _make_transport(rank, 2, 1, timeout_s=20.0)
    if stage.is_first:
        # The receiver rejects this transfer at the header and abandons the
        # rest of it, which closes the connection under the sender's feet. That
        # is the intended shape of the failure -- the point is that the *bad*
        # side is the one that reports a specific error -- so the sender only
        # has to not mask it with an unrelated one.
        try:
            transport.send_activations(
                torch.zeros(TOKENS, HIDDEN, dtype=torch.bfloat16), step_id=0
            )
        except PipelineTransportError:
            pass
        return None

    expect = {
        "step": ((TOKENS, HIDDEN), torch.bfloat16, 1),
        "shape": ((TOKENS, HIDDEN * 2), torch.bfloat16, 0),
        "dtype": ((TOKENS, HIDDEN), torch.float32, 0),
    }[kind]
    with pytest.raises(PipelineTransportError) as excinfo:
        transport.recv_activations(expect[0], expect[1], torch.device("cpu"), expect[2])
    return str(excinfo.value)


@pytest.mark.parametrize(
    "kind, expected",
    [
        ("step", "pipeline step mismatch"),
        ("shape", "activation shape mismatch"),
        ("dtype", "activation dtype mismatch"),
    ],
)
def test_a_desynchronized_boundary_is_named_not_silently_consumed(kind, expected):
    """A wrong-but-well-formed buffer is the failure worth catching.

    Without the header the receiver would happily read the right number of
    bytes from the wrong step and run a forward pass on stale activations --
    producing text, and the wrong text.
    """
    results = _run(_mismatch, 2, 29670 + len(kind), kind)
    assert expected in results[1]


# ---------------------------------------------------------------------------
# Endpoints and failure
# ---------------------------------------------------------------------------


def _endpoints(rank, world_size):  # pragma: no cover - subprocess
    stage, transport = _make_transport(rank, 4, 1)
    if stage.is_first:
        with pytest.raises(PipelineTransportError, match="no predecessor"):
            transport.recv_activations((1, 1), torch.bfloat16, torch.device("cpu"), 0)
    if stage.is_last:
        with pytest.raises(PipelineTransportError, match="no successor"):
            transport.send_activations(torch.zeros(1, 1, dtype=torch.bfloat16), 0)
    return (transport.prev_global_rank, transport.next_global_rank)


def test_the_ends_of_the_pipeline_have_no_neighbour_to_talk_to():
    results = _run(_endpoints, 4, 29690)
    assert results == {
        0: (None, 1),
        1: (0, 2),
        2: (1, 3),
        3: (2, None),
    }


def _peer_dies(rank, world_size):  # pragma: no cover - subprocess
    """Stage 0 raises before sending; stage 1 must not wait forever."""
    stage, transport = _make_transport(rank, 2, 1, timeout_s=5.0)
    if stage.is_first:
        return "stage 0 exited without sending"
    with pytest.raises(PipelineTransportError) as excinfo:
        transport.recv_activations(
            (TOKENS, HIDDEN), torch.bfloat16, torch.device("cpu"), 0
        )
    return str(excinfo.value)


def test_a_stalled_upstream_stage_times_out_rather_than_hanging():
    """The bounded timeout is the pipeline's only liveness mechanism.

    A worker that raises does not die -- MultiprocExecutor logs the exception
    and keeps looping, and only the output rank's reply is ever read. Without a
    timeout the downstream stage would block in recv forever and the engine
    would wait on a reply that never comes.
    """
    results = _run(_peer_dies, 2, 29700)
    assert "may have died or stalled" in results[1]
    assert "timeout 5.0s" in results[1]
