# SPDX-License-Identifier: Apache-2.0
"""Global-rank to stage-local translation for the Neuron runtime.

Everything the Neuron runtime is told about parallelism is *stage-local*. A
pipeline stage running TP=2 owns a two-participant communicator numbered 0 and
1, no matter whether its ranks are global 0-1 or global 6-7. The pipeline never
crosses that boundary with a device collective — activations go over TCP
instead — so the runtime on each stage never learns that other stages exist.

Torch's world, by contrast, is global: ``dist.get_rank()`` on stage 3 of a TP=2
pipeline returns 6, and a process group's ranks come back as ``[6, 7]``. Handing
either number to the runtime asks for a replica the communicator does not have.

This module is the single place that translation happens, so tracing, collective
lowering and executable loading cannot drift apart on it. At PP=1 every function
here is the identity, which is why single-stage behaviour is unchanged.
"""

from __future__ import annotations

import logging

import torch.distributed as dist

logger = logging.getLogger(__name__)

__all__ = [
    "STAGE_LOCAL_XLA_OVERRIDES",
    "stage_local_device_identity",
    "stage_local_ranks",
    "stage_artifact_namespace",
    "assert_stage_local_replica_groups",
    "offending_hlo_replica_groups",
]

#: ``_c10d_functional`` ops that have a stage-local XLA lowering.
#:
#: Registering a lowering in :mod:`vllm_neuron.overrides.xla_collectives` is the
#: *only* thing that makes a collective's replica group stage-local in the
#: emitted HLO. An op absent from here still lowers -- via torch_xla's own XLA
#: kernel, which resolves the process group to **global** ranks -- and those get
#: baked into the NEFF. The runtime discards the out-of-range ones at load,
#: logging one line per rank:
#:
#:     ENC:enc_parse_replica_groups ... replica groups have device_id 4 that
#:     is out of range
#:
#: and then generates correct-looking output anyway. Writing
#: ``node.meta["replica_groups"]`` in an FX pass does **not** achieve this:
#: that metadata feeds a debug header and the compile-cache key, and nothing
#: lowers from it.
#:
#: Declared here rather than in ``xla_collectives`` so the audit in
#: ``CollectiveReplicaGroupsPass`` can read it without importing torch_xla.
#: ``xla_collectives`` asserts at import that its registrations match, so the
#: two cannot drift.
STAGE_LOCAL_XLA_OVERRIDES = frozenset(
    {
        "all_reduce",
        "all_gather_into_tensor",
        "reduce_scatter_tensor",
        "all_to_all_single",
    }
)


def _stage():
    """Return the pipeline stage descriptor, or None outside a pipeline.

    Imported lazily and defensively: the compile backend runs in contexts (CPU
    compile, standalone tracing tools) where the parallel state was never
    initialized, and those must keep behaving as a single whole model.
    """
    try:
        from vllm_neuron.parallel.pipeline import pipeline_stage_or_none

        return pipeline_stage_or_none()
    except Exception:  # pragma: no cover - defensive; PP is simply not active
        return None


def stage_local_device_identity() -> tuple[int, int]:
    """Return ``(device_id, device_count)`` for this rank's Neuron executable.

    ``device_count`` is the number of replicas the stage's communicator spans
    (its tensor-parallel degree) and ``device_id`` is this rank's position in it.

    At PP=1 this is ``(dist.get_rank(), dist.get_world_size())`` exactly as
    before — one stage means the global world *is* the stage.
    """
    if not dist.is_initialized():
        return 0, 1

    global_rank = dist.get_rank()
    world_size = dist.get_world_size()

    stage = _stage()
    if stage is None or not stage.enabled:
        return global_rank, world_size

    return stage.to_stage_local_rank(global_rank), stage.tensor_parallel_size


def stage_local_ranks(global_ranks: list[int]) -> list[int]:
    """Renumber a collective's replica group into its stage's local numbering.

    Raises if the group spans more than one stage — that would be a Neuron
    collective crossing a pipeline boundary, which this design does not
    provide transport for and must not silently renumber into something that
    happens to be in range.
    """
    stage = _stage()
    if stage is None or not stage.enabled:
        return list(global_ranks)
    return stage.to_stage_local_ranks(list(global_ranks))


def stage_artifact_namespace() -> str:
    """A path/cache-key fragment identifying this stage, or "" outside a pipeline.

    Two stages of one pipeline can be shape-identical — same layer count, same
    TP, same buckets — and would otherwise trace to the same graph, land on the
    same compile-cache key and write captures into the same directory. Mixing
    them up would bind stage 1's weights behind stage 0's key. This fragment
    keeps them apart, and stays empty at PP=1 so existing cache entries and
    capture paths are untouched.
    """
    stage = _stage()
    if stage is None or not stage.enabled:
        return ""
    return stage.signature()


def offending_hlo_replica_groups(hlo_module) -> list:
    """Replica groups in an emitted HLO that name a rank this stage lacks.

    The last line of defence, and the only one that inspects what is actually
    handed to the compiler. The two earlier checks each look at a proxy:

    * ``CollectiveReplicaGroupsPass`` writes ``node.meta["replica_groups"]``,
      which feeds a debug header and the compile-cache key. Nothing lowers
      from it, so a graph can be entirely "translated" and still compile to a
      NEFF full of global ranks.
    * ``STAGE_LOCAL_XLA_OVERRIDES`` covers ops reached through
      ``_c10d_functional``. A replica group emitted by a NKI kernel, or
      synthesized by the toolchain, never passes through there at all.

    A group that escapes the stage does not fail. The runtime discards the
    out-of-range ids at load, logging

        ENC:enc_parse_replica_groups ... replica groups have device_id 4 that
        is out of range

    one line per rank, and then generates plausible output from whatever
    in-range subset survives. It cannot occur at PP=1, where every global rank
    id is already in range, so no single-host run says anything about it.

    Returns ``(opcode, groups)`` pairs, empty outside a pipeline.
    """
    stage = _stage()
    if stage is None or not stage.enabled:
        return []

    limit = stage.tensor_parallel_size
    offenders = []
    for computation in getattr(hlo_module, "computations", []):
        for instruction in getattr(computation, "instructions", []):
            groups = getattr(instruction, "replica_groups", None)
            if not groups:
                continue
            ids = [tuple(g.replica_ids) for g in groups]
            if any(r >= limit or r < 0 for g in ids for r in g):
                offenders.append((instruction.opcode, ids))
    return offenders


def assert_stage_local_replica_groups(hlo_module, where: str = "") -> None:
    """Refuse to compile an HLO whose replica groups escape this stage."""
    offenders = offending_hlo_replica_groups(hlo_module)
    if not offenders:
        return

    stage = _stage()
    detail = "; ".join(f"{opcode} {groups}" for opcode, groups in offenders[:8])
    raise RuntimeError(
        f"pipeline: {len(offenders)} HLO instruction(s){' in ' + where if where else ''} "
        f"carry replica groups outside stage {stage.stage_index}, which spans "
        f"{stage.tensor_parallel_size} replicas numbered 0..{stage.tensor_parallel_size - 1}: "
        f"{detail}. Those global ranks would be baked into the NEFF and silently "
        "discarded by the runtime at load ('replica groups have device_id N that "
        "is out of range'), leaving output that looks correct. Every replica group "
        "reaching the compiler must be stage-local -- see "
        "vllm_neuron.compile.stage_local."
    )
