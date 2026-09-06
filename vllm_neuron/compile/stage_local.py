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
    "stage_local_device_identity",
    "stage_local_ranks",
    "stage_artifact_namespace",
]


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
