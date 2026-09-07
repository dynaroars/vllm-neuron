# SPDX-License-Identifier: Apache-2.0
"""FX pass that writes replica group ranks into collective call nodes."""

import logging
from typing import Dict, List, Tuple

import torch
import torch.distributed as dist
from torch.distributed.distributed_c10d import _resolve_process_group

from .base import FXPass

logger = logging.getLogger(__name__)

#: Collective ops whose **last positional argument** is a ``group_name``.
#:
#: Built by walking the ``_c10d_functional`` namespaces rather than listing
#: five by hand. The hand-written list missed the ``*_coalesced`` variants and
#: the whole ``_c10d_functional_autograd`` namespace, and an op that is missed
#: does not fail -- it reaches the NEFF with **global** ranks, and the runtime
#: discards them with
#:
#:     ENC:enc_parse_replica_groups ... replica groups have device_id 4 that
#:     is out of range
#:
#: one line per rank, at load time, in a log nobody greps. Under PP=4 x TP=4
#: that was every rank from 4 to 15.
#:
#: Point-to-point (``isend``/``irecv``/``batch_p2p_ops``) is deliberately
#: excluded: it does not take a replica group, and under this design the
#: pipeline's p2p traffic is TCP/gloo rather than a device collective.
_P2P_OPS = {"isend", "irecv", "batch_p2p_ops"}
_NOT_COLLECTIVES = {"wait_tensor", "name"}


def _discover_collective_ops() -> set:
    ops = set()
    for namespace in ("_c10d_functional", "_c10d_functional_autograd"):
        ns = getattr(torch.ops, namespace, None)
        if ns is None:
            continue
        for attr in dir(ns):
            if attr.startswith("_") or attr in _NOT_COLLECTIVES or attr in _P2P_OPS:
                continue
            op = getattr(ns, attr, None)
            if op is not None:
                ops.add(op)
    return ops


COLLECTIVE_OPS = _discover_collective_ops()


class CollectiveReplicaGroupsPass(FXPass):
    """Resolve process group names in collective call nodes to explicit replica group ranks.

    Collective ops in the FX graph reference process groups by an opaque
    ``group_name`` string.  This pass resolves each ``group_name`` to the
    concrete list of ranks via ``torch.distributed`` and writes the result
    into ``node.meta["replica_groups"]`` so downstream consumers (e.g. HLO
    lowering) can access the rank information without re-resolving at runtime.
    """

    @property
    def name(self) -> str:
        return "collective_replica_groups"

    def run(
        self, gm: torch.fx.GraphModule, **kwargs
    ) -> Tuple[torch.fx.GraphModule, Dict]:
        resolved_count = 0
        group_cache: Dict[str, List[int]] = {}

        for node in gm.graph.nodes:
            if node.op != "call_function" or node.target not in COLLECTIVE_OPS:
                continue

            group_name = self._extract_group_name(node)
            if group_name is None:
                continue

            if group_name not in group_cache:
                group_cache[group_name] = self._resolve_ranks(group_name)

            ranks = group_cache[group_name]
            node.meta["replica_groups"] = [ranks]
            resolved_count += 1
            logger.debug(
                f"Wrote replica_groups={ranks} for {node.target} (group={group_name})"
            )

        untranslated = self._untranslated_collectives(gm)
        if untranslated:
            # An op without a stage-local XLA lowering carries *global* ranks
            # into the HLO. The runtime discards the out-of-range entries at
            # load, logging one line per rank, and then generates
            # correct-looking output anyway -- so the symptom is a wall of ENC
            # warnings in a log nobody greps, not a failure. It also cannot
            # appear on a single host, where every global rank id is already in
            # range, which is why a passing PP=1 run proves nothing about it.
            #
            # Under a pipeline this is refused rather than warned about: a
            # warning is exactly the channel that let it survive unnoticed.
            names = sorted({str(t) for t in untranslated})
            message = (
                f"{len(untranslated)} collective node(s) have no stage-local "
                f"XLA lowering: {names}. torch_xla will resolve their process "
                "group to global ranks and bake those into the NEFF "
                "('replica groups have device_id N that is out of range'). "
                "Register a _stage_local_impl for the op in "
                "vllm_neuron.overrides.xla_collectives."
            )
            if self._pipeline_active():
                raise RuntimeError("pipeline: " + message)
            logger.warning("%s", message)

        return gm, {
            "resolved_count": resolved_count,
            "untranslated_collectives": len(untranslated),
        }

    @staticmethod
    def _pipeline_active() -> bool:
        """True when a pipeline stage is active, so global ranks are unsafe.

        At PP=1 the global rank *is* the stage-local one, so an untranslated
        collective is harmless there and only worth a warning.
        """
        try:
            from vllm_neuron.parallel.pipeline import pipeline_stage_or_none

            stage = pipeline_stage_or_none()
        except Exception:  # pragma: no cover - PP simply not active
            return False
        return stage is not None and stage.enabled

    @staticmethod
    def _untranslated_collectives(gm: torch.fx.GraphModule) -> list:
        """Collective nodes that will lower to HLO with *global* ranks.

        Judged by whether the op has a stage-local XLA lowering registered in
        :mod:`vllm_neuron.overrides.xla_collectives` -- not by whether this
        pass wrote ``replica_groups`` into its ``meta``.

        That distinction is the whole point. An earlier version of this check
        asked whether the metadata was present, so it reported "nothing
        untranslated" for a graph whose NEFF was full of global ranks: the
        metadata feeds a debug header and the cache key, and *nothing lowers
        from it*. Only the registered override changes the emitted HLO.

        Recognised structurally -- a call into a ``_c10d_functional*``
        namespace -- so an op nobody has thought about is reported rather than
        ignored.
        """
        from vllm_neuron.compile.stage_local import STAGE_LOCAL_XLA_OVERRIDES

        missed = []
        for node in gm.graph.nodes:
            if node.op != "call_function":
                continue
            target = str(getattr(node, "target", ""))
            if "_c10d_functional" not in target:
                continue
            if any(p in target for p in _P2P_OPS) or any(
                n in target for n in _NOT_COLLECTIVES
            ):
                continue
            if target.rsplit(".", 1)[-1] not in STAGE_LOCAL_XLA_OVERRIDES:
                missed.append(node.target)
        return missed

    @staticmethod
    def _extract_group_name(node: torch.fx.Node):
        """Return the group_name argument from a collective call node."""
        # group_name is always the last positional arg for all _c10d_functional collectives
        if node.args:
            return node.args[-1]
        return None

    @staticmethod
    def _resolve_ranks(group_name: str) -> List[int]:
        """Resolve a process group name to its replica IDs, stage-local.

        ``torch.distributed`` answers in global ranks. The Neuron runtime
        numbers replicas within one pipeline stage's communicator, so under
        pipeline parallelism the two disagree: stage 1 of a TP=2 pipeline has
        global ranks [2, 3] and replicas [0, 1]. Translating here means every
        consumer -- HLO lowering and the compile-cache key alike -- sees the
        same numbering the runtime will. Identity at PP=1.
        """
        from vllm_neuron.compile.stage_local import stage_local_ranks

        group = _resolve_process_group(group_name)
        return stage_local_ranks(dist.get_process_group_ranks(group))
