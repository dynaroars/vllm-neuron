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
            # Do not let this reach the NEFF quietly. Untranslated groups carry
            # *global* ranks; the runtime discards the out-of-range entries and
            # logs one warning per rank at load time, so the symptom is a wall
            # of ENC warnings rather than a failure, and the generated output
            # still looks right. That is exactly the shape of bug that survives
            # a passing test run, and it cannot appear on a single host, where
            # every global rank id is already in range.
            logger.warning(
                "pipeline: %d collective node(s) reached lowering without "
                "stage-local replica groups: %s. Their global ranks will be "
                "discarded by the runtime ('replica groups have device_id N "
                "that is out of range'). Add the op to COLLECTIVE_OPS.",
                len(untranslated),
                sorted({str(t) for t in untranslated}),
            )

        return gm, {
            "resolved_count": resolved_count,
            "untranslated_collectives": len(untranslated),
        }

    @staticmethod
    def _untranslated_collectives(gm: torch.fx.GraphModule) -> list:
        """Collective nodes that still lack ``replica_groups`` after this pass.

        Recognised structurally -- a call into a ``_c10d_functional*``
        namespace -- rather than by membership in ``COLLECTIVE_OPS``, so an op
        this pass does not know about is *reported* instead of ignored. That is
        the whole point: the previous version could only be wrong silently.
        """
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
            if "replica_groups" not in node.meta:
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
