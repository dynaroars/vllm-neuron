# SPDX-License-Identifier: Apache-2.0
"""Which collectives get stage-local replica groups, and what happens if one doesn't.

Under pipeline parallelism the Neuron runtime numbers replicas *within a
stage*: a TP=4 stage owns participants 0..3 whatever its global ranks are.
Torch answers in global ranks, so every replica group lowered into the NEFF
has to be translated -- and an op this pass does not cover is not translated.

That failure is silent in the worst way. The global ranks reach the runtime,
which discards the out-of-range ones and logs

    ENC:enc_parse_replica_groups ... replica groups have device_id 4 that is
    out of range

one line per rank at load time. Generated output stays correct, so nothing
fails; under PP=4 x TP=4 it was every rank from 4 to 15, on every node, and it
went unnoticed because the symptom is a log line rather than an error. It also
cannot appear on a single host, where every global rank id is already in
range -- so a passing single-host run proves nothing about it.

Hence two things are pinned here: that the covered set is discovered rather
than hand-listed (the hand-listed five missed the coalesced, in-place, _out
and autograd variants), and that a collective which slips through is
*reported* rather than ignored.
"""

import pytest

torch = pytest.importorskip("torch")

from vllm_neuron.fx_passes.collective_replica_groups_pass import (  # noqa: E402
    COLLECTIVE_OPS,
    CollectiveReplicaGroupsPass,
)


def _names():
    return {str(op) for op in COLLECTIVE_OPS}


class TestCoverage:
    def test_the_originally_hand_listed_five_are_still_covered(self):
        for name in (
            "_c10d_functional.all_reduce",
            "_c10d_functional.all_gather_into_tensor",
            "_c10d_functional.reduce_scatter_tensor",
            "_c10d_functional.all_to_all_single",
            "_c10d_functional.broadcast",
        ):
            assert name in _names(), name

    @pytest.mark.parametrize(
        "name",
        [
            # The variants the hand-written list missed.
            "_c10d_functional.all_reduce_",
            "_c10d_functional.all_reduce_coalesced",
            "_c10d_functional.all_gather_into_tensor_coalesced",
            "_c10d_functional.all_gather_into_tensor_out",
            "_c10d_functional.reduce_scatter_tensor_coalesced",
            "_c10d_functional_autograd.all_gather_into_tensor",
            "_c10d_functional_autograd.reduce_scatter_tensor",
        ],
    )
    def test_the_variants_the_hand_written_list_missed_are_covered(self, name):
        assert name in _names(), (
            f"{name} is a collective carrying a group_name; if it is not "
            "translated its global ranks reach the NEFF and are discarded"
        )

    def test_point_to_point_is_excluded(self):
        """isend/irecv take no replica group, and the pipeline's p2p is TCP."""
        for name in ("isend", "irecv", "batch_p2p_ops"):
            assert not any(name in n for n in _names()), name

    def test_wait_tensor_is_not_treated_as_a_collective(self):
        assert not any("wait_tensor" in n for n in _names())

    def test_coverage_is_discovered_not_frozen(self):
        """A hand-listed set silently stops covering new ops.

        Five was the old count; the namespaces carry considerably more, and
        the point of discovering them is that the next torch release does not
        quietly reintroduce this bug.
        """
        assert len(COLLECTIVE_OPS) > 5


class _FakeNode:
    def __init__(self, target, meta=None, op="call_function"):
        self.op = op
        self.target = target
        self.meta = meta if meta is not None else {}
        self.args = ("group0",)


class _FakeGraph:
    def __init__(self, nodes):
        self.nodes = nodes


class _FakeGM:
    def __init__(self, nodes):
        self.graph = _FakeGraph(nodes)


class TestUntranslatedDetection:
    """A collective that slips through must be visible, not merely absent."""

    def test_an_untranslated_collective_is_reported(self):
        node = _FakeNode("_c10d_functional.some_future_collective")
        missed = CollectiveReplicaGroupsPass._untranslated_collectives(
            _FakeGM([node])
        )
        assert missed == [node.target]

    def test_an_op_with_a_stage_local_lowering_is_not_reported(self):
        node = _FakeNode("_c10d_functional.all_reduce")
        assert CollectiveReplicaGroupsPass._untranslated_collectives(
            _FakeGM([node])
        ) == []

    def test_metadata_alone_does_not_count_as_translated(self):
        """The bug this check exists for.

        ``node.meta["replica_groups"]`` feeds a debug header and the
        compile-cache key. *Nothing lowers from it.* An earlier version of this
        check asked whether that metadata was present, and so reported "nothing
        untranslated" for a graph whose NEFF was full of global ranks.
        """
        node = _FakeNode(
            "_c10d_functional.all_reduce_coalesced",
            meta={"replica_groups": [[0, 1]]},
        )
        assert CollectiveReplicaGroupsPass._untranslated_collectives(
            _FakeGM([node])
        ) == [node.target]

    def test_every_op_without_an_override_is_reported(self):
        from vllm_neuron.compile.stage_local import (
            STAGE_LOCAL_XLA_OVERRIDES,
        )

        missing = [
            n
            for n in _names()
            if n.rsplit(".", 1)[-1] not in STAGE_LOCAL_XLA_OVERRIDES
        ]
        assert missing, "expected some discovered ops to lack an override"
        nodes = [_FakeNode(n) for n in missing]
        assert len(
            CollectiveReplicaGroupsPass._untranslated_collectives(_FakeGM(nodes))
        ) == len(missing)

    def test_point_to_point_without_groups_is_not_reported(self):
        """p2p legitimately has no replica group; flagging it would be noise
        that trains the reader to ignore the warning."""
        for target in (
            "_c10d_functional.isend",
            "_c10d_functional.irecv",
            "_c10d_functional.batch_p2p_ops",
        ):
            assert CollectiveReplicaGroupsPass._untranslated_collectives(
                _FakeGM([_FakeNode(target)])
            ) == []

    def test_wait_tensor_is_not_reported(self):
        assert CollectiveReplicaGroupsPass._untranslated_collectives(
            _FakeGM([_FakeNode("_c10d_functional.wait_tensor")])
        ) == []

    def test_non_collective_nodes_are_ignored(self):
        assert CollectiveReplicaGroupsPass._untranslated_collectives(
            _FakeGM([_FakeNode("torch.ops.aten.mm", op="call_function")])
        ) == []

    def test_detection_is_structural_not_membership_based(self):
        """An op absent from COLLECTIVE_OPS must still be *noticed*.

        Detecting by membership would mean the pass could only ever report ops
        it already handles -- which is to say, never the ones that matter.
        """
        future = "_c10d_functional.all_reduce_v2_hypothetical"
        assert future not in _names()
        assert CollectiveReplicaGroupsPass._untranslated_collectives(
            _FakeGM([_FakeNode(future)])
        ) == [future]
