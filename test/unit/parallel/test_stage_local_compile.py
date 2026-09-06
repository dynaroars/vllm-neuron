# SPDX-License-Identifier: Apache-2.0
"""Translating global torch numbering into the numbering the Neuron runtime uses.

Three separate consumers ask the same question -- which replica am I, of how
many? -- and all three must get the same answer or a stage will load the wrong
executable, lower a collective onto a replica its communicator does not have, or
overwrite another stage's compiled artifacts. ``compile/stage_local.py`` is the
one place that answers it, so this pins the answer.

The property that matters most is the last one: two stages of an even partition
are structurally identical -- same layer count, same TP, same buckets -- and
would trace to the same graph. Only the stage namespace stops stage 1 from
picking up an executable compiled against stage 0's weights.
"""

import pytest

from vllm_neuron.compile.stage_local import (
    stage_artifact_namespace,
    stage_local_device_identity,
    stage_local_ranks,
)
from vllm_neuron.parallel.pipeline import (
    PipelineStage,
    reset_pipeline_stage,
    set_pipeline_stage,
)


@pytest.fixture(autouse=True)
def _clean_stage():
    reset_pipeline_stage()
    yield
    reset_pipeline_stage()


# ---------------------------------------------------------------------------
# Outside a pipeline, everything is the identity
# ---------------------------------------------------------------------------


def test_without_a_descriptor_nothing_is_translated():
    """Tooling and CPU-compile paths run with no parallel state at all."""
    assert stage_local_ranks([0, 1, 2, 3]) == [0, 1, 2, 3]
    assert stage_artifact_namespace() == ""


def test_a_single_stage_is_also_the_identity():
    """PP=1 must produce byte-identical cache keys and paths to before."""
    set_pipeline_stage(PipelineStage.single(24, tensor_parallel_size=8))
    assert stage_local_ranks([0, 1, 2, 3, 4, 5, 6, 7]) == [0, 1, 2, 3, 4, 5, 6, 7]
    assert stage_artifact_namespace() == ""


def test_device_identity_without_distributed_is_a_single_replica():
    assert stage_local_device_identity() == (0, 1)


# ---------------------------------------------------------------------------
# Inside a pipeline
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stage_index", [0, 1, 2, 3])
def test_replica_groups_are_renumbered_into_the_stage(stage_index):
    tp = 2
    set_pipeline_stage(
        PipelineStage.build(stage_index, 4, 8, tensor_parallel_size=tp)
    )
    global_ranks = [stage_index * tp + t for t in range(tp)]
    assert stage_local_ranks(global_ranks) == [0, 1]


def test_a_group_spanning_two_stages_is_refused_not_wrapped():
    """[3, 4] on a TP=4 pipeline would renumber to [3, 0] -- in range, and wrong."""
    set_pipeline_stage(PipelineStage.build(0, 2, 8, tensor_parallel_size=4))
    with pytest.raises(ValueError, match="crosses a pipeline stage boundary"):
        stage_local_ranks([3, 4])


def test_the_namespace_names_the_stage_and_the_whole_partition():
    set_pipeline_stage(PipelineStage.build(2, 4, 12, tensor_parallel_size=2))
    namespace = stage_artifact_namespace()
    assert "pp2of4" in namespace
    assert "L6-9" in namespace
    assert "tp2" in namespace
    assert "part3-3-3-3" in namespace


def test_shape_identical_stages_do_not_share_a_namespace():
    """The failure this prevents produces correct-looking output from wrong weights."""
    namespaces = []
    for i in range(4):
        reset_pipeline_stage()
        set_pipeline_stage(PipelineStage.build(i, 4, 8, tensor_parallel_size=2))
        namespaces.append(stage_artifact_namespace())
    assert len(set(namespaces)) == 4, namespaces


def test_the_namespace_distinguishes_two_partitions_of_one_model():
    """Restarting with a different pipeline_layer_counts must not reuse the cache."""
    set_pipeline_stage(PipelineStage.build(0, 2, 8))
    even = stage_artifact_namespace()
    reset_pipeline_stage()
    set_pipeline_stage(PipelineStage.build(0, 2, 8, [6, 2]))
    uneven = stage_artifact_namespace()
    assert even != uneven


# ---------------------------------------------------------------------------
# The compile-cache key carries it
# ---------------------------------------------------------------------------


def test_the_compile_cache_key_changes_with_the_stage(monkeypatch):
    """Two stages tracing the same graph must not land on one cache entry."""
    torch = pytest.importorskip("torch")
    # The key includes the compiler target, which is normally probed from the
    # runtime. Pin it so this stays a statement about the *stage* component and
    # runs the same with or without a device attached.
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

    from vllm_neuron.compile.cache import create_cache_hash

    class Tiny(torch.nn.Module):
        def forward(self, x):
            return x + 1

    gm = torch.fx.symbolic_trace(Tiny())
    example = [torch.zeros(4, 8, dtype=torch.bfloat16)]

    keys = []
    for i in range(3):
        reset_pipeline_stage()
        set_pipeline_stage(PipelineStage.build(i, 3, 9, tensor_parallel_size=1))
        keys.append(create_cache_hash(gm, example))
    assert len(set(keys)) == 3, keys

    # And PP=1 keeps whatever key it always had: the namespace is empty, so no
    # component is appended at all.
    reset_pipeline_stage()
    single = create_cache_hash(gm, example)
    reset_pipeline_stage()
    set_pipeline_stage(PipelineStage.single(9))
    assert create_cache_hash(gm, example) == single
    assert single not in keys
