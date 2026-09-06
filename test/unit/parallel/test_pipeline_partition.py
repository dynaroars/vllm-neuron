# SPDX-License-Identifier: Apache-2.0
"""How decoder layers are split across pipeline stages, and what is refused.

The partition is the one fact every other part of pipeline parallelism is built
on: which layers a stage instantiates, which checkpoint tensors it reads, which
KV caches vLLM sizes for it, and which compiled graph it loads. Getting it wrong
does not crash -- it silently runs the wrong layers -- so the rules are pinned
here rather than left implicit in the caller.

These tests deliberately never touch torch.distributed. ``partition_layers`` and
``PipelineStage`` are pure so that the arithmetic can be checked without a
four-process rendezvous, and the distributed wiring is checked separately where
it belongs.
"""

import pytest

from vllm_neuron.parallel.pipeline import (
    PipelineStage,
    partition_layers,
    pipeline_is_enabled,
    pipeline_stage_or_none,
    reset_pipeline_stage,
    set_pipeline_stage,
)


# ---------------------------------------------------------------------------
# Even and uneven partitions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "num_layers, num_stages, expected",
    [
        # Even: the ordinary case.
        (8, 1, [8]),
        (8, 2, [4, 4]),
        (8, 4, [2, 2, 2, 2]),
        (24, 4, [6, 6, 6, 6]),
        # Uneven: the remainder goes to the earlier stages. Stage 0 also
        # carries the embedding and the last stage the LM head, and the LM head
        # is the bigger of the two, so loading the front keeps the ends closer
        # in footprint than the reverse would.
        (8, 3, [3, 3, 2]),
        (10, 4, [3, 3, 2, 2]),
        (36, 8, [5, 5, 5, 5, 4, 4, 4, 4]),
        # One layer per stage is legal; zero is not (see below).
        (4, 4, [1, 1, 1, 1]),
    ],
)
def test_default_partition_is_contiguous_and_front_loaded(
    num_layers, num_stages, expected
):
    counts = partition_layers(num_layers, num_stages)
    assert counts == expected
    assert sum(counts) == num_layers
    assert len(counts) == num_stages
    # Front-loaded means non-increasing: no stage is heavier than one before it.
    assert all(a >= b for a, b in zip(counts, counts[1:]))


def test_explicit_layer_counts_are_used_verbatim():
    assert partition_layers(8, 3, [1, 6, 1]) == [1, 6, 1]


# ---------------------------------------------------------------------------
# Invalid configurations
# ---------------------------------------------------------------------------


def test_more_stages_than_layers_is_refused():
    # Silently giving a stage nothing to run would leave it forwarding its
    # input unchanged -- a pipeline that works and wastes a whole host.
    with pytest.raises(ValueError, match="exceeds the model's decoder-layer count"):
        partition_layers(4, 8)


def test_layer_counts_must_have_one_entry_per_stage():
    with pytest.raises(ValueError, match="exactly one count per stage"):
        partition_layers(8, 4, [4, 4])


def test_layer_counts_must_sum_to_the_layer_count():
    with pytest.raises(ValueError, match="sums to 7 but the model has 8"):
        partition_layers(8, 2, [4, 3])


@pytest.mark.parametrize("bad", [0, -1])
def test_empty_or_negative_stages_are_refused(bad):
    with pytest.raises(ValueError, match="positive integer"):
        partition_layers(8, 3, [bad, 4, 4 - bad])


def test_bool_is_not_accepted_as_a_layer_count():
    # True == 1 in Python, so a config that got a bool through JSON coercion
    # would otherwise quietly become a one-layer stage.
    with pytest.raises(ValueError, match="positive integer"):
        partition_layers(8, 2, [True, 7])


@pytest.mark.parametrize("num_layers", [0, -3])
def test_non_positive_layer_count_is_refused(num_layers):
    with pytest.raises(ValueError, match="num_layers must be a positive integer"):
        partition_layers(num_layers, 2)


# ---------------------------------------------------------------------------
# The stage descriptor
# ---------------------------------------------------------------------------


def test_stage_intervals_tile_the_model_exactly():
    num_layers, num_stages = 10, 4
    stages = [
        PipelineStage.build(i, num_stages, num_layers, tensor_parallel_size=2)
        for i in range(num_stages)
    ]

    # Contiguous, non-overlapping, and covering every layer once.
    assert stages[0].first_layer == 0
    assert stages[-1].end_layer == num_layers
    for prev, nxt in zip(stages, stages[1:]):
        assert prev.end_layer == nxt.first_layer

    owned = [lid for s in stages for lid in s.layer_ids]
    assert owned == list(range(num_layers))


def test_first_and_last_ownership():
    stages = [PipelineStage.build(i, 3, 9) for i in range(3)]
    assert [s.is_first for s in stages] == [True, False, False]
    assert [s.is_last for s in stages] == [False, False, True]
    assert all(s.enabled for s in stages)


def test_single_stage_owns_everything_and_is_not_enabled():
    stage = PipelineStage.single(24, tensor_parallel_size=8)
    assert stage.is_first and stage.is_last
    assert not stage.enabled
    assert list(stage.layer_ids) == list(range(24))


def test_owns_layer_matches_the_interval():
    stage = PipelineStage.build(1, 3, 9)  # layers [3, 6)
    assert [lid for lid in range(9) if stage.owns_layer(lid)] == [3, 4, 5]


def test_out_of_range_stage_index_is_refused():
    with pytest.raises(ValueError, match="out of range"):
        PipelineStage(
            stage_index=3, num_stages=3, first_layer=0, end_layer=1, num_layers=1
        )


def test_empty_layer_interval_is_refused():
    with pytest.raises(ValueError, match="empty or out-of-range layer interval"):
        PipelineStage(
            stage_index=0, num_stages=2, first_layer=4, end_layer=4, num_layers=8
        )


# ---------------------------------------------------------------------------
# Odd-index boundaries: the parity that decides sliding-window attention
# ---------------------------------------------------------------------------


def test_odd_start_boundaries_keep_global_parity():
    """A stage starting on an odd layer must not renumber from its own zero.

    GPT-OSS slides the attention window on even-indexed layers. If a stage
    counted its layers locally, a stage starting at global layer 3 would treat
    that layer as index 0 and give it a sliding-window mask it must not have --
    a wrong answer that still produces plausible text.
    """
    # [1, 6, 1] puts stage 1 at layers 1..6, i.e. starting on an odd index.
    stages = [PipelineStage.build(i, 3, 8, [1, 6, 1]) for i in range(3)]
    assert [list(s.layer_ids) for s in stages] == [
        [0],
        [1, 2, 3, 4, 5, 6],
        [7],
    ]

    # Parity taken from the global ID, which is what the model uses.
    swa = [[lid for lid in s.layer_ids if lid % 2 == 0] for s in stages]
    full = [[lid for lid in s.layer_ids if lid % 2 == 1] for s in stages]
    assert swa == [[0], [2, 4, 6], []]
    assert full == [[], [1, 3, 5], [7]]

    # Stage 2 owns exactly one layer and it is odd: it has no sliding-window
    # layer at all, which the mask precompute has to tolerate rather than
    # reaching for a "layers.0" that is not in its metadata.
    assert swa[2] == []


def test_a_single_even_layer_stage_has_no_full_attention_layer():
    stages = [PipelineStage.build(i, 2, 2) for i in range(2)]
    assert [list(s.layer_ids) for s in stages] == [[0], [1]]
    assert [lid for lid in stages[0].layer_ids if lid % 2 == 1] == []
    assert [lid for lid in stages[1].layer_ids if lid % 2 == 0] == []


# ---------------------------------------------------------------------------
# Stage-local rank mapping
# ---------------------------------------------------------------------------


def test_global_ranks_map_to_stage_local_replica_ids():
    """Neuron numbers replicas within a stage; torch numbers ranks globally."""
    tp = 4
    stages = [
        PipelineStage.build(i, 3, 12, tensor_parallel_size=tp) for i in range(3)
    ]
    for pp_rank, stage in enumerate(stages):
        assert stage.first_global_rank == pp_rank * tp
        global_ranks = [pp_rank * tp + t for t in range(tp)]
        assert stage.to_stage_local_ranks(global_ranks) == [0, 1, 2, 3]


def test_a_replica_group_that_crosses_a_stage_is_refused():
    """A Neuron collective spanning stages has no transport and must not be renumbered.

    Renumbering [3, 4] on a TP=4 pipeline would produce [3, 0] -- in range, and
    completely wrong.
    """
    stage = PipelineStage.build(0, 2, 8, tensor_parallel_size=4)
    with pytest.raises(ValueError, match="crosses a pipeline stage boundary"):
        stage.to_stage_local_ranks([3, 4])


def test_single_stage_rank_mapping_is_the_identity():
    stage = PipelineStage.single(8, tensor_parallel_size=4)
    assert stage.to_stage_local_ranks([0, 1, 2, 3]) == [0, 1, 2, 3]


# ---------------------------------------------------------------------------
# Artifact namespacing
# ---------------------------------------------------------------------------


def test_same_shaped_stages_get_different_signatures():
    """Two stages can be identical in shape and must still not share a cache entry.

    With an even partition every stage has the same layer count and TP degree,
    so the graphs are structurally alike. The signature is what stops stage 1
    from loading an executable compiled for stage 0's weights.
    """
    a, b = (PipelineStage.build(i, 4, 8, tensor_parallel_size=2) for i in range(2))
    assert a.num_owned_layers == b.num_owned_layers
    assert a.signature() != b.signature()
    assert "L0-2" in a.signature() and "L2-4" in b.signature()


def test_signature_distinguishes_different_partitions_of_the_same_model():
    even = PipelineStage.build(0, 2, 8)
    uneven = PipelineStage.build(0, 2, 8, [6, 2])
    assert even.signature() != uneven.signature()


# ---------------------------------------------------------------------------
# The process-wide descriptor
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clean_global_stage():
    reset_pipeline_stage()
    yield
    reset_pipeline_stage()


def test_descriptor_is_absent_until_set():
    assert pipeline_stage_or_none() is None
    assert not pipeline_is_enabled()


def test_setting_the_same_descriptor_twice_is_allowed():
    stage = PipelineStage.build(1, 2, 8)
    set_pipeline_stage(stage)
    set_pipeline_stage(PipelineStage.build(1, 2, 8))  # equal, not identical
    assert pipeline_stage_or_none() == stage
    assert pipeline_is_enabled()


def test_replacing_the_descriptor_with_a_different_one_is_refused():
    """The model, KV caches and compiled graphs were all built against the first."""
    set_pipeline_stage(PipelineStage.build(0, 2, 8))
    with pytest.raises(RuntimeError, match="refusing to replace"):
        set_pipeline_stage(PipelineStage.build(1, 2, 8))


def test_pipeline_is_not_enabled_for_a_single_stage():
    set_pipeline_stage(PipelineStage.single(8))
    assert pipeline_stage_or_none() is not None
    assert not pipeline_is_enabled()
