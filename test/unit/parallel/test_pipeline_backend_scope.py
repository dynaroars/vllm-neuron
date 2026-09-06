# SPDX-License-Identifier: Apache-2.0
"""Under pipeline parallelism, only stage-local groups may carry Neuron.

Naming ``neuron`` in a process group's backend is not free: torch-neuronx runs
``_neuron_runtime_setup`` and a device barrier across that group the moment it
is created. For a group that spans stages -- and therefore hosts -- that
barrier needs EFA/RDMA, which the pipeline design deliberately bypasses, so it
cannot succeed. These tests pin the reduction that keeps such a group CPU-only.
"""

from __future__ import annotations

import pytest

from vllm_neuron.parallel.neuron_parallel_state import (
    _cpu_only_backend,
    _pipeline_group_without_neuron_backend,
)

NEURON_SPEC = "cpu:gloo,neuron:neuron"


@pytest.mark.parametrize(
    "spec, expected",
    [
        (NEURON_SPEC, "gloo"),
        ("neuron:neuron,cpu:gloo", "gloo"),
        ("cpu:gloo", "gloo"),
        # No device mapping at all: already CPU-only, pass it through.
        ("gloo", "gloo"),
        # Whitespace around entries is legal in a torch backend spec.
        ("cpu: gloo , neuron:neuron", "gloo"),
    ],
)
def test_the_neuron_half_is_dropped(spec, expected):
    assert _cpu_only_backend(spec) == expected


def test_a_spec_naming_no_cpu_backend_still_yields_one():
    """Never return something with a device in it, even for an odd spec.

    The caller uses this result to build a group that must not touch a Neuron
    device; returning ``"neuron:neuron"`` because no ``cpu:`` entry was found
    would defeat the whole point.
    """
    assert _cpu_only_backend("neuron:neuron") == "gloo"


def test_the_pipeline_group_loses_neuron_but_the_tp_group_keeps_it():
    """Only the group named "pp" is rewritten; every other group is untouched.

    A tensor-parallel group never crosses a host -- the platform rejects
    placements where it would -- so it is the group that *should* carry the
    Neuron backend, and it is what the runtime then numbers devices over.
    """
    seen: list[tuple[str | None, str, bool]] = []

    def fake_init_group(ranks, local_rank, backend, group_name=None, **kwargs):
        seen.append((group_name, backend, kwargs.get("use_device_communicator", True)))
        return object()

    import vllm_neuron.parallel.neuron_parallel_state as nps

    original = nps.vllm_parallel_state.init_model_parallel_group
    nps.vllm_parallel_state.init_model_parallel_group = fake_init_group
    try:
        with _pipeline_group_without_neuron_backend(NEURON_SPEC, 4):
            patched = nps.vllm_parallel_state.init_model_parallel_group
            patched([[0]], 0, NEURON_SPEC, group_name="tp")
            patched([[0, 1, 2, 3]], 0, NEURON_SPEC, group_name="pp")
    finally:
        nps.vllm_parallel_state.init_model_parallel_group = original

    assert seen == [
        ("tp", NEURON_SPEC, True),
        ("pp", "gloo", False),
    ]


def test_the_patch_is_removed_afterwards():
    """The rewrite must not outlive the group construction it exists for."""
    import vllm_neuron.parallel.neuron_parallel_state as nps

    before = nps.vllm_parallel_state.init_model_parallel_group
    with _pipeline_group_without_neuron_backend(NEURON_SPEC, 2):
        assert nps.vllm_parallel_state.init_model_parallel_group is not before
    assert nps.vllm_parallel_state.init_model_parallel_group is before


def test_a_single_stage_is_left_completely_alone():
    """PP=1 must be byte-for-byte the behaviour that shipped before this."""
    import vllm_neuron.parallel.neuron_parallel_state as nps

    before = nps.vllm_parallel_state.init_model_parallel_group
    with _pipeline_group_without_neuron_backend(NEURON_SPEC, 1):
        assert nps.vllm_parallel_state.init_model_parallel_group is before
