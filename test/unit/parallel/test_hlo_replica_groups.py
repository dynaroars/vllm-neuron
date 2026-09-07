# SPDX-License-Identifier: Apache-2.0
"""The last check on replica groups: the HLO the compiler is actually given.

Two earlier checks exist and both inspect a proxy. The FX pass writes
``node.meta["replica_groups"]``, which reaches a debug header and the
compile-cache key and nothing else -- a graph can be wholly "translated" and
still compile to a NEFF full of global ranks, which is exactly what happened.
``STAGE_LOCAL_XLA_OVERRIDES`` covers ops routed through ``_c10d_functional``,
so a group emitted by a NKI kernel or synthesized by the toolchain bypasses it.

Only the emitted HLO is the thing the compiler consumes, so that is what this
check reads.
"""

import pytest

from vllm_neuron.compile import stage_local


class _Group:
    def __init__(self, ids):
        self.replica_ids = list(ids)


class _Instruction:
    def __init__(self, opcode, groups=()):
        self.opcode = opcode
        self.replica_groups = [_Group(g) for g in groups]


class _Computation:
    def __init__(self, instructions):
        self.instructions = instructions


class _Module:
    def __init__(self, instructions):
        self.computations = [_Computation(instructions)]


class _Stage:
    enabled = True
    stage_index = 1
    tensor_parallel_size = 4


@pytest.fixture
def in_pipeline(monkeypatch):
    monkeypatch.setattr(stage_local, "_stage", lambda: _Stage())


@pytest.fixture
def no_pipeline(monkeypatch):
    monkeypatch.setattr(stage_local, "_stage", lambda: None)


def test_a_stage_local_group_is_accepted(in_pipeline):
    module = _Module([_Instruction("all-reduce", [(0, 1, 2, 3)])])
    assert stage_local.offending_hlo_replica_groups(module) == []
    stage_local.assert_stage_local_replica_groups(module)


def test_a_world_sized_group_is_refused(in_pipeline):
    """The observed failure: one 16-wide group under PP=4 x TP=4.

    The runtime keeps 0..3 and discards 4..15 with a warning per rank, so the
    server still answers and the output still looks right.
    """
    module = _Module([_Instruction("all-gather", [tuple(range(16))])])
    offenders = stage_local.offending_hlo_replica_groups(module)
    assert [op for op, _ in offenders] == ["all-gather"]
    with pytest.raises(RuntimeError, match="out of range|outside stage"):
        stage_local.assert_stage_local_replica_groups(module)


def test_the_message_names_the_opcode(in_pipeline):
    """A diagnostic that does not say *which* instruction costs a 15-minute
    recompile to act on."""
    module = _Module([_Instruction("reduce-scatter", [(4, 5, 6, 7)])])
    with pytest.raises(RuntimeError) as excinfo:
        stage_local.assert_stage_local_replica_groups(module)
    assert "reduce-scatter" in str(excinfo.value)


def test_a_group_of_another_stage_is_refused(in_pipeline):
    """Stage 1's own global ranks are [4, 7] and are still wrong.

    Being in range for the world is not the test; the runtime numbers replicas
    within the stage, so anything but 0..TP-1 is out.
    """
    module = _Module([_Instruction("all-reduce", [(4, 5, 6, 7)])])
    assert stage_local.offending_hlo_replica_groups(module)


def test_instructions_without_replica_groups_are_ignored(in_pipeline):
    module = _Module([_Instruction("dot"), _Instruction("add")])
    assert stage_local.offending_hlo_replica_groups(module) == []


def test_nothing_is_checked_outside_a_pipeline(no_pipeline):
    """At PP=1 the global rank *is* the stage-local one.

    Which is also why no single-host run can detect this class of bug.
    """
    module = _Module([_Instruction("all-gather", [tuple(range(16))])])
    assert stage_local.offending_hlo_replica_groups(module) == []
    stage_local.assert_stage_local_replica_groups(module)


def test_a_negative_rank_is_refused(in_pipeline):
    module = _Module([_Instruction("all-reduce", [(-1, 0, 1, 2)])])
    assert stage_local.offending_hlo_replica_groups(module)


def _real_hlo_proto():
    """The actual proto type ``convert_fx_to_hlo`` returns, if importable."""
    try:
        from torch_neuronx.pyhlo import hlo_pb2
    except ImportError:
        try:
            from torch_neuronx.protos import hlo_pb2
        except ImportError:
            return None
    return hlo_pb2


def test_the_checker_reads_the_real_proto(in_pipeline):
    """A check that cannot fail is worse than no check.

    On device this audit stayed silent while the loaded NEFF declared device
    ids 4..15, so its silence had to be shown to be a result rather than an
    attribute name that never matches. The fakes above would pass just as
    happily against a misspelled field.
    """
    hlo_pb2 = _real_hlo_proto()
    if hlo_pb2 is None:
        pytest.skip("torch_neuronx protos not installed")

    module = hlo_pb2.HloModuleProto()
    computation = module.computations.add()

    fine = computation.instructions.add()
    fine.opcode = "all-reduce"
    fine.replica_groups.add().replica_ids.extend([0, 1, 2, 3])

    escaping = computation.instructions.add()
    escaping.opcode = "all-gather"
    escaping.replica_groups.add().replica_ids.extend(range(16))

    computation.instructions.add().opcode = "dot"

    offenders = stage_local.offending_hlo_replica_groups(module)
    assert [opcode for opcode, _ in offenders] == ["all-gather"]
