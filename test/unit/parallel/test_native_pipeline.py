# SPDX-License-Identifier: Apache-2.0
"""Exercise the real Native pass and submission hook without allocating cores."""
import importlib.util
import io
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

_spec = importlib.util.spec_from_file_location(
    "native_pipeline_under_test", Path(__file__).parents[3] / "vllm_neuron/native_pipeline.py"
)
native = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(native)


@pytest.mark.parametrize("stage", range(4))
def test_selects_and_renumbers_whole_stage(stage):
    groups = [list(range(i, i + 4)) for i in range(0, 16, 4)]
    assert native.local_replica_groups(groups, stage_index=stage, tp=4) == [[0, 1, 2, 3]]


@pytest.mark.parametrize("groups", [[[0, 4]], [list(range(16))], [[4, 4]], [[-1]], [[]], [[0, 1]]])
def test_invalid_or_other_stage_groups_are_rejected(groups):
    with pytest.raises(RuntimeError):
        native.local_replica_groups(groups, stage_index=1, tp=4)


def bytecode(groups):
    from torch_mlir import ir
    with ir.Context() as context:
        context.allow_unregistered_dialects = True
        # A real MLIR bytecode payload, not a protobuf from the retired XLA path.
        module = ir.Module.parse('module { "test.collective"() {replica_groups = dense<'
                                + str([groups]) + '> : tensor<1x' + str(len(groups))
                                + 'xi64>} : () -> () }')
        buf = io.BytesIO()
        module.operation.write_bytecode(buf)
        return buf.getvalue()


def test_real_native_bytecode_checks_groups():
    assert native.audit_native_bytecode(bytecode([0, 1, 2, 3]), 4)["collectives"] == 1
    with pytest.raises(RuntimeError, match="nonlocal"):
        native.audit_native_bytecode(bytecode(list(range(16))), 4)


@pytest.fixture
def installed(monkeypatch, tmp_path):
    import torch_neuronx
    from torch_neuronx.distributed import cpp_backend
    from torch_neuronx.neuron_dynamo_backend.fx.passes import collective_legalization as legal
    import torch.distributed as dist

    monkeypatch.setattr(native, "_INSTALLED", None)
    monkeypatch.setattr(dist, "get_rank", lambda: 5)
    monkeypatch.setattr(dist, "get_world_size", lambda: 16)
    monkeypatch.setattr(dist.distributed_c10d, "_resolve_process_group", lambda name: name)
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda pg: [4, 5, 6, 7])
    monkeypatch.setattr(legal, "_get_process_group_ranks", legal._get_process_group_ranks)
    submissions = []
    monkeypatch.setattr(torch_neuronx._C, "compile_graph", lambda *a, **kw: submissions.append(a))
    created = []
    monkeypatch.setattr(cpp_backend, "create_neuron_cpp_backend", lambda *a: created.append(a))
    monkeypatch.setenv("TORCH_NEURONX_NEFF_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("TORCH_NEURONX_HLO_CACHE_DIR", raising=False)
    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
    native.install_native_pipeline(tp=4, pp=4)
    return legal, cpp_backend, torch_neuronx, submissions, created, tmp_path


def test_actual_native_legalization_changes_graph_arguments(installed):
    legal, *_ = installed
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    reduced = graph.call_function(torch.ops._c10d_functional.all_reduce.default, (x, "sum", "tp"))
    graph.output(reduced)
    gm = torch.fx.GraphModule({}, graph)
    legal.CollectiveLegalization()(gm)
    assert reduced.args[2] == "[[0, 1, 2, 3]]"


def test_actual_submission_hook_refuses_before_cpp_and_retains_input(installed):
    _, _, nx, submissions, _, root = installed
    with pytest.raises(RuntimeError, match="nonlocal"):
        nx._C.compile_graph("bad", bytecode(list(range(16))), True)
    assert not submissions
    nx._C.compile_graph("good", bytecode([0, 1, 2, 3]), True)
    assert len(submissions) == 1
    assert len(list(root.rglob("*.mlirbc"))) == 2
    assert len(list(root.rglob("*.json"))) == 1


def test_eager_backend_gets_local_ranks_and_local_world(installed):
    _, backend, _, _, created, _ = installed
    options = SimpleNamespace(global_ranks_in_group=[4, 5, 6, 7])
    backend.create_neuron_cpp_backend(None, options, 1, 4, 16)
    assert created[0][1].global_ranks_in_group == [0, 1, 2, 3]
    assert created[0][-1] == 4


def test_custom_call_attributes_are_read_from_real_mlir_mapping():
    from torch_mlir import ir
    with ir.Context() as context:
        context.allow_unregistered_dialects = True
        module = ir.Module.parse('module { "stablehlo.custom_call"() '
                                '{call_target_name="test", backend_config="opaque"} : () -> () }')
        buf = io.BytesIO()
        module.operation.write_bytecode(buf)
    evidence = native.audit_native_bytecode(buf.getvalue(), 4)
    assert evidence["custom_calls"][0]["backend_config"] == '"opaque"'


def test_embedded_replica_groups_are_not_silently_certified():
    from torch_mlir import ir
    with ir.Context() as context:
        context.allow_unregistered_dialects = True
        module = ir.Module.parse('module { "stablehlo.custom_call"() '
                                '{call_target_name="test", backend_config="replica_groups"} : () -> () }')
        buf = io.BytesIO()
        module.operation.write_bytecode(buf)
    with pytest.raises(RuntimeError, match="embeds unaudited"):
        native.audit_native_bytecode(buf.getvalue(), 4)


def test_pp1_does_not_install_or_change_native_hooks(monkeypatch):
    import torch_neuronx
    monkeypatch.setattr(native, "_INSTALLED", None)
    original = torch_neuronx._C.compile_graph
    native.install_native_pipeline(tp=4, pp=1)
    assert native._INSTALLED is None
    assert torch_neuronx._C.compile_graph is original
