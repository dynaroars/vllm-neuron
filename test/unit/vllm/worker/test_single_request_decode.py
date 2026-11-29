# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
from vllm.utils import cpu_resource_utils
from vllm.utils.cpu_resource_utils import LogicalCPUInfo
from vllm.v1.sample.sampler import Sampler

from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.vllm.worker.neuron_model_runner import (
    NeuronModelRunner,
    _single_request_greedy_sample,
)
from vllm_neuron.vllm.worker.neuron_worker import NeuronWorker


def test_single_request_decode_requires_boolean_opt_in():
    assert not NeuronConfig.from_dict({}).optimize_single_request_decode
    with pytest.raises(TypeError, match="optimize_single_request_decode"):
        NeuronConfig.from_dict({"optimize_single_request_decode": "false"})


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("optimize_single_request_decode", False),
        ("max_num_reqs", 2),
        ("max_concurrent_batches", 2),
        ("pipeline_transport", object()),
        ("speculative_config", object()),
        ("use_async_scheduling", True),
        ("on_device_sampling", True),
        ("enable_structured_outputs", True),
    ],
)
def test_single_request_decode_eligibility(setting, value):
    config = NeuronConfig.from_dict({"optimize_single_request_decode": True})
    engine = SimpleNamespace(max_concurrent_batches=1)
    runner = SimpleNamespace(
        neuron_config=config,
        vllm_config=engine,
        max_num_reqs=1,
        pipeline_transport=None,
        speculative_config=None,
        use_async_scheduling=False,
        on_device_sampling=False,
    )
    assert NeuronModelRunner._can_optimize_single_request_decode(runner)
    owner = next(obj for obj in (runner, config, engine) if hasattr(obj, setting))
    setattr(owner, setting, value)
    assert not NeuronModelRunner._can_optimize_single_request_decode(runner)


@pytest.mark.parametrize(("tp_size", "expected"), [(2, [(0, [3, 9])]), (3, [])])
def test_single_request_affinity_uses_allowed_siblings(monkeypatch, tp_size, expected):
    # Two allowed physical cores on separate NUMA nodes share a core number.
    cpus = [
        LogicalCPUInfo(9, 0, 1),
        LogicalCPUInfo(0, 0, 0),
        LogicalCPUInfo(3, 0, 1),
    ]
    monkeypatch.setattr(cpu_resource_utils, "get_allowed_cpu_list", lambda: cpus)
    calls = []
    monkeypatch.setattr(
        "os.sched_setaffinity", lambda tid, ids: calls.append((tid, ids))
    )
    worker = SimpleNamespace(
        local_rank=1,
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(tensor_parallel_size=tp_size)
        ),
    )
    NeuronWorker._pin_single_request_thread(worker)
    assert calls == expected


@pytest.mark.parametrize(
    "logits",
    [
        torch.tensor([[5.0, 5.0, -1.0]]),
        torch.tensor([[1.0, float("nan"), float("nan")]]),
        torch.full((1, 5), -torch.inf),
        torch.tensor([[-0.0, 0.0]]),
        torch.tensor([[1.0, 0.0, 3.0, 7.0]])[:, ::2],
        torch.tensor([[1.0, 3.0]], dtype=torch.bfloat16),
        torch.tensor([[1.0, 2.0], [3.0, 1.0]]),
    ],
)
def test_single_request_cpu_greedy_matches_vllm(logits):
    expected = Sampler.greedy_sample(logits)
    actual = _single_request_greedy_sample(logits)
    assert torch.equal(actual, expected)
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
