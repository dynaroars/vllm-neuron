# SPDX-License-Identifier: Apache-2.0
"""A single-rank distributed world, so the Qwen3 modules can be built on CPU.

``Qwen3Model`` / ``Qwen3Attention`` read ``get_tp_group()`` in ``__init__``, so
constructing them at all needs vLLM's parallel state initialized. One rank on
gloo is enough: every collective in the model is skipped at ``world_size == 1``.
"""

import pytest

torch = pytest.importorskip("torch")

from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config  # noqa: E402
from vllm.distributed.parallel_state import (  # noqa: E402
    init_distributed_environment,
    initialize_model_parallel,
)

from vllm_neuron.model.qwen3.config import Qwen3Config  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def single_rank_world():
    """Initialize (once) a one-rank TP group for the whole module."""
    # Name the device explicitly: whether the Neuron platform plugin is live
    # depends on what else ran first in the session, and DeviceConfig raises
    # rather than defaulting when it cannot infer one.
    config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    with set_current_vllm_config(config):
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method="tcp://127.0.0.1:29593",
            local_rank=0,
            backend="gloo",
        )
        initialize_model_parallel(tensor_model_parallel_size=1, backend="gloo")
        yield


@pytest.fixture
def tiny_config():
    """A Qwen3 shaped small enough to build and run in a unit test."""

    def _make(**overrides):
        fields = dict(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            torch_dtype=torch.float32,
        )
        fields.update(overrides)
        return Qwen3Config(**fields)

    return _make
