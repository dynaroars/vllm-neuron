# SPDX-License-Identifier: Apache-2.0
"""Configuration gates on the Qwen3 dense factory.

Each of these rejects a parallelism mode the Llama path implements and Qwen3
does not. The platform accepts them for any model, so without the gate the
model builds happily and returns wrong tokens; these tests pin the refusal.

``_validate_config`` is exercised directly so the tests stay independent of
the device model and of weight loading.
"""

from types import SimpleNamespace
from unittest import mock

import pytest

from vllm_neuron.model.qwen3.factory import Qwen3ForCausalLM


class _NeuronConfigStub:
    def __init__(self, quantization=None, **dp_sizes):
        self.quantization = quantization
        self.attention_dp_size = dp_sizes.get("attention_dp_size", 1)
        self.embedding_dp_size = dp_sizes.get("embedding_dp_size", 1)
        self.lm_head_dp_size = dp_sizes.get("lm_head_dp_size", 1)
        self.mlp_dp_size = dp_sizes.get("mlp_dp_size", 1)


def _vllm_config(decode_context_parallel_size=1):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=decode_context_parallel_size
        )
    )


def _validate(neuron_config=None, dcp_size=1):
    with mock.patch(
        "vllm.config.get_current_vllm_config",
        return_value=_vllm_config(dcp_size),
    ):
        Qwen3ForCausalLM._validate_config(None, neuron_config)


# ---------------------------------------------------------------------------
# Quantization (pre-existing gate, kept honest)
# ---------------------------------------------------------------------------


def test_bf16_is_accepted():
    _validate(_NeuronConfigStub(quantization=None))
    _validate(_NeuronConfigStub(quantization="bf16"))


def test_missing_neuron_config_is_accepted():
    """CPU-mode callers build the model with no neuron_config at all."""
    _validate(None)


def test_quantized_config_is_rejected():
    with pytest.raises(ValueError, match="quantization='fp8'"):
        _validate(_NeuronConfigStub(quantization="fp8"))


# ---------------------------------------------------------------------------
# Component data parallelism
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "field",
    ["attention_dp_size", "embedding_dp_size", "lm_head_dp_size", "mlp_dp_size"],
)
def test_component_dp_is_rejected(field):
    """Qwen3 shards across the TP group only; DP would misshard its weights."""
    with pytest.raises(ValueError, match=f"{field}=2"):
        _validate(_NeuronConfigStub(**{field: 2}))


def test_component_dp_at_one_is_accepted():
    _validate(
        _NeuronConfigStub(
            attention_dp_size=1,
            embedding_dp_size=1,
            lm_head_dp_size=1,
            mlp_dp_size=1,
        )
    )


# ---------------------------------------------------------------------------
# Decode context parallelism
# ---------------------------------------------------------------------------


def test_dcp_is_rejected():
    """DCP token-shards the KV cache; Qwen3 attention reads all of it."""
    with pytest.raises(ValueError, match="decode_context_parallel_size=4"):
        _validate(_NeuronConfigStub(), dcp_size=4)


def test_dcp_at_one_is_accepted():
    _validate(_NeuronConfigStub(), dcp_size=1)


def test_absent_vllm_config_is_tolerated():
    """Outside an engine context there is no parallel config to object to.

    ``get_current_vllm_config`` asserts rather than returning None when no
    config is set, which is what a CPU-mode caller building the model directly
    would hit.
    """
    with mock.patch(
        "vllm.config.get_current_vllm_config",
        side_effect=AssertionError("Current vLLM config is not set"),
    ):
        Qwen3ForCausalLM._validate_config(None, _NeuronConfigStub())

    with mock.patch("vllm.config.get_current_vllm_config", return_value=None):
        Qwen3ForCausalLM._validate_config(None, _NeuronConfigStub())
