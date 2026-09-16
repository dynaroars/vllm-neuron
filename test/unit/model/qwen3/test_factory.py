# SPDX-License-Identifier: Apache-2.0
"""The Qwen3 dense factory's own configuration gate.

Only quantization is decided here. The parallelism refusals live in the
platform alongside the other per-model unsupported-feature checks; see
``test/unit/vllm/test_qwen3_feature_guards.py``.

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
