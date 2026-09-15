# SPDX-License-Identifier: Apache-2.0
"""Parallelism modes Qwen3 does not implement, refused at config time.

Component DP and DCP are model-agnostic knobs: the platform accepts them for
any model, and Llama implements both. Qwen3 shards across the tensor-parallel
group only, so without these guards it builds TP-only weights and then reads
DP-gathered batches -- wrong tokens, no error.
"""

from types import SimpleNamespace

import pytest

pytest.importorskip("vllm")

from vllm_neuron.vllm.platform import NeuronPlatform


def config(*, model_type="qwen3", neuron_config=None, dcp=1):
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type)),
        additional_config={"neuron_config": neuron_config or {}},
        parallel_config=SimpleNamespace(decode_context_parallel_size=dcp),
    )


@pytest.mark.parametrize(
    "field",
    ["attention_dp_size", "embedding_dp_size", "lm_head_dp_size", "mlp_dp_size"],
)
def test_component_dp_is_rejected_for_qwen3(field):
    with pytest.raises(NotImplementedError, match=f"{field}=2"):
        NeuronPlatform._validate_qwen3_unsupported_features(
            config(neuron_config={field: 2})
        )


def test_decode_context_parallel_is_rejected_for_qwen3():
    with pytest.raises(NotImplementedError, match="decode_context_parallel_size=4"):
        NeuronPlatform._validate_qwen3_unsupported_features(config(dcp=4))


def test_tensor_parallel_only_is_accepted():
    NeuronPlatform._validate_qwen3_unsupported_features(
        config(
            neuron_config={
                "attention_dp_size": 1,
                "embedding_dp_size": 1,
                "lm_head_dp_size": 1,
                "mlp_dp_size": 1,
            },
            dcp=1,
        )
    )


def test_an_empty_neuron_config_is_accepted():
    NeuronPlatform._validate_qwen3_unsupported_features(config())


def test_other_models_keep_their_existing_parallelism_support():
    """Llama implements both; the guard must not reach it."""
    NeuronPlatform._validate_qwen3_unsupported_features(
        config(model_type="llama", neuron_config={"attention_dp_size": 2}, dcp=4)
    )
