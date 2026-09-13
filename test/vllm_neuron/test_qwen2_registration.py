# SPDX-License-Identifier: Apache-2.0
"""Registration and the factory gate for Qwen2.

Official Qwen2.5 checkpoints -- base, Instruct, Coder and Math -- all declare
``Qwen2ForCausalLM``, so one registry entry covers the family. The factory is
where a user finds out that a configuration is unsupported, so it has to reject
*before* a model tree is built, not during a forty-minute compile.
"""

import os

import pytest

torch = pytest.importorskip("torch")

from vllm_neuron.model.neuron_config import NeuronConfig  # noqa: E402
from vllm_neuron.model.qwen2 import Qwen2ForCausalLM as Qwen2Factory  # noqa: E402
from vllm_neuron.model.qwen2.model import (  # noqa: E402
    Qwen2ForCausalLM as Qwen2Model,
)

from .test_qwen2_model_parity import (  # noqa: E402
    _ensure_neuron_platform_resolved,
)

TINY = dict(
    vocab_size=64,
    # A multiple of 256: with one KV head every TP degree selects the fused
    # decode kernel, which shards hidden//128 across an LNC-2 grid.
    hidden_size=256,
    intermediate_size=192,
    num_hidden_layers=1,
    num_attention_heads=4,
    num_key_value_heads=1,
    max_position_embeddings=512,
    rms_norm_eps=1e-6,
    rope_theta=1_000_000.0,
    tie_word_embeddings=False,
    use_sliding_window=False,
    sliding_window=32768,
    torch_dtype="float32",
)


@pytest.fixture(scope="module", autouse=True)
def _distributed():
    import torch.distributed as dist

    from vllm_neuron.parallel.neuron_parallel_state import (
        initialize_neuron_parallel_state,
    )

    _ensure_neuron_platform_resolved()

    if not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29584")
        dist.init_process_group("gloo", rank=0, world_size=1)
        initialize_neuron_parallel_state(tp_global_ranks=[0], local_rank=0)
    yield


def test_qwen2_is_registered_and_qwen3_still_is():
    from vllm_neuron.model.registry import get_models

    registered = dict(get_models())
    assert registered["Qwen2ForCausalLM"] is Qwen2Factory
    # The new entry must not displace the model it was templated from.
    assert "Qwen3ForCausalLM" in registered


def test_factory_builds_the_neuron_model():
    model = Qwen2Factory.from_configs(TINY, NeuronConfig(quantization="bf16"))
    assert isinstance(model, Qwen2Model)
    assert model.config.head_dim == 64  # 256 hidden / 4 heads


def test_factory_rejects_quantized_configs_before_building():
    with pytest.raises(ValueError, match="quantization"):
        Qwen2Factory.from_configs(TINY, NeuronConfig(quantization="fp8"))


def test_factory_rejects_an_active_sliding_window_before_building():
    with pytest.raises(ValueError, match="use_sliding_window"):
        Qwen2Factory.from_configs(
            {**TINY, "use_sliding_window": True}, NeuronConfig(quantization="bf16")
        )


def test_factory_rejects_scaled_rope_before_building():
    with pytest.raises(ValueError, match="rope_scaling"):
        Qwen2Factory.from_configs(
            {**TINY, "rope_scaling": {"rope_type": "yarn", "factor": 4.0}},
            NeuronConfig(quantization="bf16"),
        )


def test_kv_spec_reports_the_per_rank_geometry():
    model = Qwen2Factory.from_configs(TINY, NeuronConfig(quantization="bf16"))
    spec = model.get_kv_spec()

    assert [layer.name for layer in spec.layers] == ["layers.0.self_attn"]
    assert spec.layers[0].num_kv_heads == 1
    assert spec.layers[0].head_size == 64
    # No sliding window is declared to the cache manager: the window in the
    # checkpoint config is inactive.
    assert spec.layers[0].sliding_window_size is None


def test_bind_kv_cache_rejects_a_missing_layer():
    model = Qwen2Factory.from_configs(TINY, NeuronConfig(quantization="bf16"))
    with pytest.raises(KeyError, match="not initialized"):
        model.bind_kv_cache({})
