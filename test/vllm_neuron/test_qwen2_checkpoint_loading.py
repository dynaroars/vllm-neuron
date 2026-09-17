# SPDX-License-Identifier: Apache-2.0
"""Real checkpoint loading for Qwen2, through the production ``load_weights``.

Three things here are Qwen2-specific and cannot be checked by a shape test:

* the QKV **biases** have to arrive at all -- they are one-dimensional, so they
  travel through a different loader from every other attention tensor;
* a **tied** checkpoint carries no ``lm_head.weight``, and the LM head has to
  end up sharing the embedding *after* ``load_state_dict(assign=True)`` has
  rebound it, not before;
* a checkpoint **missing** a tensor must fail loudly. Permissive state loading
  would leave uninitialized memory in the model and serve it.
"""

import json
import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from vllm_neuron.model.qwen2.config import Qwen2Config  # noqa: E402
from vllm_neuron.model.qwen2.model import Qwen2ForCausalLM  # noqa: E402

from .test_qwen2_model_parity import (  # noqa: E402
    _ensure_neuron_platform_resolved,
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
        os.environ.setdefault("MASTER_PORT", "29583")
        dist.init_process_group("gloo", rank=0, world_size=1)
        initialize_neuron_parallel_state(tp_global_ranks=[0], local_rank=0)
    yield


@pytest.fixture(autouse=True)
def _vllm_config():
    """``_load_kv_cache_scales`` reads the ambient vLLM config."""
    from vllm.config import VllmConfig, set_current_vllm_config

    with set_current_vllm_config(VllmConfig()):
        yield


TINY = dict(
    vocab_size=64,
    # A multiple of 256: with one KV head every TP degree selects the fused
    # decode kernel, which shards hidden//128 across an LNC-2 grid.
    hidden_size=256,
    intermediate_size=192,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=1,
    max_position_embeddings=512,
    rms_norm_eps=1e-6,
    rope_theta=1_000_000.0,
    # The shipped Qwen2.5 shape: populated window, flag off.
    use_sliding_window=False,
    sliding_window=32768,
    max_window_layers=2,
    torch_dtype="float32",
)


def _config(tie_word_embeddings: bool) -> Qwen2Config:
    return Qwen2Config.from_configs(
        {**TINY, "tie_word_embeddings": tie_word_embeddings}
    )


def _checkpoint_tensors(config: Qwen2Config, tie: bool, seed: int = 11) -> dict:
    """HuggingFace-named tensors for the tiny config, all non-zero."""
    generator = torch.Generator().manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, generator=generator, dtype=torch.float32) * 0.1

    q_out = config.num_attention_heads * config.head_dim
    kv_out = config.num_key_value_heads * config.head_dim

    tensors = {
        "model.embed_tokens.weight": randn(config.vocab_size, config.hidden_size),
        "model.norm.weight": 1.0 + randn(config.hidden_size),
    }
    if not tie:
        tensors["lm_head.weight"] = randn(config.vocab_size, config.hidden_size)

    for i in range(config.num_hidden_layers):
        p = f"model.layers.{i}"
        tensors[f"{p}.self_attn.q_proj.weight"] = randn(q_out, config.hidden_size)
        tensors[f"{p}.self_attn.k_proj.weight"] = randn(kv_out, config.hidden_size)
        tensors[f"{p}.self_attn.v_proj.weight"] = randn(kv_out, config.hidden_size)
        # Non-zero by construction: a bias that never loaded would read as the
        # zeros the parameter was created with.
        tensors[f"{p}.self_attn.q_proj.bias"] = 1.0 + randn(q_out)
        tensors[f"{p}.self_attn.k_proj.bias"] = 2.0 + randn(kv_out)
        tensors[f"{p}.self_attn.v_proj.bias"] = 3.0 + randn(kv_out)
        tensors[f"{p}.self_attn.o_proj.weight"] = randn(config.hidden_size, q_out)
        tensors[f"{p}.mlp.gate_proj.weight"] = randn(
            config.intermediate_size, config.hidden_size
        )
        tensors[f"{p}.mlp.up_proj.weight"] = randn(
            config.intermediate_size, config.hidden_size
        )
        tensors[f"{p}.mlp.down_proj.weight"] = randn(
            config.hidden_size, config.intermediate_size
        )
        tensors[f"{p}.input_layernorm.weight"] = 1.0 + randn(config.hidden_size)
        tensors[f"{p}.post_attention_layernorm.weight"] = 1.0 + randn(
            config.hidden_size
        )
    return tensors


def _write_checkpoint(path: Path, config: Qwen2Config, tie: bool, drop: str = None):
    from safetensors.torch import save_file

    tensors = _checkpoint_tensors(config, tie)
    if drop is not None:
        assert drop in tensors, drop
        del tensors[drop]

    path.mkdir(parents=True, exist_ok=True)
    save_file(
        {k: v.contiguous() for k, v in tensors.items()},
        str(path / "model.safetensors"),
        metadata={"format": "pt"},
    )
    (path / "config.json").write_text(
        json.dumps(
            {
                **TINY,
                "architectures": ["Qwen2ForCausalLM"],
                "tie_word_embeddings": tie,
            }
        )
    )
    return tensors


# ---------------------------------------------------------------------------


def test_untied_checkpoint_loads_every_parameter(tmp_path):
    config = _config(tie_word_embeddings=False)
    tensors = _write_checkpoint(tmp_path / "ckpt", config, tie=False)

    model = Qwen2ForCausalLM(config)
    model.load_weights(str(tmp_path / "ckpt"), torch.device("cpu"), None)

    loaded = dict(model.named_parameters())

    # The biases specifically: fused in Q, K, V order for this single rank.
    for i in range(config.num_hidden_layers):
        expected = torch.cat(
            [
                tensors[f"model.layers.{i}.self_attn.q_proj.bias"],
                tensors[f"model.layers.{i}.self_attn.k_proj.bias"],
                tensors[f"model.layers.{i}.self_attn.v_proj.bias"],
            ]
        )
        torch.testing.assert_close(
            loaded[f"model.layers.{i}.self_attn.qkv_proj_bias"], expected
        )

    torch.testing.assert_close(loaded["lm_head.weight"], tensors["lm_head.weight"])
    assert model.lm_head.weight is not model.model.embed_tokens.weight


def test_tied_checkpoint_shares_the_embedding_after_load(tmp_path):
    config = _config(tie_word_embeddings=True)
    tensors = _write_checkpoint(tmp_path / "ckpt", config, tie=True)

    model = Qwen2ForCausalLM(config)
    model.load_weights(str(tmp_path / "ckpt"), torch.device("cpu"), None)

    # The crux: assign=True rebinds embed_tokens.weight, so a tie established
    # at construction alone would leave lm_head on the uninitialized tensor.
    assert model.lm_head.weight is model.model.embed_tokens.weight
    torch.testing.assert_close(
        model.lm_head.weight, tensors["model.embed_tokens.weight"]
    )


def test_tied_checkpoint_loads_again_from_the_page_cache(tmp_path):
    """Second load through the same cache_dir must tie just as the first did."""
    config = _config(tie_word_embeddings=True)
    tensors = _write_checkpoint(tmp_path / "ckpt", config, tie=True)
    cache_dir = str(tmp_path / "cache")

    for _ in range(2):
        model = Qwen2ForCausalLM(_config(tie_word_embeddings=True))
        model.load_weights(str(tmp_path / "ckpt"), torch.device("cpu"), cache_dir)
        assert model.lm_head.weight is model.model.embed_tokens.weight
        torch.testing.assert_close(
            model.lm_head.weight, tensors["model.embed_tokens.weight"]
        )
    assert config is not None


def test_a_missing_bias_is_an_error_not_a_zero(tmp_path):
    config = _config(tie_word_embeddings=False)
    _write_checkpoint(
        tmp_path / "ckpt",
        config,
        tie=False,
        drop="model.layers.1.self_attn.k_proj.bias",
    )

    model = Qwen2ForCausalLM(config)
    # Named explicitly so the test cannot pass for an unrelated reason.
    with pytest.raises(RuntimeError, match="model.layers.1.self_attn.k_proj.bias"):
        model.load_weights(str(tmp_path / "ckpt"), torch.device("cpu"), None)


def test_a_missing_weight_is_an_error(tmp_path):
    config = _config(tie_word_embeddings=False)
    _write_checkpoint(
        tmp_path / "ckpt",
        config,
        tie=False,
        drop="model.layers.0.mlp.down_proj.weight",
    )

    model = Qwen2ForCausalLM(config)
    with pytest.raises(RuntimeError, match="model.layers.0.mlp.down_proj.weight"):
        model.load_weights(str(tmp_path / "ckpt"), torch.device("cpu"), None)


def test_fully_loaded_check_catches_a_dropped_parameter(tmp_path):
    """The explicit guard, exercised directly.

    ``load_state_dict(strict=False)`` is required for a rank-sharded state
    dict, so the guard -- not torch -- is what stands between a mapping bug and
    a model serving uninitialized memory.
    """
    config = _config(tie_word_embeddings=False)
    model = Qwen2ForCausalLM(config)
    complete = {name: param for name, param in model.named_parameters()}

    model._assert_fully_loaded(complete)  # no raise

    partial = dict(complete)
    del partial["model.layers.0.self_attn.qkv_proj_bias"]
    with pytest.raises(RuntimeError, match="uninitialized"):
        model._assert_fully_loaded(partial)
