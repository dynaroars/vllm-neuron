# SPDX-License-Identifier: Apache-2.0
"""The seams where Qwen3 meets the shared runner, pinned.

Each test covers a place where the runner hands the model something the model
has to interpret correctly -- a KV cache layout, a checkpoint, a per-step
metadata dict. All three are silent when wrong: the model still runs and still
returns tokens, just the wrong ones.
"""

import pytest

torch = pytest.importorskip("torch")

import vllm_neuron.functional as NF  # noqa: E402
from vllm_neuron.model.qwen3.model import (  # noqa: E402
    _DECODE_MASK_CACHE_KEY,
    Qwen3ForCausalLM,
)

BLOCK_SIZE = 4
NUM_BLOCKS = 8


# ---------------------------------------------------------------------------
# KV cache scales live on the module
# ---------------------------------------------------------------------------


def test_kv_scales_are_registered_buffers(tiny_config):
    """As loose attributes they would not follow the module across .to()."""
    model = Qwen3ForCausalLM(tiny_config())
    attn = model.model.layers[0].self_attn

    assert "k_scale" in attn._buffers
    assert "v_scale" in attn._buffers
    assert attn.k_scale is None and attn.v_scale is None
    # Non-persistent: an unquantized checkpoint has no scales to save or load.
    assert "k_scale" not in attn.state_dict()
    assert "v_scale" not in attn.state_dict()


# ---------------------------------------------------------------------------
# bind_kv_cache: packed FP8 K
# ---------------------------------------------------------------------------


def _caches(config, packed: bool):
    """Build one (k, v) pair per layer in the layout the runner would allocate."""
    nkh = config.num_key_value_heads
    v_shape = (NUM_BLOCKS, nkh, BLOCK_SIZE, config.head_dim)
    # Packed K swizzles pairs of token positions into a trailing size-2 dim,
    # which makes it exactly one dim larger than V.
    k_shape = (
        (NUM_BLOCKS, nkh, BLOCK_SIZE // 2, config.head_dim, 2) if packed else v_shape
    )
    return {
        f"layers.{i}.self_attn": [torch.zeros(k_shape), torch.zeros(v_shape)]
        for i in range(config.num_hidden_layers)
    }


def test_bind_kv_cache_accepts_the_standard_layout(tiny_config):
    config = tiny_config()
    model = Qwen3ForCausalLM(config)
    model.bind_kv_cache(_caches(config, packed=False))

    for layer in model.model.layers:
        assert layer.self_attn.k_cache is not None
        assert layer.self_attn.v_cache is not None


def test_bind_kv_cache_refuses_a_packed_fp8_k_cache(tiny_config):
    """Qwen3 attention has no packed read path; reading it as 4-D is garbage."""
    config = tiny_config()
    model = Qwen3ForCausalLM(config)

    with pytest.raises(NotImplementedError, match="fp8_packed_kv"):
        model.bind_kv_cache(_caches(config, packed=True))


def test_bind_kv_cache_reports_the_missing_layer(tiny_config):
    config = tiny_config()
    model = Qwen3ForCausalLM(config)
    caches = _caches(config, packed=False)
    del caches["layers.1.self_attn"]

    with pytest.raises(KeyError, match="layers.1.self_attn"):
        model.bind_kv_cache(caches)


# ---------------------------------------------------------------------------
# Tied embeddings
# ---------------------------------------------------------------------------


class _RecordingCheckpoint:
    """Stands in for SafetensorsCheckpoint, capturing the key mappings."""

    captured: dict | None = None

    def __init__(self, *args, **kwargs):
        pass

    def load_sharded_pipelined(self, tp_rank, tp_size, model, mappings, device):
        type(self).captured = dict(mappings)

        class _Result:
            state_dict: dict = {}

        return _Result()

    def _ensure_indexed(self):
        pass


def _capture_mappings(monkeypatch, config):
    model = Qwen3ForCausalLM(config)
    monkeypatch.setattr(
        "vllm_neuron.model.qwen3.model.SafetensorsCheckpoint", _RecordingCheckpoint
    )
    monkeypatch.setattr(
        Qwen3ForCausalLM, "_load_kv_cache_scales", lambda self, *a, **k: None
    )
    _RecordingCheckpoint.captured = None
    model.load_weights("unused", torch.device("cpu"), None)
    return _RecordingCheckpoint.captured


def test_untied_lm_head_loads_its_own_tensor(monkeypatch, tiny_config):
    mappings = _capture_mappings(monkeypatch, tiny_config(tie_word_embeddings=False))
    assert mappings["lm_head.weight"] == "lm_head.weight"


def test_tied_lm_head_loads_the_embedding_tensor(monkeypatch, tiny_config):
    """The small dense checkpoints carry no lm_head tensor at all.

    The load is not strict, so mapping the absent key leaves lm_head at its
    uninitialized values and the model emits noise instead of failing.
    """
    mappings = _capture_mappings(monkeypatch, tiny_config(tie_word_embeddings=True))
    assert mappings["lm_head.weight"] == "model.embed_tokens.weight"
    # The embedding itself still loads from its own key.
    assert mappings["model.embed_tokens.weight"] == "model.embed_tokens.weight"


# ---------------------------------------------------------------------------
# Decode mask reuse across layers
# ---------------------------------------------------------------------------


def _decode_metadata(config, num_layers, batch, s_decode):
    max_blocks = NUM_BLOCKS // batch
    block_table = torch.arange(batch * max_blocks, dtype=torch.int32).view(
        batch, max_blocks
    )
    slots = torch.arange(batch * s_decode, dtype=torch.long)
    meta = {}
    for i in range(num_layers):
        meta[f"layers.{i}.self_attn"] = {
            "slot_mapping": slots,
            "block_size": BLOCK_SIZE,
            "max_blocks_per_seq": max_blocks,
            "block_table_tensor": block_table,
            "max_query_len": s_decode,
            "decode_token_threshold": s_decode,
        }
    return meta


def test_the_decode_mask_is_built_once_and_reused(monkeypatch, tiny_config):
    """The mask is layer-invariant; one per step, not one per layer.

    Rebuilding it per layer puts a gen_mask_tkg kernel in the graph for every
    layer -- 64 of them on the 32B -- computing the identical tensor.
    """
    config = tiny_config()
    model = Qwen3ForCausalLM(config)
    model.bind_kv_cache(_caches(config, packed=False))

    batch, s_decode = 2, 1
    nkh = config.num_key_value_heads
    calls = []

    real_gen_mask = NF.gen_attention_decode_mask

    def counting_gen_mask(**kwargs):
        calls.append(kwargs)
        return torch.zeros(1)

    def fake_attention_decode(**kwargs):
        tokens = batch * s_decode
        output = torch.zeros(tokens, config.hidden_size)
        k_new = torch.zeros(config.head_dim, batch, nkh, s_decode)
        v_new = torch.zeros(batch, nkh, s_decode, config.head_dim)
        return output, k_new, v_new

    monkeypatch.setattr(NF, "gen_attention_decode_mask", counting_gen_mask)
    monkeypatch.setattr(NF, "attention_decode", fake_attention_decode)

    meta = _decode_metadata(config, config.num_hidden_layers, batch, s_decode)
    hidden = torch.zeros(batch * s_decode, config.hidden_size)
    positions = torch.zeros(batch * s_decode, dtype=torch.long)
    cos = torch.zeros(batch * s_decode, config.head_dim)
    sin = torch.zeros(batch * s_decode, config.head_dim)

    for layer in model.model.layers:
        layer.self_attn.forward_decode(hidden, positions, (cos, sin), meta)

    assert len(calls) == 1, "the mask should be built on the first layer only"
    assert _DECODE_MASK_CACHE_KEY in meta
    assert real_gen_mask is not counting_gen_mask  # monkeypatch really applied


def test_a_fresh_step_builds_a_fresh_mask(monkeypatch, tiny_config):
    """The cache lives in the per-step metadata, not on the module."""
    config = tiny_config()
    model = Qwen3ForCausalLM(config)
    model.bind_kv_cache(_caches(config, packed=False))

    batch, s_decode = 2, 1
    nkh = config.num_key_value_heads
    calls = []

    monkeypatch.setattr(
        NF,
        "gen_attention_decode_mask",
        lambda **kwargs: (calls.append(kwargs), torch.zeros(1))[1],
    )
    monkeypatch.setattr(
        NF,
        "attention_decode",
        lambda **kwargs: (
            torch.zeros(batch * s_decode, config.hidden_size),
            torch.zeros(config.head_dim, batch, nkh, s_decode),
            torch.zeros(batch, nkh, s_decode, config.head_dim),
        ),
    )

    hidden = torch.zeros(batch * s_decode, config.hidden_size)
    positions = torch.zeros(batch * s_decode, dtype=torch.long)
    cos = torch.zeros(batch * s_decode, config.head_dim)
    sin = torch.zeros(batch * s_decode, config.head_dim)

    for _ in range(2):
        meta = _decode_metadata(config, config.num_hidden_layers, batch, s_decode)
        for layer in model.model.layers:
            layer.self_attn.forward_decode(hidden, positions, (cos, sin), meta)

    assert len(calls) == 2, "one mask per decode step"
