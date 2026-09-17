# SPDX-License-Identifier: Apache-2.0
"""Whole-model parity: the assembled Qwen2 decoder against HuggingFace.

Exercises the real forward contract -- attn_metadata-driven, paged KV -- for
both head widths Qwen2.5 ships (64 on the 0.5B/1.5B, 128 from 3B up) against
``transformers``' own ``Qwen2Model`` on CPU in fp32.

Weights move through the production loaders rather than by hand, so the fused
QKV *bias* path is exercised in situ: a bias that lands on the wrong rows shows
up here as a numerical difference, not just as a loader unit-test failure.
"""

import os

import pytest

torch = pytest.importorskip("torch")
hf_modeling = pytest.importorskip("transformers.models.qwen2.modeling_qwen2")
from transformers.models.qwen2.configuration_qwen2 import (  # noqa: E402
    Qwen2Config as HFQwen2Config,
)

BLOCK_SIZE = 16
NUM_BLOCKS = 32


def _ensure_neuron_platform_resolved():
    """vLLM's platform probe can latch a null device type; repair it.

    Whether it happens depends on which test module pytest imported first, so
    this suite repairs it rather than depending on collection order.
    """
    import vllm.platforms as vllm_platforms

    if vllm_platforms.current_platform.device_type:
        return
    from vllm_neuron.vllm.platform import NeuronPlatform

    vllm_platforms.current_platform = NeuronPlatform()


@pytest.fixture(scope="module", autouse=True)
def _distributed():
    """A one-rank gloo world: Qwen2 reads its TP group at construction."""
    import torch.distributed as dist

    from vllm_neuron.parallel.neuron_parallel_state import (
        initialize_neuron_parallel_state,
    )

    _ensure_neuron_platform_resolved()

    if not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29581")
        dist.init_process_group("gloo", rank=0, world_size=1)
        initialize_neuron_parallel_state(tp_global_ranks=[0], local_rank=0)
    yield


class FakeSlice:
    """Stands in for a safetensors ``PySafeSlice`` over an in-memory tensor."""

    def __init__(self, tensor):
        self._tensor = tensor

    def get_shape(self):
        return list(self._tensor.shape)

    def __getitem__(self, key):
        return self._tensor[key]


# ---------------------------------------------------------------------------
# Tiny fixtures. head_dim is derived, so it is set by hidden_size / heads.
# ---------------------------------------------------------------------------


def _config(head_dim=64, tie_word_embeddings=False):
    from vllm_neuron.model.qwen2.config import Qwen2Config

    num_attention_heads = 4
    return Qwen2Config(
        vocab_size=64,
        hidden_size=num_attention_heads * head_dim,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=2,
        head_dim=None,  # derived, as in a real Qwen2 checkpoint
        max_position_embeddings=512,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        tie_word_embeddings=tie_word_embeddings,
        # The shipped Qwen2.5 shape: a populated window with the flag off.
        use_sliding_window=False,
        sliding_window=32768,
        torch_dtype=torch.float32,
    )


def _hf_config(ours):
    return HFQwen2Config(
        vocab_size=ours.vocab_size,
        hidden_size=ours.hidden_size,
        intermediate_size=ours.intermediate_size,
        num_hidden_layers=ours.num_hidden_layers,
        num_attention_heads=ours.num_attention_heads,
        num_key_value_heads=ours.num_key_value_heads,
        max_position_embeddings=ours.max_position_embeddings,
        rms_norm_eps=ours.rms_norm_eps,
        rope_parameters={"rope_type": "default", "rope_theta": ours.rope_theta},
        tie_word_embeddings=ours.tie_word_embeddings,
        use_sliding_window=False,
        sliding_window=ours.sliding_window,
        hidden_act="silu",
        attn_implementation="eager",
    )


def _randomize_biases(hf_model):
    """HF initializes biases to zero; a zero bias proves nothing."""
    with torch.no_grad():
        for name, param in hf_model.named_parameters():
            if name.endswith(".bias"):
                param.normal_(mean=0.3, std=0.5)


def _transfer_weights(ours_model, hf_model, config):
    """Copy HF weights into our parameter layout, through the real loaders."""
    from vllm_neuron.model.qwen2.weight_loaders import fused_qkv_bias_loader
    from vllm_neuron.utils.weight_loader import (
        fused_qkv_weight_loader,
        sharding_weight_loader,
    )

    hf = dict(hf_model.named_parameters())
    head_dim = config.head_dim
    q_size = config.num_attention_heads * head_dim
    kv_size = config.num_key_value_heads * head_dim

    qkv_weight_loader = fused_qkv_weight_loader(
        q_size=q_size,
        kv_size=kv_size,
        shard_dim=1,
        num_shards=1,
        is_storage_transposed=True,
        num_kv_replicas=1,
    )
    qkv_bias_loader = fused_qkv_bias_loader(
        q_size=q_size, kv_size=kv_size, num_shards=1, num_kv_replicas=1
    )
    o_loader = sharding_weight_loader(
        shard_dim=0, shard_size=q_size, num_shards=1, is_storage_transposed=True
    )
    mlp_up_loader = sharding_weight_loader(
        shard_dim=1,
        shard_size=config.intermediate_size,
        num_shards=1,
        is_storage_transposed=True,
    )
    mlp_down_loader = sharding_weight_loader(
        shard_dim=0,
        shard_size=config.intermediate_size,
        num_shards=1,
        is_storage_transposed=True,
    )

    target = {
        "model.embed_tokens.weight": hf["embed_tokens.weight"],
        "model.norm.weight": hf["norm.weight"],
    }

    for i in range(config.num_hidden_layers):
        p = f"model.layers.{i}"
        h = f"layers.{i}"

        target[f"{p}.input_layernorm.weight"] = hf[f"{h}.input_layernorm.weight"]
        target[f"{p}.post_attention_layernorm.weight"] = hf[
            f"{h}.post_attention_layernorm.weight"
        ]

        target[f"{p}.self_attn.qkv_proj_weight"] = qkv_weight_loader.load(
            [
                FakeSlice(hf[f"{h}.self_attn.q_proj.weight"]),
                FakeSlice(hf[f"{h}.self_attn.k_proj.weight"]),
                FakeSlice(hf[f"{h}.self_attn.v_proj.weight"]),
            ],
            rank=0,
        )
        target[f"{p}.self_attn.qkv_proj_bias"] = qkv_bias_loader.load(
            [
                FakeSlice(hf[f"{h}.self_attn.q_proj.bias"]),
                FakeSlice(hf[f"{h}.self_attn.k_proj.bias"]),
                FakeSlice(hf[f"{h}.self_attn.v_proj.bias"]),
            ],
            rank=0,
        )
        target[f"{p}.self_attn.o_proj_weight"] = o_loader.load(
            [FakeSlice(hf[f"{h}.self_attn.o_proj.weight"])], rank=0
        )

        target[f"{p}.mlp.gate_proj_weight"] = mlp_up_loader.load(
            [FakeSlice(hf[f"{h}.mlp.gate_proj.weight"])], rank=0
        )
        target[f"{p}.mlp.up_proj_weight"] = mlp_up_loader.load(
            [FakeSlice(hf[f"{h}.mlp.up_proj.weight"])], rank=0
        )
        target[f"{p}.mlp.down_proj_weight"] = mlp_down_loader.load(
            [FakeSlice(hf[f"{h}.mlp.down_proj.weight"])], rank=0
        )

    target = {k: v.detach().clone().float() for k, v in target.items()}
    missing, unexpected = ours_model.load_state_dict(target, strict=False)
    assert not unexpected, unexpected
    # lm_head is not part of the HF *text* model; everything else must land.
    assert all("lm_head" in name for name in missing), missing
    return target


def _caches(config, num_blocks=NUM_BLOCKS):
    shape = (num_blocks, config.num_key_value_heads, BLOCK_SIZE, config.head_dim)
    return {
        f"layers.{i}.self_attn": [torch.zeros(shape), torch.zeros(shape)]
        for i in range(config.num_hidden_layers)
    }


def _metadata(config, num_tokens, *, is_decode=False, start=0, cached_seq_len=0):
    total = start + num_tokens
    blocks = max((total + BLOCK_SIZE - 1) // BLOCK_SIZE, 1)
    if is_decode:
        # The decode mask kernel requires the prior-context span
        # (max_blocks_per_seq * block_size) to be a multiple of 128, so round
        # the block table up. The extra blocks are masked out by position.
        blocks_per_partition = 128 // BLOCK_SIZE
        blocks = (
            (blocks + blocks_per_partition - 1) // blocks_per_partition
        ) * blocks_per_partition
    block_table = torch.arange(blocks, dtype=torch.int32).view(1, -1)
    slot_mapping = torch.arange(start, start + num_tokens, dtype=torch.int64)

    per_layer = {
        "block_table_tensor": block_table,
        "slot_mapping": slot_mapping,
        "max_query_len": 1 if is_decode else num_tokens,
        "block_size": BLOCK_SIZE,
        "max_blocks_per_seq": block_table.shape[1],
        "decode_token_threshold": 1,
        "cached_seq_len": torch.tensor([[cached_seq_len]], dtype=torch.int32),
        "kv_segment_size": 0,
    }
    return {f"layers.{i}.self_attn": per_layer for i in range(config.num_hidden_layers)}


def _build(head_dim=64, tie_word_embeddings=False, seed=0):
    from vllm_neuron.model.qwen2.model import Qwen2ForCausalLM

    config = _config(head_dim, tie_word_embeddings)
    torch.manual_seed(seed)
    hf_model = hf_modeling.Qwen2Model(_hf_config(config)).eval().float()
    _randomize_biases(hf_model)
    ours = Qwen2ForCausalLM(config).eval().float()
    _transfer_weights(ours, hf_model, config)
    ours.bind_kv_cache(_caches(config))
    return config, hf_model, ours


# ---------------------------------------------------------------------------
# Prefill parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("head_dim", [64, 128])
def test_prefill_hidden_states_match_hf(head_dim):
    """The milestone: a biased Qwen2 stack agreeing with HuggingFace."""
    config, hf_model, ours = _build(head_dim)

    tokens = 12
    input_ids = torch.randint(0, config.vocab_size, (tokens,))
    positions = torch.arange(tokens, dtype=torch.int32)

    with torch.no_grad():
        expected = hf_model(
            input_ids=input_ids.unsqueeze(0),
            position_ids=positions.unsqueeze(0),
        ).last_hidden_state.squeeze(0)

        actual, _ = ours.model(
            input_ids, positions, attn_metadata=_metadata(config, tokens)
        )

    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)


def test_biases_actually_participate():
    """Guard against a stack that matches for the wrong reason.

    If the QKV bias were dropped on the floor the parity test would still pass
    against an HF model whose biases are zero -- which is why ``_build``
    randomizes them. Prove the dependence directly: perturbing one layer's bias
    must move the output.
    """
    config, _, ours = _build(64)

    tokens = 12
    input_ids = torch.randint(0, config.vocab_size, (tokens,))
    positions = torch.arange(tokens, dtype=torch.int32)

    with torch.no_grad():
        before, _ = ours.model(
            input_ids, positions, attn_metadata=_metadata(config, tokens)
        )
        ours.model.layers[0].self_attn.qkv_proj_bias.add_(0.25)
        ours.bind_kv_cache(_caches(config))
        after, _ = ours.model(
            input_ids, positions, attn_metadata=_metadata(config, tokens)
        )

    assert not torch.allclose(before, after, rtol=1e-3, atol=1e-3)


# ---------------------------------------------------------------------------
# KV cache contents and teacher-forced decode
# ---------------------------------------------------------------------------


def test_prefill_writes_the_keys_and_values_hf_computes():
    """Cache contents, not just the hidden states, must match."""
    config, hf_model, ours = _build(64)

    tokens = 10
    input_ids = torch.randint(0, config.vocab_size, (tokens,))
    positions = torch.arange(tokens, dtype=torch.int32)

    with torch.no_grad():
        hf_out = hf_model(
            input_ids=input_ids.unsqueeze(0),
            position_ids=positions.unsqueeze(0),
            use_cache=True,
        )
        ours.model(input_ids, positions, attn_metadata=_metadata(config, tokens))

    for layer in range(config.num_hidden_layers):
        # HF keys are [1, num_kv_heads, T, head_dim]; ours are paged.
        expected_k = hf_out.past_key_values.layers[layer].keys.squeeze(0)
        expected_v = hf_out.past_key_values.layers[layer].values.squeeze(0)
        k_cache, v_cache = (
            ours.model.layers[layer].self_attn.k_cache,
            ours.model.layers[layer].self_attn.v_cache,
        )
        # Slots 0..tokens-1 map to (block, position) pairs in order.
        actual_k = k_cache.permute(1, 0, 2, 3).reshape(
            config.num_key_value_heads, -1, config.head_dim
        )[:, :tokens]
        actual_v = v_cache.permute(1, 0, 2, 3).reshape(
            config.num_key_value_heads, -1, config.head_dim
        )[:, :tokens]

        torch.testing.assert_close(actual_k, expected_k, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(actual_v, expected_v, rtol=1e-4, atol=1e-5)


def test_teacher_forced_decode_matches_hf():
    """Several decode steps against HF, each fed the same ground-truth token."""
    config, hf_model, ours = _build(64)

    prompt = 8
    steps = 4
    total = prompt + steps
    input_ids = torch.randint(0, config.vocab_size, (total,))
    positions = torch.arange(total, dtype=torch.int32)

    with torch.no_grad():
        expected = hf_model(
            input_ids=input_ids.unsqueeze(0), position_ids=positions.unsqueeze(0)
        ).last_hidden_state.squeeze(0)

        ours_prefill, _ = ours.model(
            input_ids[:prompt],
            positions[:prompt],
            attn_metadata=_metadata(config, prompt),
        )
        torch.testing.assert_close(
            ours_prefill, expected[:prompt], rtol=1e-4, atol=1e-5
        )

        for step in range(steps):
            index = prompt + step
            actual, _ = ours.model(
                input_ids[index : index + 1],
                positions[index : index + 1],
                attn_metadata=_metadata(
                    config, 1, is_decode=True, start=index, cached_seq_len=index
                ),
            )
            torch.testing.assert_close(
                actual.squeeze(0), expected[index], rtol=1e-4, atol=1e-5
            )


def test_chunked_prefill_matches_single_prefill():
    """Splitting a prompt across two prefills must not change the answer."""
    config, hf_model, ours = _build(64)

    total = 16
    first = 8
    input_ids = torch.randint(0, config.vocab_size, (total,))
    positions = torch.arange(total, dtype=torch.int32)

    with torch.no_grad():
        expected = hf_model(
            input_ids=input_ids.unsqueeze(0), position_ids=positions.unsqueeze(0)
        ).last_hidden_state.squeeze(0)

        ours.model(
            input_ids[:first], positions[:first], attn_metadata=_metadata(config, first)
        )
        metadata = _metadata(
            config, total - first, start=first, cached_seq_len=first
        )
        for layer_meta in metadata.values():
            layer_meta["kv_segment_size"] = BLOCK_SIZE
        actual, _ = ours.model(
            input_ids[first:], positions[first:], attn_metadata=metadata
        )

    torch.testing.assert_close(actual, expected[first:], rtol=1e-4, atol=1e-5)


# ---------------------------------------------------------------------------
# Tied embeddings
# ---------------------------------------------------------------------------


def test_untied_lm_head_is_a_separate_parameter():
    _, _, ours = _build(64, tie_word_embeddings=False)
    assert ours.lm_head.weight is not ours.model.embed_tokens.weight
    names = {name for name, _ in ours.named_parameters()}
    assert "lm_head.weight" in names


def test_tied_lm_head_shares_the_embedding():
    config, hf_model, ours = _build(64, tie_word_embeddings=True)
    assert ours.lm_head.weight is ours.model.embed_tokens.weight
    # named_parameters() de-duplicates the shared tensor, so the checkpoint
    # mapping must not ask for an lm_head.weight the checkpoint does not carry.
    names = {name for name, _ in ours.named_parameters()}
    assert "lm_head.weight" not in names
    assert "lm_head.weight" not in ours.checkpoint_mappings()

    # And logits must be the embedding matrix applied to the hidden states.
    tokens = 8
    input_ids = torch.randint(0, config.vocab_size, (tokens,))
    positions = torch.arange(tokens, dtype=torch.int32)
    with torch.no_grad():
        hidden, _ = ours.model(
            input_ids, positions, attn_metadata=_metadata(config, tokens)
        )
        logits = ours.lm_head(hidden)
        expected = hidden @ ours.model.embed_tokens.weight.t()
    torch.testing.assert_close(logits, expected, rtol=1e-4, atol=1e-5)
