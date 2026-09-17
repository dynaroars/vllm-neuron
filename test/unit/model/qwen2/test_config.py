# SPDX-License-Identifier: Apache-2.0
"""Config normalization, geometry and the rejection surface for Qwen2.

Pure-CPU tests: no device, no NKI, no vLLM engine. They pin the geometry every
later phase depends on, and they pin the *rejections* -- a config that quietly
defaults is a config that quietly narrows the gate.

The shipped checkpoint shapes below are transcribed from the published
``config.json`` files (Qwen/Qwen2.5-0.5B, -3B, -7B-Instruct).
"""

import json

import pytest

torch = pytest.importorskip("torch")

from vllm_neuron.model.qwen2.config import Qwen2Config  # noqa: E402


# Published config.json field sets, trimmed to what this implementation reads.
QWEN25_0_5B = dict(
    architectures=["Qwen2ForCausalLM"],
    vocab_size=151936,
    hidden_size=896,
    intermediate_size=4864,
    num_hidden_layers=24,
    num_attention_heads=14,
    num_key_value_heads=2,
    max_position_embeddings=32768,
    rms_norm_eps=1e-6,
    rope_theta=1000000.0,
    tie_word_embeddings=True,
    use_sliding_window=False,
    sliding_window=32768,
    max_window_layers=24,
    torch_dtype="bfloat16",
)

QWEN25_3B = dict(
    architectures=["Qwen2ForCausalLM"],
    vocab_size=151936,
    hidden_size=2048,
    intermediate_size=11008,
    num_hidden_layers=36,
    num_attention_heads=16,
    num_key_value_heads=2,
    max_position_embeddings=32768,
    rms_norm_eps=1e-6,
    rope_theta=1000000.0,
    tie_word_embeddings=True,
    use_sliding_window=False,
    sliding_window=32768,
    max_window_layers=70,
    torch_dtype="bfloat16",
)

QWEN25_7B_INSTRUCT = dict(
    architectures=["Qwen2ForCausalLM"],
    vocab_size=152064,
    hidden_size=3584,
    intermediate_size=18944,
    num_hidden_layers=28,
    num_attention_heads=28,
    num_key_value_heads=4,
    max_position_embeddings=32768,
    rms_norm_eps=1e-6,
    rope_theta=1000000.0,
    tie_word_embeddings=False,
    use_sliding_window=False,
    sliding_window=131072,
    max_window_layers=28,
    torch_dtype="bfloat16",
)


# ---------------------------------------------------------------------------
# Geometry: head_dim is derived, never read from the checkpoint
# ---------------------------------------------------------------------------


def test_default_matches_qwen25_7b_instruct():
    c = Qwen2Config()
    assert c.num_hidden_layers == 28
    assert c.num_attention_heads == 28
    assert c.num_key_value_heads == 4
    assert c.hidden_size == 3584
    assert c.intermediate_size == 18944
    assert c.vocab_size == 152064
    assert c.head_dim == 128


@pytest.mark.parametrize(
    "raw, head_dim, tied",
    [
        (QWEN25_0_5B, 64, True),
        (QWEN25_3B, 128, True),
        (QWEN25_7B_INSTRUCT, 128, False),
    ],
)
def test_shipped_checkpoints_derive_the_right_head_dim(raw, head_dim, tied):
    """No Qwen2 config.json carries head_dim; it is hidden // heads."""
    assert "head_dim" not in raw
    c = Qwen2Config.from_configs(raw)
    assert c.head_dim == head_dim
    assert c.head_dim * c.num_attention_heads == c.hidden_size
    assert c.tie_word_embeddings is tied
    c.validate_features()


def test_explicit_head_dim_is_honoured():
    c = Qwen2Config.from_configs({**QWEN25_0_5B, "head_dim": 64})
    assert c.head_dim == 64


def test_dtype_string_becomes_a_torch_dtype():
    assert Qwen2Config.from_configs(QWEN25_7B_INSTRUCT).torch_dtype is torch.bfloat16


def test_loads_from_a_json_path(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(QWEN25_0_5B))
    c = Qwen2Config.from_configs(str(path))
    assert c.hidden_size == 896
    assert c.head_dim == 64


def test_unknown_checkpoint_fields_are_ignored():
    """A real config.json carries keys this dataclass does not model."""
    c = Qwen2Config.from_configs(
        {**QWEN25_0_5B, "bos_token_id": 151643, "use_cache": True, "model_type": "qwen2"}
    )
    assert c.hidden_size == 896


# ---------------------------------------------------------------------------
# Transformers 5 normalization
# ---------------------------------------------------------------------------


def test_transformers_config_object_is_accepted():
    transformers = pytest.importorskip("transformers")
    hf = transformers.AutoConfig.for_model("qwen2", **_hf_kwargs(QWEN25_7B_INSTRUCT))
    c = Qwen2Config.from_configs(hf)
    assert c.hidden_size == 3584
    assert c.num_key_value_heads == 4
    assert c.head_dim == 128
    assert c.rope_theta == 1000000.0
    c.validate_features()


def _hf_kwargs(raw):
    kwargs = {k: v for k, v in raw.items() if k not in ("architectures", "torch_dtype")}
    return kwargs


def test_normalized_rope_parameters_supply_rope_theta():
    """Transformers 5 folds rope_theta into a rope_parameters dict."""
    raw = {k: v for k, v in QWEN25_7B_INSTRUCT.items() if k != "rope_theta"}
    raw["rope_parameters"] = {"rope_type": "default", "rope_theta": 500000.0}
    c = Qwen2Config.from_configs(raw)
    assert c.rope_theta == 500000.0
    assert c.rope_scaling is None
    c.validate_features()


def test_legacy_rope_theta_wins_when_both_are_present():
    raw = {
        **QWEN25_7B_INSTRUCT,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
    }
    assert Qwen2Config.from_configs(raw).rope_theta == 1000000.0


def test_normalized_dtype_field_is_accepted():
    raw = {k: v for k, v in QWEN25_7B_INSTRUCT.items() if k != "torch_dtype"}
    raw["dtype"] = "bfloat16"
    assert Qwen2Config.from_configs(raw).torch_dtype is torch.bfloat16


def test_scaled_rope_in_rope_parameters_is_surfaced_and_rejected():
    raw = {k: v for k, v in QWEN25_7B_INSTRUCT.items() if k != "rope_theta"}
    raw["rope_parameters"] = {
        "rope_type": "yarn",
        "rope_theta": 1000000.0,
        "factor": 4.0,
    }
    c = Qwen2Config.from_configs(raw)
    assert c.rope_scaling is not None
    with pytest.raises(ValueError, match="rope_scaling"):
        c.validate_features()


# ---------------------------------------------------------------------------
# Feature rejections
# ---------------------------------------------------------------------------


def test_a_populated_but_inactive_sliding_window_is_accepted():
    """Every Qwen2.5 checkpoint ships this shape; rejecting it rejects them all."""
    c = Qwen2Config.from_configs(QWEN25_7B_INSTRUCT)
    assert c.sliding_window == 131072
    assert c.use_sliding_window is False
    c.validate_features()  # must not raise


def test_an_active_sliding_window_is_rejected():
    c = Qwen2Config.from_configs({**QWEN25_7B_INSTRUCT, "use_sliding_window": True})
    with pytest.raises(ValueError, match="use_sliding_window"):
        c.validate_features()


def test_legacy_rope_scaling_is_rejected():
    c = Qwen2Config.from_configs(
        {**QWEN25_7B_INSTRUCT, "rope_scaling": {"type": "yarn", "factor": 4.0}}
    )
    with pytest.raises(ValueError, match="rope_scaling"):
        c.validate_features()


def test_a_default_rope_scaling_entry_is_not_treated_as_scaling():
    c = Qwen2Config.from_configs(
        {**QWEN25_7B_INSTRUCT, "rope_scaling": {"rope_type": "default"}}
    )
    c.validate_features()


def test_quantized_checkpoints_are_rejected():
    from vllm_neuron.model.neuron_config import NeuronConfig

    c = Qwen2Config.from_configs(
        QWEN25_7B_INSTRUCT, NeuronConfig(quantization="fp8", on_device_sampling_config=None)
    )
    with pytest.raises(ValueError, match="quantization"):
        c.validate_features()


def test_bf16_is_accepted():
    from vllm_neuron.model.neuron_config import NeuronConfig

    c = Qwen2Config.from_configs(
        QWEN25_7B_INSTRUCT,
        NeuronConfig(quantization="bf16", on_device_sampling_config=None),
    )
    c.validate_features()


def test_a_head_geometry_that_does_not_span_hidden_is_rejected():
    c = Qwen2Config.from_configs({**QWEN25_7B_INSTRUCT, "head_dim": 64})
    with pytest.raises(ValueError, match="hidden_size"):
        c.validate_features()


def test_more_kv_heads_than_query_heads_is_rejected():
    c = Qwen2Config.from_configs(
        {**QWEN25_7B_INSTRUCT, "num_key_value_heads": 32}
    )
    with pytest.raises(ValueError, match="num_key_value_heads"):
        c.validate_features()


def test_non_divisible_gqa_grouping_is_rejected():
    c = Qwen2Config.from_configs({**QWEN25_7B_INSTRUCT, "num_key_value_heads": 3})
    with pytest.raises(ValueError, match="multiple of num_key_value_heads"):
        c.validate_features()


# ---------------------------------------------------------------------------
# TP layout validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tp", [1, 4])
def test_7b_instruct_accepts_its_workable_tp_degrees(tp):
    """28 Q heads / 4 KV heads: TP must divide 28, so 8 and 16 are out.

    TP=2 also divides 28 but is refused for a separate reason -- it shards the
    KV heads; see test_7b_rejects_tp2_which_shards_the_kv_heads.
    """
    Qwen2Config.from_configs(QWEN25_7B_INSTRUCT).validate_parallelism(tp)


@pytest.mark.parametrize("tp", [8, 16])
def test_7b_instruct_rejects_tp_that_does_not_divide_the_query_heads(tp):
    c = Qwen2Config.from_configs(QWEN25_7B_INSTRUCT)
    with pytest.raises(ValueError, match="num_attention_heads"):
        c.validate_parallelism(tp)


def test_0_5b_accepts_only_tp1():
    """0.5B is TP=1 only, and not because of its head counts.

    14 query heads admit TP 1, 2, 7 and 14. What excludes everything above 1 is
    hidden_size=896: once a rank holds a single KV head (TP >= 2) the fused
    decode kernel is selected, and it shards hidden//128 = 7 across an LNC-2
    grid. A device run at TP=2 fails to compile with NCC_INKI016 -- this is the
    guard that turns that into an up-front error.
    """
    Qwen2Config.from_configs(QWEN25_0_5B).validate_parallelism(1)


def test_0_5b_rejects_tp_that_would_select_the_fused_decode_kernel():
    c = Qwen2Config.from_configs(QWEN25_0_5B)
    with pytest.raises(ValueError, match="multiple of 256"):
        c.validate_parallelism(2)


@pytest.mark.parametrize("tp", [7, 14])
def test_0_5b_rejects_its_other_head_dividing_tp_degrees(tp):
    """7 and 14 divide the 14 query heads but not intermediate_size (4864)."""
    c = Qwen2Config.from_configs(QWEN25_0_5B)
    with pytest.raises(ValueError):
        c.validate_parallelism(tp)


@pytest.mark.parametrize(
    "hidden_size, num_attention_heads", [(1536, 12), (2048, 16), (5120, 40)]
)
def test_other_family_members_clear_the_lnc2_hidden_constraint(
    hidden_size, num_attention_heads
):
    """1.5B, 3B and 14B/32B all have hidden_size divisible by 256."""
    c = Qwen2Config.from_configs(
        {
            **QWEN25_3B,
            "hidden_size": hidden_size,
            "num_attention_heads": num_attention_heads,
            "intermediate_size": 11008,
            "vocab_size": 151936,
        }
    )
    c.validate_parallelism(2)


def test_kv_replication_beyond_the_kv_head_count_is_allowed_when_it_divides():
    """TP=4 over 2 KV heads replicates each head onto two ranks."""
    c = Qwen2Config.from_configs(
        {**QWEN25_3B, "num_attention_heads": 16, "hidden_size": 16 * 128}
    )
    c.validate_parallelism(4)


def test_kv_replication_that_does_not_divide_is_rejected():
    """TP=16 over 6 KV heads would give some ranks a fractional head.

    No shipped checkpoint has this geometry -- ``validate_features`` rejects a
    KV count that does not divide the query heads -- but ``validate_parallelism``
    is an independent gate and must not let the layout through.
    """
    c = Qwen2Config.from_configs(
        {
            **QWEN25_3B,
            "num_attention_heads": 16,
            "hidden_size": 16 * 128,
            "num_key_value_heads": 6,
        }
    )
    with pytest.raises(ValueError, match="multiple of"):
        c.validate_parallelism(16)


def test_indivisible_intermediate_size_is_rejected():
    """0.5B at TP=7: 14 query heads divide, 4864 = 2^8 * 19 does not."""
    c = Qwen2Config.from_configs(QWEN25_0_5B)
    with pytest.raises(ValueError, match="intermediate_size"):
        c.validate_parallelism(7)


def test_indivisible_vocab_size_is_rejected():
    """A tied LM head must land on exactly the embedding's shard."""
    c = Qwen2Config.from_configs(
        {
            **QWEN25_0_5B,
            "vocab_size": 151937,
            "num_attention_heads": 14,
            "intermediate_size": 4864,
        }
    )
    with pytest.raises(ValueError, match="vocab_size"):
        c.validate_parallelism(2)


# ---------------------------------------------------------------------------
# The KV-sharded geometry (TP>1 below the KV head count) is refused
# ---------------------------------------------------------------------------


def test_7b_rejects_tp2_which_shards_the_kv_heads():
    """Measured wrong on device: 4 KV heads over 2 ranks diverges in decode."""
    c = Qwen2Config.from_configs(QWEN25_7B_INSTRUCT)
    with pytest.raises(ValueError, match="shards the KV heads"):
        c.validate_parallelism(2)


def test_7b_still_accepts_tp1_and_tp4():
    """TP=1 has no collectives; TP=4 gives each rank a single KV head."""
    c = Qwen2Config.from_configs(QWEN25_7B_INSTRUCT)
    c.validate_parallelism(1)
    c.validate_parallelism(4)


@pytest.mark.parametrize("tp", [2, 4])
def test_14b_rejects_the_tp_degrees_that_shard_its_eight_kv_heads(tp):
    c = Qwen2Config.from_configs(
        {
            **QWEN25_7B_INSTRUCT,
            "hidden_size": 5120,
            "num_attention_heads": 40,
            "num_key_value_heads": 8,
            "intermediate_size": 13824,
            "vocab_size": 152064,
        }
    )
    with pytest.raises(ValueError, match="shards the KV heads"):
        c.validate_parallelism(tp)


def test_3b_is_unaffected_because_two_kv_heads_never_shard():
    """With 2 KV heads, every TP >= 2 gives one head per rank."""
    c = Qwen2Config.from_configs(QWEN25_3B)
    for tp in (1, 2, 4, 8, 16):
        c.validate_parallelism(tp)
