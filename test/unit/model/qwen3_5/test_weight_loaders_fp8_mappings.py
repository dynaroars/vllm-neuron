# SPDX-License-Identifier: Apache-2.0
"""Which checkpoint keys carry a block scale, and where the scale key goes.

The set of quantized keys is held explicitly rather than derived from
``modules_to_not_convert``, whose entries are module paths that do not all
substring-match the parameter keys the loader looks up. So it has to be
correct by test rather than by construction. These are the unit-tier checks;
``tools/qwen3_5/run_fp8_checkpoint_gate.py`` additionally asserts the set
against the real 29 GiB checkpoint in both directions, which is what catches a
format change.

The asymmetry matters. A key quantized in the checkpoint but *not* claimed here
has its scale land in ``unexpected_keys`` and its FP8 codes cast to bf16 as if
they were magnitudes -- silent, and the failure this whole path exists to
prevent. A key claimed but not quantized is looked up under a scale name that
does not exist, which at least fails loudly.
"""

import pytest

from vllm_neuron.model.qwen3_5.weight_loaders_fp8_checkpoint import (
    FP8_QUANTIZED_SUFFIXES,
    SCALE_INV_SUFFIX,
    block_fp8_mappings,
    interleave_scale_keys,
    is_block_quantized_key,
    scale_key_for,
)

_L = "model.language_model.layers.3"  # a full-attention layer
_G = "model.language_model.layers.0"  # a linear-attention (GDN) layer


class TestQuantizedKeyRecognition:
    @pytest.mark.parametrize(
        "suffix",
        [
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
        ],
    )
    def test_mlp_and_attention_projections_are_quantized(self, suffix):
        assert is_block_quantized_key(f"{_L}.{suffix}")

    @pytest.mark.parametrize(
        "suffix",
        [
            "linear_attn.in_proj_qkv.weight",
            "linear_attn.in_proj_z.weight",
            "linear_attn.out_proj.weight",
        ],
    )
    def test_the_three_big_gdn_projections_are_quantized(self, suffix):
        """Contrary to the BF16 bring-up's note that GDN is unquantized
        throughout: in the official FP8 release these three ship as FP8 with
        block scales. Verified against the checkpoint."""
        assert is_block_quantized_key(f"{_G}.{suffix}")

    @pytest.mark.parametrize(
        "key",
        [
            f"{_G}.linear_attn.in_proj_a.weight",
            f"{_G}.linear_attn.in_proj_b.weight",
            f"{_G}.linear_attn.conv1d.weight",
            f"{_G}.linear_attn.norm.weight",
            f"{_G}.input_layernorm.weight",
            f"{_L}.post_attention_layernorm.weight",
            f"{_L}.self_attn.q_norm.weight",
            f"{_L}.self_attn.k_norm.weight",
            "model.language_model.embed_tokens.weight",
            "model.language_model.norm.weight",
            "lm_head.weight",
        ],
    )
    def test_everything_else_is_not(self, key):
        assert not is_block_quantized_key(key)

    def test_in_proj_a_is_not_confused_with_in_proj_qkv(self):
        """Matching is on the whole suffix, so the short GDN projections
        cannot be caught by the long ones or vice versa."""
        assert not is_block_quantized_key(f"{_G}.linear_attn.in_proj_a.weight")
        assert is_block_quantized_key(f"{_G}.linear_attn.in_proj_qkv.weight")


class TestScaleKeyNaming:
    def test_the_scale_key_replaces_the_weight_suffix(self):
        assert (
            scale_key_for(f"{_L}.mlp.gate_proj.weight")
            == f"{_L}.mlp.gate_proj{SCALE_INV_SUFFIX}"
        )

    def test_a_non_weight_key_is_refused(self):
        with pytest.raises(ValueError, match="weight"):
            scale_key_for(f"{_G}.linear_attn.A_log")


class TestMappingRewrite:
    def test_an_unquantized_key_passes_through_unchanged(self):
        key = f"{_G}.input_layernorm.weight"
        assert interleave_scale_keys(key) == key

    def test_a_quantized_key_becomes_a_weight_scale_pair(self):
        key = f"{_L}.mlp.gate_proj.weight"
        assert interleave_scale_keys(key) == [key, scale_key_for(key)]

    def test_a_fused_qkv_mapping_interleaves_rather_than_groups(self):
        """Grouped (w,w,w,s,s,s) would re-pair every source if the fusion ever
        gained or lost one; interleaved keeps each pairing local."""
        keys = [
            f"{_L}.self_attn.q_proj.weight",
            f"{_L}.self_attn.k_proj.weight",
            f"{_L}.self_attn.v_proj.weight",
        ]
        assert interleave_scale_keys(keys) == [
            keys[0],
            scale_key_for(keys[0]),
            keys[1],
            scale_key_for(keys[1]),
            keys[2],
            scale_key_for(keys[2]),
        ]

    def test_an_all_unquantized_fusion_passes_through(self):
        keys = [
            f"{_G}.linear_attn.in_proj_a.weight",
            f"{_G}.linear_attn.in_proj_b.weight",
        ]
        assert interleave_scale_keys(keys) == keys

    def test_a_mixed_fusion_is_refused_rather_than_mispaired(self):
        with pytest.raises(ValueError, match="mixes block-quantized"):
            interleave_scale_keys(
                [
                    f"{_L}.self_attn.q_proj.weight",
                    f"{_G}.linear_attn.in_proj_a.weight",
                ]
            )

    def test_the_input_mapping_is_not_mutated(self):
        """The BF16 path shares this dict; rewriting in place would change it."""
        original = {"a": f"{_L}.mlp.gate_proj.weight"}
        snapshot = dict(original)
        block_fp8_mappings(original)
        assert original == snapshot

    def test_every_quantized_suffix_round_trips_through_the_rewrite(self):
        mappings = {
            f"p{i}": f"{_L}.{s}" for i, s in enumerate(FP8_QUANTIZED_SUFFIXES)
        }
        for name, keys in block_fp8_mappings(mappings).items():
            assert isinstance(keys, list) and len(keys) == 2, name
            assert keys[1].endswith(SCALE_INV_SUFFIX), name

    def test_a_bf16_mapping_set_is_left_entirely_alone(self):
        """Nothing in an unquantized checkpoint's mappings should change."""
        mappings = {
            "model.embed_tokens.weight": "model.language_model.embed_tokens.weight",
            "model.norm.weight": "model.language_model.norm.weight",
            f"x.input_layernorm.weight": f"{_G}.input_layernorm.weight",
        }
        assert block_fp8_mappings(mappings) == mappings
