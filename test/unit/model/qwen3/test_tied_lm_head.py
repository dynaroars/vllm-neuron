# SPDX-License-Identifier: Apache-2.0
"""The tied-lm_head source rule, shared by Qwen3 and Qwen3.5.

Measured against a real checkpoint rather than reasoned about: a copy of
Qwen3-0.6B with ``lm_head.weight`` removed does not load at all without this
rule -- ``load_sharded_pipelined`` raises "Checkpoint key(s) not found for
parameter 'lm_head.weight'". With it, the model loads and generates tokens
identical to the untouched checkpoint.
"""

import pytest

from vllm_neuron.utils.weight_loader import tied_lm_head_source


def test_untied_reads_the_head_tensor():
    assert (
        tied_lm_head_source(False, "model.embed_tokens.weight") == "lm_head.weight"
    )


def test_tied_reads_the_embedding_tensor():
    assert (
        tied_lm_head_source(True, "model.embed_tokens.weight")
        == "model.embed_tokens.weight"
    )


def test_the_embedding_key_is_caller_supplied():
    """A multimodal wrapper prefixes its text decoder, so the key varies."""
    assert (
        tied_lm_head_source(True, "model.language_model.embed_tokens.weight")
        == "model.language_model.embed_tokens.weight"
    )
    assert (
        tied_lm_head_source(False, "model.language_model.embed_tokens.weight")
        == "lm_head.weight"
    )


def test_an_explicit_untied_key_is_honoured():
    assert tied_lm_head_source(False, "embed.weight", "output.weight") == "output.weight"


@pytest.mark.parametrize("tied", [True, False])
def test_both_qwen3_and_qwen3_5_ask_the_same_question(tied):
    """One rule, two callers: the mappings must agree on the same flag."""
    from vllm_neuron.model.qwen3_5.config import Qwen3_5TextConfig
    from vllm_neuron.model.qwen3_5.weight_loaders import text_weight_mappings

    qwen3_5 = text_weight_mappings(Qwen3_5TextConfig(tie_word_embeddings=tied))
    embed_key = qwen3_5["model.embed_tokens.weight"]

    # Qwen3 dense makes the same call with its own (unprefixed) embedding key.
    qwen3_choice = tied_lm_head_source(tied, "model.embed_tokens.weight")

    if tied:
        assert qwen3_5["lm_head.weight"] == embed_key
        assert qwen3_choice == "model.embed_tokens.weight"
    else:
        assert qwen3_5["lm_head.weight"] == "lm_head.weight"
        assert qwen3_choice == "lm_head.weight"
