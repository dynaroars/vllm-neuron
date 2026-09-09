# SPDX-License-Identifier: Apache-2.0
"""The MTP predictor against an oracle built from HuggingFace primitives.

There is no HF ``Qwen3_5MTP`` class to diff against -- ``transformers`` ships
the target decoder only -- so the oracle here composes HF's own
``Qwen3_5DecoderLayer``, ``Qwen3_5RMSNorm`` and a plain ``nn.Linear`` in the
order the installed vLLM ``qwen3_5_mtp.py`` composes them. That is an
independent reference for everything MTP-specific:

* the ``+1`` fold on all three predictor norms -- HF's norms take raw
  checkpoint weights, ours take folded ones, so a missing fold diverges;
* which norm is applied to which half, and in which order;
* the concatenation order ``[embedding, hidden]``;
* that the decoder layer is entered with no incoming residual;
* the final norm.

The decoder layer itself is *not* what this file is testing -- that is already
covered against HF by ``test_qwen3_5_model_parity.py`` -- but it is included in
the oracle anyway, because the residual entry is only observable through it.
"""

import pathlib
import sys

import pytest
import torch
import torch.nn.functional as F

hf_modeling = pytest.importorskip(
    "transformers.models.qwen3_5.modeling_qwen3_5",
    reason="needs a transformers with Qwen3.5 support",
)

sys.path.insert(0, str(pathlib.Path(__file__).parent))

from test_qwen3_5_model_parity import (  # noqa: E402
    BLOCK_SIZE,
    NUM_BLOCKS,
    FakeSlice,
    _config,
    _hf_config,
)

from vllm_neuron.model.qwen3_5.mtp import (  # noqa: E402
    Qwen3_5MTPForCausalLM,
    mtp_layer_index,
    missing_mtp_keys,
    mtp_weight_mappings,
)
from vllm_neuron.model.qwen3_5.model import attention_layer_name  # noqa: E402
from vllm_neuron.model.qwen3_5.parallel import resolve_sharding  # noqa: E402
from vllm_neuron.model.qwen3_5.weight_loaders import (  # noqa: E402
    gated_o_proj_weight_loader,
    gated_qkv_weight_loader,
)


def _mtp_config():
    config = _config()
    config.mtp_num_hidden_layers = 1
    return config


# ---------------------------------------------------------------------------
# The oracle
# ---------------------------------------------------------------------------


class _HFReferencePredictor(torch.nn.Module):
    """Upstream's predictor, assembled out of HuggingFace parts.

    Weights are held in HF's own conventions -- unfolded norms, untransposed
    projections -- so that transferring them into our layout exercises the real
    loaders rather than a shortcut.
    """

    def __init__(self, config):
        super().__init__()
        hf_config = _hf_config(config)
        # Any full-attention index will do; the module is identical at each.
        full_idx = config.full_layer_indices[0]
        self.layer = hf_modeling.Qwen3_5DecoderLayer(hf_config, full_idx)
        self.rotary_emb = hf_modeling.Qwen3_5TextRotaryEmbedding(hf_config)

        H = config.hidden_size
        self.embed_tokens = torch.nn.Embedding(config.vocab_size, H)
        self.fc = torch.nn.Linear(2 * H, H, bias=False)
        self.pre_fc_norm_embedding = hf_modeling.Qwen3_5RMSNorm(
            H, eps=config.rms_norm_eps
        )
        self.pre_fc_norm_hidden = hf_modeling.Qwen3_5RMSNorm(H, eps=config.rms_norm_eps)
        self.norm = hf_modeling.Qwen3_5RMSNorm(H, eps=config.rms_norm_eps)

    def forward(self, input_ids, positions, target_hidden_states):
        # `[T]` -> `[1, T, H]`; HF's layer is batch-first.
        embeds = self.embed_tokens(input_ids.long()).unsqueeze(0)
        hidden = target_hidden_states.unsqueeze(0)

        embeds = self.pre_fc_norm_embedding(embeds)
        hidden = self.pre_fc_norm_hidden(hidden)
        fused = self.fc(torch.cat([embeds, hidden], dim=-1))

        # Text-only mRoPE: the same position on all three axes.
        position_ids = positions.long()[None, None, :].expand(3, 1, -1).contiguous()
        position_embeddings = self.rotary_emb(fused, position_ids)

        tokens = input_ids.shape[0]
        causal = torch.full((tokens, tokens), float("-inf"))
        causal = torch.triu(causal, diagonal=1)[None, None]

        out = self.layer(
            fused,
            position_embeddings=position_embeddings,
            attention_mask=causal,
            position_ids=position_ids,
        )
        return self.norm(out).squeeze(0)


def _transfer_mtp_weights(ours, reference, config):
    """Move the oracle's weights into our layout, through the real loaders."""
    policy = resolve_sharding(config, 1)
    layer = mtp_layer_index(config)
    ref = dict(reference.named_parameters())
    param = f"model.layers.{layer}"

    target = {
        "model.embed_tokens.weight": ref["embed_tokens.weight"],
        "lm_head.weight": ref["embed_tokens.weight"],  # tie_word_embeddings
        "model.fc.weight": ref["fc.weight"],
        # The three predictor norms take the +1 fold, exactly as the loader
        # would apply it when reading the checkpoint.
        "model.norm.weight": 1.0 + ref["norm.weight"],
        "model.pre_fc_norm_embedding.weight": 1.0 + ref["pre_fc_norm_embedding.weight"],
        "model.pre_fc_norm_hidden.weight": 1.0 + ref["pre_fc_norm_hidden.weight"],
        f"{param}.input_layernorm.weight": 1.0 + ref["layer.input_layernorm.weight"],
        f"{param}.post_attention_layernorm.weight": (
            1.0 + ref["layer.post_attention_layernorm.weight"]
        ),
        f"{param}.mlp.gate_proj_weight": ref["layer.mlp.gate_proj.weight"].t(),
        f"{param}.mlp.up_proj_weight": ref["layer.mlp.up_proj.weight"].t(),
        f"{param}.mlp.down_proj_weight": ref["layer.mlp.down_proj.weight"].t(),
        f"{param}.self_attn.q_norm.weight": (
            1.0 + ref["layer.self_attn.q_norm.weight"]
        ),
        f"{param}.self_attn.k_norm.weight": (
            1.0 + ref["layer.self_attn.k_norm.weight"]
        ),
        f"{param}.self_attn.qkv_proj_weight": gated_qkv_weight_loader(
            config, policy
        ).load(
            [
                FakeSlice(ref["layer.self_attn.q_proj.weight"]),
                FakeSlice(ref["layer.self_attn.k_proj.weight"]),
                FakeSlice(ref["layer.self_attn.v_proj.weight"]),
            ],
            rank=0,
        ),
        f"{param}.self_attn.o_proj_weight": gated_o_proj_weight_loader(
            config, policy
        ).load([FakeSlice(ref["layer.self_attn.o_proj.weight"])], rank=0),
    }

    target = {k: v.detach().clone().float() for k, v in target.items()}
    missing, unexpected = ours.load_state_dict(target, strict=False)
    assert not unexpected, unexpected
    assert not missing, missing


def _caches(config):
    policy = resolve_sharding(config, 1)
    shape = (NUM_BLOCKS, policy.kv_heads_per_rank, BLOCK_SIZE, config.head_dim)
    return {
        attention_layer_name(mtp_layer_index(config)): [
            torch.zeros(shape),
            torch.zeros(shape),
        ]
    }


def _metadata(config, num_tokens, is_decode=False, start=0):
    layer = mtp_layer_index(config)
    blocks = max((start + num_tokens + BLOCK_SIZE - 1) // BLOCK_SIZE, 1)
    return {
        attention_layer_name(layer): {
            "block_table_tensor": torch.arange(blocks, dtype=torch.int32).view(1, -1),
            "slot_mapping": torch.arange(
                start, start + num_tokens, dtype=torch.int64
            ),
            "max_query_len": 1 if is_decode else num_tokens,
            "block_size": BLOCK_SIZE,
            "max_blocks_per_seq": blocks,
            "decode_token_threshold": 1,
            "cached_seq_len": torch.tensor([[start]], dtype=torch.int32),
            "kv_segment_size": 0,
        }
    }


def _build():
    config = _mtp_config()
    torch.manual_seed(11)
    reference = _HFReferencePredictor(config).eval().float()
    # Zero-initialized HF norms would make the fold invisible, so perturb them.
    with torch.no_grad():
        for name, param in reference.named_parameters():
            if name.endswith("norm.weight") or name.endswith("layernorm.weight"):
                param.normal_(0.0, 0.05)
    ours = Qwen3_5MTPForCausalLM(config, num_speculative_tokens=1).eval().float()
    _transfer_mtp_weights(ours, reference, config)
    ours.bind_kv_cache(_caches(config))
    return config, reference, ours


# ---------------------------------------------------------------------------
# Structure
# ---------------------------------------------------------------------------


def test_the_predictor_has_exactly_the_checkpoints_tensors():
    """15 checkpoint tensors, 13 parameters -- q/k/v fuse into one."""
    config = _mtp_config()
    ours = Qwen3_5MTPForCausalLM(config)
    names = {name for name, _ in ours.named_parameters()}
    assert names == set(mtp_weight_mappings(config))
    # Nothing left over and nothing missing: an unmapped parameter would load
    # as its initialized value and draft noise.
    assert len(names) == 15  # 13 predictor + embed_tokens + lm_head


def test_the_predictor_layer_is_full_attention_not_gated_deltanet():
    """``mtp.layers.0`` has q/k/v/o and q_norm/k_norm; it is not recurrent.

    This is why the draft carries no recurrent state of its own, and why every
    state-rollback problem in speculation here is about the *target*.
    """
    ours = Qwen3_5MTPForCausalLM(_mtp_config())
    assert not ours.model.layer.is_linear
    assert hasattr(ours.model.layer, "self_attn")
    assert not hasattr(ours.model.layer, "linear_attn")


def test_the_draft_declares_one_kv_group_and_no_state_group():
    config = _mtp_config()
    ours = Qwen3_5MTPForCausalLM(config)
    specs = ours.get_kv_spec().layers
    assert len(specs) == 1
    assert specs[0].name == attention_layer_name(config.num_hidden_layers)


def test_the_draft_kv_layer_name_cannot_collide_with_a_target_layer():
    config = _mtp_config()
    target_names = {
        attention_layer_name(i) for i in range(config.num_hidden_layers)
    }
    draft_name = Qwen3_5MTPForCausalLM(config).get_kv_spec().layers[0].name
    assert draft_name not in target_names


# ---------------------------------------------------------------------------
# Numerical parity
# ---------------------------------------------------------------------------


def test_predictor_matches_the_hf_composed_reference():
    """The milestone for MTP: our predictor equals upstream's formula."""
    config, reference, ours = _build()
    tokens = 12
    input_ids = torch.randint(0, config.vocab_size, (tokens,))
    positions = torch.arange(tokens, dtype=torch.int32)
    target_hidden = torch.randn(tokens, config.hidden_size)

    with torch.no_grad():
        expected = reference(input_ids, positions, target_hidden)
        actual = ours.model(
            input_ids=input_ids,
            positions=positions,
            target_hidden_states=target_hidden,
            attn_metadata=_metadata(config, tokens),
        )

    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-4)


def test_swapping_the_concatenation_halves_is_detectable():
    """Negative control for the one error the shapes cannot catch.

    ``fc`` is ``[H, 2H]``, so feeding it ``[hidden, embedding]`` instead of
    ``[embedding, hidden]`` type-checks, compiles, and returns plausible
    activations. Only a numerical reference distinguishes them -- which is the
    reason this file exists.
    """
    config, reference, ours = _build()
    tokens = 12
    input_ids = torch.randint(0, config.vocab_size, (tokens,))
    positions = torch.arange(tokens, dtype=torch.int32)
    target_hidden = torch.randn(tokens, config.hidden_size)

    with torch.no_grad():
        expected = reference(input_ids, positions, target_hidden)
        # Swap the halves of fc's weight, which is equivalent to swapping the
        # halves of its input.
        weight = ours.model.fc.weight
        H = config.hidden_size
        swapped = torch.cat([weight[:, H:], weight[:, :H]], dim=1)
        weight.copy_(swapped)
        actual = ours.model(
            input_ids=input_ids,
            positions=positions,
            target_hidden_states=target_hidden,
            attn_metadata=_metadata(config, tokens),
        )

    assert not torch.allclose(actual, expected, rtol=1e-3, atol=1e-3)


def test_dropping_the_norm_fold_is_detectable():
    """Negative control for the ``+1``.

    Without the fold the predictor computes ``x_norm * w`` where HF computes
    ``x_norm * (1 + w)``. It stays finite and fluent, so nothing but a
    reference catches it.
    """
    config, reference, ours = _build()
    tokens = 8
    input_ids = torch.randint(0, config.vocab_size, (tokens,))
    positions = torch.arange(tokens, dtype=torch.int32)
    target_hidden = torch.randn(tokens, config.hidden_size)

    with torch.no_grad():
        expected = reference(input_ids, positions, target_hidden)
        for module in (
            ours.model.pre_fc_norm_embedding,
            ours.model.pre_fc_norm_hidden,
            ours.model.norm,
        ):
            module.weight.sub_(1.0)
        actual = ours.model(
            input_ids=input_ids,
            positions=positions,
            target_hidden_states=target_hidden,
            attn_metadata=_metadata(config, tokens),
        )

    assert not torch.allclose(actual, expected, rtol=1e-3, atol=1e-3)


def test_the_two_pre_fc_norms_are_not_the_same_module():
    """They carry different weights, so sharing one would be a silent error."""
    ours = Qwen3_5MTPForCausalLM(_mtp_config())
    assert ours.model.pre_fc_norm_embedding is not ours.model.pre_fc_norm_hidden
    with torch.no_grad():
        ours.model.pre_fc_norm_embedding.weight.fill_(2.0)
    assert not torch.allclose(
        ours.model.pre_fc_norm_embedding.weight,
        ours.model.pre_fc_norm_hidden.weight,
    )


def test_every_folded_norm_actually_has_the_fold_loader_installed():
    """Regression: the two fusion norms are not named ``*norm.weight``.

    ``pre_fc_norm_embedding`` and ``pre_fc_norm_hidden`` end in
    ``embedding.weight`` and ``hidden.weight``, so the target model's
    ``*norm.weight`` filter -- copied here at first -- reached neither. They
    loaded unfolded: off by the entire ``+1``, with finite, fluent output and
    no error. Caught by ``tools/qwen3_5/run_mtp_checkpoint_gate.py`` against
    the real 0.8B checkpoint, and pinned here.
    """
    from vllm_neuron.model.qwen3_5.weight_loaders import needs_plus_one_fold

    ours = Qwen3_5MTPForCausalLM(_mtp_config())
    unfolded = [
        name
        for name, param in ours.named_parameters()
        if needs_plus_one_fold(name) and param.__dict__.get("weight_loader") is None
    ]
    assert unfolded == []

    # And the two that started this are among the ones needing a fold at all,
    # so the check above is not vacuous.
    folded = {
        name for name, _ in ours.named_parameters() if needs_plus_one_fold(name)
    }
    assert "model.pre_fc_norm_embedding.weight" in folded
    assert "model.pre_fc_norm_hidden.weight" in folded


# ---------------------------------------------------------------------------
# The K-step recurrence
# ---------------------------------------------------------------------------


class _SpyPredictor(torch.nn.Module):
    """Records what each draft step was fed, and passes it through."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.calls = []

    def __getattr__(self, name):
        # Forward attribute access (``layer``, ``layer_idx``, ...) to the real
        # predictor, so the wrapper is transparent to the draft model.
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.inner, name)

    def forward(self, input_ids, positions, target_hidden_states, attn_metadata, **kw):
        out = self.inner(
            input_ids=input_ids,
            positions=positions,
            target_hidden_states=target_hidden_states,
            attn_metadata=attn_metadata,
            **kw,
        )
        self.calls.append(
            {
                "input_ids": input_ids.detach().clone(),
                "positions": positions.detach().clone(),
                "hidden": target_hidden_states.detach().clone(),
                "out": out.detach().clone(),
            }
        )
        return out


def _propose(config, ours, tokens=6, k=3):
    ours.num_speculative_tokens = k
    input_ids = torch.randint(0, config.vocab_size, (tokens,), dtype=torch.int32)
    positions = torch.arange(tokens, dtype=torch.int32)
    target_hidden = torch.randn(tokens, config.hidden_size)
    sampling_positions = torch.tensor([tokens - 1], dtype=torch.long)
    # Prefill shape: one column, so nothing is treated as rejected.
    raw_sampled = torch.tensor([[7]], dtype=torch.int32)

    spy = _SpyPredictor(ours.model)
    ours.model = spy
    with torch.no_grad():
        stacked, drafts_only, extra = ours(
            input_ids=input_ids,
            positions=positions,
            initial_target_hidden_states=target_hidden,
            attn_metadata=_metadata(config, tokens),
            sampling_positions=sampling_positions,
            raw_sampled_token_ids=raw_sampled,
        )
    return spy, stacked, drafts_only, extra


def test_the_recurrence_feeds_its_own_previous_output_as_the_hidden_state():
    """This is the whole of MTP, and the one thing EAGLE does differently.

    Step ``i`` fuses the token drafted at ``i-1`` with the predictor's *own*
    output at ``i-1``. Feeding the target's hidden state again at every step
    -- an easy and invisible mistake -- would make every draft after the first
    a function of stale context.
    """
    config, _, ours = _build()
    spy, stacked, drafts_only, _ = _propose(config, ours, tokens=6, k=3)

    assert len(spy.calls) == 3  # one initial pass + (K-1) recurrent steps

    for step in range(1, len(spy.calls)):
        previous, current = spy.calls[step - 1], spy.calls[step]
        # The hidden state handed to this step is the previous step's output.
        # After the initial pass that output covers the whole prompt, so it is
        # the sampled row of it; after a recurrent step it is already one row
        # per request.
        expected = previous["out"][-1:] if step == 1 else previous["out"]
        torch.testing.assert_close(current["hidden"], expected, rtol=0, atol=0)

    # Not the target's hidden states: those are only ever the *first* input.
    initial = spy.calls[0]["hidden"]
    for step in range(1, len(spy.calls)):
        assert spy.calls[step]["hidden"].shape[0] == 1
        assert not torch.allclose(
            spy.calls[step]["hidden"], initial[-1:], rtol=1e-3, atol=1e-3
        )


def test_draft_positions_advance_by_one_per_step():
    config, _, ours = _build()
    spy, _, _, _ = _propose(config, ours, tokens=6, k=3)
    # The first pass covers the prompt; each later step is a single position,
    # one past the last.
    first_last = int(spy.calls[0]["positions"][-1])
    for step in range(1, len(spy.calls)):
        positions = spy.calls[step]["positions"]
        assert positions.numel() == 1
        assert int(positions[0]) == first_last + step


def test_each_step_is_fed_the_token_it_drafted_at_the_previous_step():
    config, _, ours = _build()
    spy, stacked, drafts_only, _ = _propose(config, ours, tokens=6, k=3)
    # drafts_only is [bs, K]; step i>0 consumes draft i-1.
    for step in range(1, len(spy.calls)):
        fed = spy.calls[step]["input_ids"]
        assert fed.numel() == 1
        assert int(fed[0]) == int(drafts_only[0, step - 1])


def test_output_shapes_are_bonus_plus_k_and_k():
    config, _, ours = _build()
    _, stacked, drafts_only, extra = _propose(config, ours, tokens=6, k=3)
    assert stacked.shape == (1, 4)  # bonus + 3 drafts
    assert drafts_only.shape == (1, 3)
    # The bonus is the sampler's token, passed through untouched.
    assert int(stacked[0, 0]) == 7
    torch.testing.assert_close(stacked[:, 1:].contiguous(), drafts_only)
    # No per-pass logits: that output exists for the EAGLE path only.
    assert extra is None


def test_drafts_only_is_a_separate_stack_not_a_view():
    """``stacked[:, 1:]`` is non-contiguous and Neuron cannot resolve it."""
    config, _, ours = _build()
    _, stacked, drafts_only, _ = _propose(config, ours, tokens=6, k=3)
    assert drafts_only.is_contiguous()
    assert drafts_only.data_ptr() != stacked.data_ptr()


@pytest.mark.parametrize("k", [1, 2, 4])
def test_k_controls_the_number_of_predictor_invocations(k):
    """K=1 must run the loop zero times, not once."""
    config, _, ours = _build()
    spy, stacked, drafts_only, _ = _propose(config, ours, tokens=6, k=k)
    assert len(spy.calls) == k
    assert drafts_only.shape == (1, k)
    assert stacked.shape == (1, k + 1)


# ---------------------------------------------------------------------------
# Missing weights
# ---------------------------------------------------------------------------


def test_a_checkpoint_without_the_predictor_is_named_not_guessed():
    """Loading nothing would draft from an untrained layer.

    That failure is invisible: proposals are simply never accepted, so MTP
    looks like it does not help rather than like it is broken.
    """
    config = _mtp_config()
    target_only = {
        f"model.language_model.layers.{i}.mlp.up_proj.weight"
        for i in range(config.num_hidden_layers)
    }
    missing = missing_mtp_keys(target_only)
    assert len(missing) == 15
    assert "mtp.fc.weight" in missing


def test_a_complete_checkpoint_reports_nothing_missing():
    from vllm_neuron.model.qwen3_5.mtp import REQUIRED_MTP_KEYS

    assert missing_mtp_keys(set(REQUIRED_MTP_KEYS)) == []


def test_a_partially_present_predictor_names_only_what_is_absent():
    from vllm_neuron.model.qwen3_5.mtp import REQUIRED_MTP_KEYS

    available = set(REQUIRED_MTP_KEYS) - {"mtp.fc.weight", "mtp.norm.weight"}
    assert sorted(missing_mtp_keys(available)) == ["mtp.fc.weight", "mtp.norm.weight"]


# ---------------------------------------------------------------------------
# Config gating
# ---------------------------------------------------------------------------


def test_mtp_is_refused_when_the_checkpoint_declares_no_predictor():
    config = _config()
    config.mtp_num_hidden_layers = 0
    with pytest.raises(ValueError, match="mtp_num_hidden_layers=0"):
        Qwen3_5MTPForCausalLM.from_configs(config)


def test_more_than_one_predictor_layer_is_refused_rather_than_ignored():
    """Upstream cycles several layers; no released checkpoint has them.

    Silently using layer 0 for every step would be a different model.
    """
    config = _config()
    config.mtp_num_hidden_layers = 2
    with pytest.raises(ValueError, match="single predictor layer"):
        Qwen3_5MTPForCausalLM.from_configs(config)


def test_a_disagreement_about_the_layer_index_is_refused():
    """The draft KV cache is allocated under a name derived from this."""
    config = _mtp_config()
    with pytest.raises(ValueError, match="cannot disagree"):
        Qwen3_5MTPForCausalLM.from_configs(config, start_layer_idx=0)


def test_the_expected_layer_index_is_accepted():
    config = _mtp_config()
    model = Qwen3_5MTPForCausalLM.from_configs(
        config, start_layer_idx=config.num_hidden_layers
    )
    assert model.layer_idx == config.num_hidden_layers


# ---------------------------------------------------------------------------
# Static shapes in the accepted-token extraction
# ---------------------------------------------------------------------------


def test_the_sampler_output_shape_is_specialized_before_the_compiled_call():
    """Where the fix has to live, and it is not inside the graph.

    ``raw_sampled_token_ids`` is ``[bs, 1]`` after a prefill and ``[bs, K+1]``
    in steady state. Dynamo's automatic dynamic shapes see both and mark the
    dimension symbolic, after which the draft's graph cannot be lowered: HLO
    has no dynamic shapes, so neuronx-cc rejects the module with
    ``[NCC_EMOD023] Not all StableHLO ops are supported in HLO`` -- naming
    neither op nor location.

    Two in-graph attempts failed before this one, and the diagnostic said why
    each time: passing the extents as Python ints left the tensor symbolic
    (``dynamic_broadcast_in_dim -> tensor<1x?xi32>``), and reshaping to those
    extents had nothing static to produce, because the symbolic dimension is
    on the compiled function's *input signature*
    (``dynamic_reshape (tensor<1x?xi32>) -> tensor<1x?xi32>``). So it is
    marked on the host, on the tensor about to be handed over.
    """
    import inspect

    from vllm_neuron.vllm.spec_decode.mtp import MTPProposer

    source = inspect.getsource(MTPProposer.propose)
    assert "mark_static(raw_sampled_token_ids, 1)" in source, (
        "the sampler-output column dimension must be specialized before the "
        "compiled call; nothing inside the graph can undo a symbolic input"
    )
    # And it must happen before the model is invoked, or it specializes
    # nothing.
    assert source.index("mark_static") < source.index("stacked_tokens, drafts_only")


def test_the_extraction_helper_does_not_read_the_incoming_shape():
    """It takes the extents; it must not re-derive them from the tensor."""
    import ast
    import inspect
    import textwrap

    from vllm_neuron.model.qwen3_5.mtp import extract_accepted_tokens

    params = list(inspect.signature(extract_accepted_tokens).parameters)
    assert "columns" in params and "rows" in params

    # Check the code, not the prose: the docstring explains the shape reads it
    # exists to avoid, so a naive text search finds its own explanation.
    tree = ast.parse(textwrap.dedent(inspect.getsource(extract_accepted_tokens)))
    func = tree.body[0]
    body = func.body[1:] if ast.get_docstring(func) else func.body
    code = "\n".join(ast.unparse(node) for node in body)
    assert "raw_sampled_token_ids.shape" not in code


def test_the_mtp_module_does_not_import_the_eagle_model():
    """No functional dependency on the EAGLE path.

    Both helpers used to be imported from ``llama3/eagle3_model.py``, and one
    of them carried the dynamic-shape bug above. They are restated here, so
    this module now depends on nothing EAGLE.
    """
    import vllm_neuron.model.qwen3_5.mtp as mtp

    source = pathlib.Path(mtp.__file__).read_text()
    assert "eagle3_model" not in source
    assert "llama3" not in source


@pytest.mark.parametrize("columns", [1, 3])
def test_extraction_matches_the_behaviour_it_replaced(columns):
    """Same answers as the EAGLE helper, on the shapes each case uses.

    Diffed against that implementation directly rather than against
    hand-computed expectations, so the port is checked rather than described.
    """
    from vllm_neuron.model.qwen3_5.mtp import extract_accepted_tokens as ours

    eagle = pytest.importorskip(
        "vllm_neuron.model.llama3.eagle3_model"
    ).extract_accepted_tokens

    torch.manual_seed(5)
    vocab, k = 64, 2
    tokens = 6
    for _ in range(4):
        input_ids = torch.randint(0, vocab, (tokens,), dtype=torch.int32)
        positions = torch.tensor([tokens - 1], dtype=torch.long)
        raw = torch.randint(0, vocab, (1, columns), dtype=torch.int32)
        if columns > 1:
            # Mark a rejection, which is the case the correction exists for.
            raw[0, -1] = -1
        mine = ours(
            input_ids.clone(), positions.clone(), raw.clone(), vocab, k, 1, columns
        )
        theirs = eagle(input_ids.clone(), positions.clone(), raw.clone(), vocab, k)
        for a, b in zip(mine, theirs):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
