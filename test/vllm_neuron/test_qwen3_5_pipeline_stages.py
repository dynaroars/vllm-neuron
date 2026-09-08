# SPDX-License-Identifier: Apache-2.0
"""Qwen3.5 split across pipeline stages must equal the unsplit model.

The plan's pipeline gate is "compare a tiny real-weight fixture at PP=1 and
PP=4 and require deterministic token equality". This is that comparison at the
level where it can be made deterministic and cheap: the stages are built in
one process, the same weights are loaded into each, and the hidden states are
handed from one to the next exactly as the runner's transport would. No device
and no distributed init -- so what it checks is the *partitioning*, which is
the part that can silently be wrong.

Why this model makes partitioning easy to get wrong, and what is pinned here:

* Layer *kind* follows the global index -- ``config.layer_types[i]`` decides
  full-attention versus GatedDeltaNet. A stage that renumbered its layers from
  zero would build the wrong kind and load attention weights into a recurrent
  layer, so ``layers`` is keyed by global ID and the tests check the kinds
  land where they should.
* There are two cache groups, so the KV spec must be filtered for both. In the
  real 27B (``full_attention_interval`` 4) a 16-layer stage owns 4 paged
  caches and 12 recurrent states.
* Only full-attention metadata carries the prefill/decode split, so a stage
  of purely recurrent layers cannot schedule -- rejected at construction.
* The final norm must be applied once per token, not once per stage.
"""

import pytest

torch = pytest.importorskip("torch")

from vllm_neuron.model.kv_cache import CacheKind  # noqa: E402
from vllm_neuron.model.neuron_config import NeuronConfig  # noqa: E402
from vllm_neuron.model.qwen3_5.config import (  # noqa: E402
    FULL_ATTENTION,
    Qwen3_5TextConfig,
)
from vllm_neuron.model.qwen3_5.model import (  # noqa: E402
    Qwen3_5TextForCausalLM,
    attention_layer_name,
    linear_layer_name,
)
from vllm_neuron.parallel import pipeline as pipeline_mod  # noqa: E402
from vllm_neuron.parallel.pipeline import PipelineStage  # noqa: E402

#: 8 layers alternating GatedDeltaNet / full-attention. The real model's
#: interval is 4, but the point of the fixture is to exercise *stages*, and a
#: 2-layer stage must still own a full-attention layer to be schedulable (see
#: ``_require_schedulable_stage``). Alternating gives every 2-layer stage one,
#: so PP=4 over 8 layers is testable at all.
_LAYERS = 8


def _config():
    return Qwen3_5TextConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        # Deliberately != hidden_size, so returning logits where activations
        # are expected (or the reverse) is visible in the shape.
        vocab_size=128,
        rms_norm_eps=1e-6,
        layer_types=["linear_attention", "full_attention"] * 4,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        torch_dtype=torch.float32,
        neuron_config=NeuronConfig(on_device_sampling_config=None),
    )


@pytest.fixture
def as_stage(monkeypatch):
    """Build the next model as pipeline stage ``i`` of ``n``."""

    def _install(stage_index, num_stages, layer_counts=None):
        stage = PipelineStage.build(
            stage_index=stage_index,
            num_stages=num_stages,
            num_layers=_LAYERS,
            layer_counts=layer_counts,
            tensor_parallel_size=1,
        )
        monkeypatch.setattr(
            pipeline_mod, "pipeline_stage_or_none", lambda: stage, raising=True
        )
        monkeypatch.setattr(
            "vllm_neuron.model.qwen3_5.model.pipeline_stage_or_none",
            lambda: stage,
            raising=True,
        )
        return stage

    return _install


class TestOwnership:
    def test_a_stage_builds_only_its_own_layers_under_global_ids(self, as_stage):
        as_stage(1, 4)  # owns layers 2 and 3 of 8
        model = Qwen3_5TextForCausalLM(_config())
        assert sorted(model.model.layers.keys(), key=int) == ["2", "3"]
        assert [i for i, _ in model.model.owned_layers()] == [2, 3]

    def test_layer_kind_follows_the_global_index(self, as_stage):
        """Layer 3 is full-attention; on stage 1 it is the *second* layer owned.

        A stage that renumbered from zero would build a GatedDeltaNet layer
        here and load attention weights into it.
        """
        as_stage(1, 4)
        model = Qwen3_5TextForCausalLM(_config())
        assert model.model.layers["2"].is_linear
        assert not model.model.layers["3"].is_linear

    def test_only_the_first_stage_holds_the_embedding(self, as_stage):
        as_stage(0, 4)
        assert Qwen3_5TextForCausalLM(_config()).model.embed_tokens is not None
        as_stage(2, 4)
        assert Qwen3_5TextForCausalLM(_config()).model.embed_tokens is None

    def test_only_the_last_stage_holds_the_norm_and_lm_head(self, as_stage):
        as_stage(3, 4)
        last = Qwen3_5TextForCausalLM(_config())
        assert last.model.norm is not None and last.lm_head is not None
        as_stage(0, 4)
        first = Qwen3_5TextForCausalLM(_config())
        assert first.model.norm is None and first.lm_head is None

    def test_the_stages_partition_the_layers_exactly(self, as_stage):
        seen = []
        for i in range(4):
            as_stage(i, 4)
            seen += [j for j, _ in Qwen3_5TextForCausalLM(_config()).model.owned_layers()]
        assert sorted(seen) == list(range(_LAYERS)), "layers dropped or duplicated"

    def test_an_uneven_partition_is_honoured(self, as_stage):
        as_stage(0, 2, layer_counts=[6, 2])
        assert len(Qwen3_5TextForCausalLM(_config()).model.layers) == 6
        as_stage(1, 2, layer_counts=[6, 2])
        m = Qwen3_5TextForCausalLM(_config())
        assert [i for i, _ in m.model.owned_layers()] == [6, 7]

    def test_a_stage_with_no_full_attention_layer_is_refused(self, monkeypatch):
        """It could not schedule: only full-attention metadata carries the
        prefill/decode split, and a stage sees metadata for its layers alone.

        Constrains nothing real -- full_attention_interval is 4, so the 27B's
        [16,16,16,16] gives every stage four -- but it must fail at
        construction rather than on the first forward with a missing key.
        """
        config = _config()
        config.layer_types = ["linear_attention"] * 4 + ["full_attention"] * 4
        stage = PipelineStage.build(stage_index=0, num_stages=2, num_layers=_LAYERS)
        monkeypatch.setattr(
            "vllm_neuron.model.qwen3_5.model.pipeline_stage_or_none",
            lambda: stage,
            raising=True,
        )
        with pytest.raises(ValueError, match="none of which is a full-attention"):
            Qwen3_5TextForCausalLM(config)

    def test_a_partition_of_the_wrong_model_is_refused(self, as_stage, monkeypatch):
        """The layer IDs and the caches vLLM sized came from the other number."""
        stage = PipelineStage.build(
            stage_index=0, num_stages=2, num_layers=_LAYERS + 4
        )
        monkeypatch.setattr(
            "vllm_neuron.model.qwen3_5.model.pipeline_stage_or_none",
            lambda: stage,
            raising=True,
        )
        with pytest.raises(ValueError, match="partitioned over"):
            Qwen3_5TextForCausalLM(_config())


class TestKVSpec:
    def test_a_stage_declares_only_its_own_caches_in_both_groups(self, as_stage):
        as_stage(1, 4)  # layers 2, 3 -> one GDN, one full attention
        spec = Qwen3_5TextForCausalLM(_config()).get_kv_spec()
        names = {layer.name for layer in spec.layers}
        assert names == {linear_layer_name(2), attention_layer_name(3)}
        kinds = {layer.name: layer.cache_kind for layer in spec.layers}
        assert kinds[attention_layer_name(3)] is not CacheKind.MAMBA
        assert kinds[linear_layer_name(2)] is CacheKind.MAMBA

    def test_the_union_over_stages_is_the_whole_model(self, as_stage):
        union = set()
        for i in range(4):
            as_stage(i, 4)
            union |= {
                layer.name
                for layer in Qwen3_5TextForCausalLM(_config()).get_kv_spec().layers
            }
        config = _config()
        expected = {
            attention_layer_name(i)
            if t == FULL_ATTENTION
            else linear_layer_name(i)
            for i, t in enumerate(config.layer_types)
        }
        assert union == expected


class TestMetadataKeys:
    def test_the_first_layer_name_follows_the_stages_own_first_layer(self, as_stage):
        as_stage(0, 4)
        assert (
            Qwen3_5TextForCausalLM(_config()).model.first_layer_name
            == linear_layer_name(0)
        )
        as_stage(1, 2, layer_counts=[3, 5])
        # Stage 1 starts at global layer 3, which is full attention.
        assert (
            Qwen3_5TextForCausalLM(_config()).model.first_layer_name
            == attention_layer_name(3)
        )

    def test_a_stage_with_no_attention_metadata_says_so(self, as_stage):
        as_stage(0, 4)
        model = Qwen3_5TextForCausalLM(_config())
        with pytest.raises(KeyError, match="no full-attention metadata"):
            model.model._schedule_metadata({"layers.99.self_attn": {}})


NUM_BLOCKS, BLOCK_SIZE = 8, 16


def _init_weights(model, seed=0):
    """Fill every parameter deterministically.

    The modules declare their weights with ``torch.empty``, so an unfilled
    model forwards to NaN -- and NaN != NaN, which makes a PP-vs-PP=1
    comparison fail for a reason that has nothing to do with partitioning.

    The GatedDeltaNet state parameters need plausible values rather than
    arbitrary ones: ``A_log`` is exponentiated to form the decay, so a large
    positive draw overflows, and the norms are multiplicative.
    """
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("A_log"):
                param.fill_(-1.0)
            elif name.endswith("dt_bias"):
                param.zero_()
            elif name.endswith("norm.weight") or name.endswith("layernorm.weight"):
                param.fill_(1.0)
            else:
                param.copy_(
                    torch.randn(
                        param.shape, generator=generator, dtype=torch.float32
                    ).to(param.dtype)
                    * 0.02
                )
    return model


def _caches(config):
    from vllm_neuron.model.qwen3_5.parallel import resolve_sharding

    policy = resolve_sharding(config, 1)
    caches = {}
    for i, kind in enumerate(config.layer_types):
        if kind == FULL_ATTENTION:
            shape = (NUM_BLOCKS, policy.kv_heads_per_rank, BLOCK_SIZE, config.head_dim)
            caches[attention_layer_name(i)] = [torch.zeros(shape), torch.zeros(shape)]
        else:
            caches[linear_layer_name(i)] = [
                torch.zeros(
                    NUM_BLOCKS, config.conv_dim, config.linear_conv_kernel_dim - 1
                ),
                torch.zeros(
                    NUM_BLOCKS,
                    policy.v_heads_per_rank,
                    config.linear_key_head_dim,
                    policy.v_dim_per_rank,
                ),
            ]
    return caches


def _metadata(config, num_tokens):
    blocks = (num_tokens + BLOCK_SIZE - 1) // BLOCK_SIZE
    block_table = torch.arange(max(blocks, 1), dtype=torch.int32).view(1, -1)
    attn_meta = {
        "block_table_tensor": block_table,
        "slot_mapping": torch.arange(num_tokens, dtype=torch.int64),
        "max_query_len": num_tokens,
        "block_size": BLOCK_SIZE,
        "max_blocks_per_seq": block_table.shape[1],
        "decode_token_threshold": 1,
        "cached_seq_len": torch.tensor([[0]], dtype=torch.int32),
        "kv_segment_size": 0,
    }
    state_meta = {
        "block_table_tensor": torch.zeros(1, 1, dtype=torch.int32),
        "cached_seq_len": torch.tensor([[0]], dtype=torch.int32),
    }
    return {
        (attention_layer_name(i) if k == FULL_ATTENTION else linear_layer_name(i)): (
            attn_meta if k == FULL_ATTENTION else state_meta
        )
        for i, k in enumerate(config.layer_types)
    }


class TestPipelineEqualsSingleStage:
    """The gate: PP=4 must reproduce PP=1 exactly.

    Weights are copied by *name* from the whole model into each stage, which is
    only possible because ``layers`` is keyed by global ID -- the stage's
    ``model.layers.5.*`` is literally the same name as the whole model's. That
    is also the property being tested: if a stage renumbered its layers, the
    copy would put layer 5's weights into layer 1 and this would diverge.
    """

    @staticmethod
    def _run_whole(config, input_ids, positions):
        model = _init_weights(Qwen3_5TextForCausalLM(config).eval().float())
        model.bind_kv_cache(_caches(config))
        with torch.no_grad():
            hidden, _ = model.model(
                input_ids, positions, attn_metadata=_metadata(config, len(input_ids))
            )
        assert torch.isfinite(hidden).all(), "reference produced non-finite values"
        return model, hidden

    @staticmethod
    def _run_pipeline(config, whole_state, input_ids, positions, as_stage, n=4):
        """Run n stages in sequence, handing hidden states along as the runner does."""
        carried = None
        for i in range(n):
            as_stage(i, n)
            stage_model = Qwen3_5TextForCausalLM(config).eval().float()
            # Names are global, so this is an exact per-stage subset.
            own = {k: v for k, v in whole_state.items() if k in
                   dict(stage_model.named_parameters())}
            missing = stage_model.load_state_dict(own, strict=False)
            assert not missing.unexpected_keys, missing.unexpected_keys
            stage_model.bind_kv_cache(_caches(config))
            with torch.no_grad():
                carried, _ = stage_model.model(
                    input_ids,
                    positions,
                    attn_metadata=_metadata(config, len(input_ids)),
                    hidden_states_in=carried,
                )
        return carried

    def test_pp4_hidden_states_match_pp1(self, as_stage, monkeypatch):
        torch.manual_seed(0)
        config = _config()
        tokens = 12
        input_ids = torch.randint(0, config.vocab_size, (tokens,))
        positions = torch.arange(tokens, dtype=torch.int32)

        whole, expected = self._run_whole(config, input_ids, positions)
        whole_state = {k: v.detach().clone() for k, v in whole.named_parameters()}

        actual = self._run_pipeline(
            config, whole_state, input_ids, positions, as_stage, n=4
        )
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    def test_pp2_also_matches(self, as_stage):
        torch.manual_seed(0)
        config = _config()
        tokens = 12
        input_ids = torch.randint(0, config.vocab_size, (tokens,))
        positions = torch.arange(tokens, dtype=torch.int32)

        whole, expected = self._run_whole(config, input_ids, positions)
        whole_state = {k: v.detach().clone() for k, v in whole.named_parameters()}

        actual = self._run_pipeline(
            config, whole_state, input_ids, positions, as_stage, n=2
        )
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    def test_a_stage_that_normalized_early_would_be_caught(self, as_stage):
        """Guards the guard: the final norm must run once per token.

        If an intermediate stage applied ``self.norm``, the equality above
        would have to fail -- otherwise it is not testing where the norm runs.
        """
        torch.manual_seed(0)
        config = _config()
        tokens = 12
        input_ids = torch.randint(0, config.vocab_size, (tokens,))
        positions = torch.arange(tokens, dtype=torch.int32)

        whole, expected = self._run_whole(config, input_ids, positions)
        whole_state = {k: v.detach().clone() for k, v in whole.named_parameters()}

        # Apply the last stage's norm an extra time, standing in for an
        # intermediate stage having normalized too.
        as_stage(3, 4)
        last = Qwen3_5TextForCausalLM(config).eval().float()
        own = {k: v for k, v in whole_state.items() if k in
               dict(last.named_parameters())}
        last.load_state_dict(own, strict=False)
        assert torch.isfinite(last.model.norm.weight).all()
        doubled = last.model.norm(expected)
        assert not torch.allclose(doubled, expected, rtol=1e-5, atol=1e-5)

    def test_an_intermediate_stage_requires_incoming_hidden_states(self, as_stage):
        as_stage(1, 4)
        model = Qwen3_5TextForCausalLM(_config()).eval().float()
        model.bind_kv_cache(_caches(_config()))
        with pytest.raises(ValueError, match="requires incoming hidden states"):
            model.model(
                torch.zeros(4, dtype=torch.long),
                torch.arange(4, dtype=torch.int32),
                attn_metadata=_metadata(_config(), 4),
            )

    def test_an_intermediate_stage_returns_activations_not_logits(self, as_stage):
        """No lm_head on a middle stage, so the forward must stop early."""
        as_stage(1, 4)
        config = _config()
        model = Qwen3_5TextForCausalLM(config).eval().float()
        model.bind_kv_cache(_caches(config))
        tokens = 8
        with torch.no_grad():
            out = model(
                torch.zeros(tokens, dtype=torch.long),
                torch.arange(tokens, dtype=torch.int32),
                attn_metadata=_metadata(config, tokens),
                hidden_states_in=torch.zeros(tokens, config.hidden_size),
            )
        assert out.shape == (tokens, config.hidden_size)
        assert out.shape[-1] != config.vocab_size


class TestStageOwnershipOfParameters:
    def test_a_stage_maps_only_the_weights_it_holds(self, as_stage):
        as_stage(1, 4)
        model = Qwen3_5TextForCausalLM(_config())
        owned = {n for n, _ in model.named_parameters()}
        assert any(n.startswith("model.layers.2.") for n in owned)
        assert not any(n.startswith("model.layers.0.") for n in owned)
        assert not any(n.startswith("model.embed_tokens") for n in owned)
        assert not any(n.startswith("lm_head") for n in owned)
        # ...and the ownership predicate agrees with what was built.
        assert model._stage_owns_parameter("model.layers.2.mlp.gate_proj_weight")
        assert not model._stage_owns_parameter("model.layers.0.mlp.gate_proj_weight")
        assert not model._stage_owns_parameter("lm_head.weight")


def test_cached_prefill_preserves_whole_hybrid_model_and_decode():
    """Exercise real cache writes, GDN carry and RoPE across padded chunks."""
    config = _config()
    config.head_dim = 256
    torch.manual_seed(19)
    ids = torch.randint(0, config.vocab_size, (81,))
    whole = _init_weights(Qwen3_5TextForCausalLM(config).eval().float())
    chunked = _init_weights(Qwen3_5TextForCausalLM(config).eval().float())
    whole.bind_kv_cache(_caches(config))
    chunked.bind_kv_cache(_caches(config))
    with torch.no_grad():
        expected, _ = whole.model(ids[:80], torch.arange(80), attn_metadata=_metadata(config,80))
        pieces=[]
        for start in range(0,80,32):
            count=min(32,80-start)
            input_ids=torch.cat([ids[start:start+count],torch.zeros(32-count,dtype=torch.long)])
            positions=torch.cat([torch.arange(start,start+count),torch.zeros(32-count,dtype=torch.long)])
            metadata=_metadata(config,32)
            for name,meta in metadata.items():
                meta['cached_seq_len']=torch.tensor([[start]],dtype=torch.int32)
                meta['num_valid_tokens']=torch.tensor([count],dtype=torch.int32)
                if name.endswith('self_attn'):
                    meta['kv_segment_size']=32
                    meta['block_table_tensor']=torch.arange(6,dtype=torch.int32).view(1,-1)
                    meta['slot_mapping']=torch.cat([torch.arange(start,start+count),torch.full((32-count,),-1,dtype=torch.long)])
            output,_=chunked.model(input_ids,positions,attn_metadata=metadata)
            pieces.append(output[:count])
        torch.testing.assert_close(torch.cat(pieces),expected,rtol=1e-5,atol=1e-5)
        outputs=[]
        for model in (whole,chunked):
            metadata=_metadata(config,1)
            for name,meta in metadata.items():
                meta['cached_seq_len']=torch.tensor([[80]],dtype=torch.int32)
                if name.endswith('self_attn'):
                    meta['block_table_tensor']=torch.arange(6,dtype=torch.int32).view(1,-1)
                    meta['slot_mapping']=torch.tensor([80])
            output,_=model.model(ids[80:],torch.tensor([80]),attn_metadata=metadata)
            outputs.append(output)
        torch.testing.assert_close(*outputs,rtol=1e-5,atol=1e-5)
