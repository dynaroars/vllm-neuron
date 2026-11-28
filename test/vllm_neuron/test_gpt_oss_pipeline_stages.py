# SPDX-License-Identifier: Apache-2.0
"""What each GPT-OSS pipeline stage builds, names, and claims to own.

A pipeline stage is only correct if the four things it declares agree with each
other and with the whole model:

* the parameters it instantiates,
* the checkpoint tensors its loader will read,
* the KV caches it asks vLLM to allocate,
* and the attention-metadata keys its forward pass looks up.

All four are keyed by *global* decoder-layer ID. That is the invariant these
tests pin: partitioning the model must be a pure regrouping -- the union over
the stages is exactly the single-stage model, tensor for tensor and name for
name, with nothing dropped, duplicated, or renumbered.

The models here are built on the meta device, so an eight-layer GPT-OSS costs
nothing to instantiate and no kernel ever runs. Numerical equivalence between
PP=1 and PP>1 is a separate question, answered on hardware by
``test_gpt_oss_pipeline_equivalence.py``.
"""

import pytest

torch = pytest.importorskip("torch")

from vllm.config import (  # noqa: E402
    ParallelConfig,
    VllmConfig,
    set_current_vllm_config,
)

from vllm_neuron.model.gpt_oss.config import GptOssConfig  # noqa: E402
from vllm_neuron.model.gpt_oss.model_bf16 import (  # noqa: E402
    GptOssForCausalLM,
)
from vllm_neuron.model.neuron_config import NeuronConfig  # noqa: E402
from vllm_neuron.parallel.pipeline import (  # noqa: E402
    PipelineStage,
    reset_pipeline_stage,
    set_pipeline_stage,
)

from .gpt_oss_tiny_checkpoint import TINY_CONFIG  # noqa: E402

NUM_LAYERS = TINY_CONFIG["num_hidden_layers"]


def _ensure_neuron_platform_resolved() -> None:
    """Make sure vLLM's platform proxy has resolved to the Neuron platform.

    ``vllm.platforms.current_platform`` is a lazy proxy that resolves once and
    caches. Importing ``vllm_neuron`` before anything touches that proxy leaves
    it resolved to ``UnspecifiedPlatform``, and then any bare ``VllmConfig()``
    -- including the one ``_reinit_vllm_model_parallel`` builds -- fails with
    "Failed to infer device type". Whether that happens depends on which test
    module pytest imported first, so this suite repairs it rather than
    depending on collection order.
    """
    import vllm.platforms as vllm_platforms

    if vllm_platforms.current_platform.device_type:
        return
    from vllm_neuron.vllm.platform import NeuronPlatform

    vllm_platforms.current_platform = NeuronPlatform()


@pytest.fixture(scope="module", autouse=True)
def _distributed(tmp_path_factory):
    """Provide the one-rank Gloo and Neuron groups used by the model."""
    import torch.distributed as dist
    from vllm.distributed.parallel_state import destroy_distributed_environment

    from vllm_neuron.parallel.neuron_parallel_state import (
        destroy_neuron_parallel_state,
        initialize_neuron_parallel_state,
        is_initialized,
    )

    _ensure_neuron_platform_resolved()
    owns_world = not dist.is_initialized()
    owns_neuron_groups = not is_initialized()
    if owns_world:
        rendezvous = tmp_path_factory.mktemp("gpt_oss_dist") / "rendezvous"
        dist.init_process_group(
            "gloo", init_method=rendezvous.as_uri(), rank=0, world_size=1
        )
    try:
        if owns_neuron_groups:
            initialize_neuron_parallel_state(tp_global_ranks=[0], local_rank=0)
        yield
    finally:
        if owns_neuron_groups:
            destroy_neuron_parallel_state()
        if owns_world:
            destroy_distributed_environment()


@pytest.fixture(autouse=True)
def _clean_stage():
    reset_pipeline_stage()
    yield
    reset_pipeline_stage()


def _build(stage: PipelineStage | None) -> GptOssForCausalLM:
    """Instantiate the tiny GPT-OSS model for one stage, on the meta device."""
    if stage is not None:
        set_pipeline_stage(stage)
    hf = dict(TINY_CONFIG)
    neuron_config = NeuronConfig(quantization="bf16", on_device_sampling_config=None)
    config = GptOssConfig.from_configs(hf, neuron_config)
    vllm_config = VllmConfig(parallel_config=ParallelConfig(tensor_parallel_size=1))
    with set_current_vllm_config(vllm_config), torch.device("meta"):
        return GptOssForCausalLM(config, batch_size=1)


def _stages(num_stages: int, layer_counts=None) -> list[PipelineStage]:
    return [
        PipelineStage.build(i, num_stages, NUM_LAYERS, layer_counts)
        for i in range(num_stages)
    ]


# ---------------------------------------------------------------------------
# Parameter names: global IDs, partitioned exactly once
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_stages", [2, 4])
def test_stage_parameters_partition_the_whole_model(num_stages):
    whole = {n for n, _ in _build(None).named_parameters()}

    seen: dict[str, int] = {}
    for stage in _stages(num_stages):
        reset_pipeline_stage()
        for name, _ in _build(stage).named_parameters():
            assert name not in seen, (
                f"{name} is built by both stage {seen.get(name)} and "
                f"stage {stage.stage_index}"
            )
            seen[name] = stage.stage_index

    assert set(seen) == whole, {
        "only in pipeline": sorted(set(seen) - whole),
        "only in single stage": sorted(whole - set(seen)),
    }


@pytest.mark.parametrize("num_stages", [2, 4])
def test_layer_parameters_carry_global_ids(num_stages):
    """``layers.5`` means layer 5 of the model on every stage that holds it.

    A ModuleList would renumber each stage's layers from zero, so stage 1's
    parameters would be named ``layers.0...`` and its checkpoint mapping,
    KV-cache names and captured graphs would all silently refer to layer 0.
    """
    for stage in _stages(num_stages):
        reset_pipeline_stage()
        model = _build(stage)
        ids = {
            int(n.split("model.layers.")[1].split(".")[0])
            for n, _ in model.named_parameters()
            if n.startswith("model.layers.")
        }
        assert ids == set(stage.layer_ids), (
            f"stage {stage.stage_index} should own {list(stage.layer_ids)}, "
            f"built {sorted(ids)}"
        )


def test_uneven_partition_still_partitions_exactly():
    whole = {n for n, _ in _build(None).named_parameters()}
    seen = set()
    for stage in _stages(3, [1, 6, 1]):
        reset_pipeline_stage()
        names = {n for n, _ in _build(stage).named_parameters()}
        assert not (names & seen)
        seen |= names
    assert seen == whole


# ---------------------------------------------------------------------------
# Which stage owns the ends of the model
# ---------------------------------------------------------------------------


def test_embedding_is_built_only_on_the_first_stage():
    for stage in _stages(4):
        reset_pipeline_stage()
        model = _build(stage)
        has_embed = any(
            n.startswith("model.embed_tokens") for n, _ in model.named_parameters()
        )
        assert has_embed is stage.is_first
        assert (model.model.embed_tokens is not None) is stage.is_first


def test_final_norm_lm_head_and_sampler_are_built_only_on_the_last_stage():
    for stage in _stages(4):
        reset_pipeline_stage()
        model = _build(stage)
        names = {n for n, _ in model.named_parameters()}
        assert ("model.norm.weight" in names) is stage.is_last
        assert ("lm_head.weight" in names) is stage.is_last
        assert (model.lm_head is not None) is stage.is_last
        assert (model.model.norm is not None) is stage.is_last


def test_intermediate_stages_hold_only_decoder_layers():
    stage = _stages(4)[1]
    names = {n for n, _ in _build(stage).named_parameters()}
    assert names, "an intermediate stage must still hold its layers"
    assert all(n.startswith("model.layers.") for n in names), sorted(
        n for n in names if not n.startswith("model.layers.")
    )


# ---------------------------------------------------------------------------
# KV cache declarations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_stages", [2, 4])
def test_kv_spec_declares_only_owned_layers_under_global_names(num_stages):
    """vLLM merges per-worker KV specs by layer name to size the pool.

    Declaring the whole model on every stage would multiply the cache; naming
    them locally would make stage 1's ``layers.0`` collide with stage 0's.
    """
    whole = [layer.name for layer in _build(None).get_kv_spec().layers]

    collected: list[str] = []
    for stage in _stages(num_stages):
        reset_pipeline_stage()
        names = [layer.name for layer in _build(stage).get_kv_spec().layers]
        assert names == [f"layers.{i}.self_attn" for i in stage.layer_ids]
        collected += names

    assert collected == whole


def test_bind_kv_cache_uses_global_layer_names():
    stage = _stages(4)[2]
    reset_pipeline_stage()
    model = _build(stage)
    caches = {
        f"layers.{i}.self_attn": [
            torch.zeros(1, 1, 1, 1, device="meta"),
            torch.zeros(1, 1, 1, 1, device="meta"),
        ]
        for i in stage.layer_ids
    }
    model.bind_kv_cache(caches)
    for i, layer in model.model.owned_layers():
        assert layer.self_attn.k_cache is caches[f"layers.{i}.self_attn"][0]


def test_bind_kv_cache_rejects_a_missing_owned_layer():
    stage = _stages(4)[2]
    reset_pipeline_stage()
    model = _build(stage)
    with pytest.raises(Exception, match="not initialized"):
        model.bind_kv_cache({})


# ---------------------------------------------------------------------------
# Attention-metadata keys and sliding-window parity
# ---------------------------------------------------------------------------


def test_first_layer_name_is_this_stage_s_first_owned_layer():
    """The model used to hard-code ``layers.0.self_attn`` to read batch shape.

    Only stage 0 has that key in its attention metadata; every other stage
    would raise a KeyError on its first decode step.
    """
    for stage in _stages(4):
        reset_pipeline_stage()
        model = _build(stage)
        assert (
            model.model.first_layer_name
            == f"layers.{stage.first_layer}.self_attn"
        )


def test_sliding_window_parity_follows_the_global_layer_index():
    """An odd-start stage must find its SWA layer one step into its run.

    Under ``[1, 6, 1]`` stage 1 spans layers 1..6, so its *first* layer is a
    full-attention layer and its first sliding-window layer is layer 2. A stage
    that counted locally would slide the window on layer 1 instead.
    """
    stage0, stage1, stage2 = _stages(3, [1, 6, 1])

    reset_pipeline_stage()
    m1 = _build(stage1)
    assert m1.model.first_layer_name == "layers.1.self_attn"
    assert m1.model.first_swa_layer_name == "layers.2.self_attn"
    assert m1.model.first_full_attention_layer_name == "layers.1.self_attn"

    # A single-layer stage on an even index has no full-attention layer...
    reset_pipeline_stage()
    m0 = _build(stage0)
    assert m0.model.first_swa_layer_name == "layers.0.self_attn"
    assert m0.model.first_full_attention_layer_name is None

    # ...and on an odd index, no sliding-window layer.
    reset_pipeline_stage()
    m2 = _build(stage2)
    assert m2.model.first_swa_layer_name is None
    assert m2.model.first_full_attention_layer_name == "layers.7.self_attn"


def test_single_stage_keeps_the_original_layer_zero_key():
    """PP=1 must be unchanged: the same key the model always used."""
    model = _build(None)
    assert model.model.first_layer_name == "layers.0.self_attn"
    assert model.model.first_swa_layer_name == "layers.0.self_attn"
    assert model.model.first_full_attention_layer_name == "layers.1.self_attn"


# ---------------------------------------------------------------------------
# Checkpoint mapping: a stage reads only its own tensors
# ---------------------------------------------------------------------------


def _checkpoint_keys_referenced(model) -> set[str]:
    """Every checkpoint tensor this model's loader would read.

    ``load_sharded_pipelined`` resolves each local parameter through the
    mapping, so the mapping's values -- restricted to parameters that exist --
    are exactly the checkpoint tensors the stage pulls off disk.
    """
    mappings = _weight_mappings(model)
    keys: set[str] = set()
    for name, _ in model.named_parameters():
        target = mappings.get(name, name)
        if isinstance(target, list):
            keys.update(target)
        else:
            keys.add(target)
    return keys


def _weight_mappings(model) -> dict:
    """Re-derive load_weights' HF-name mapping without touching a checkpoint.

    load_weights builds the mapping inline and then immediately opens the
    safetensors file, so the mapping is reconstructed here from the same rule
    it uses: one entry per *owned* global layer ID.
    """
    mappings: dict[str, object] = {}
    for layer_id in model.model.stage.layer_ids:
        p = f"model.layers.{layer_id}"
        mappings[f"{p}.self_attn.qkv_proj_weight"] = [
            f"{p}.self_attn.q_proj.weight",
            f"{p}.self_attn.k_proj.weight",
            f"{p}.self_attn.v_proj.weight",
        ]
        mappings[f"{p}.self_attn.qkv_proj_bias"] = [
            f"{p}.self_attn.q_proj.bias",
            f"{p}.self_attn.k_proj.bias",
            f"{p}.self_attn.v_proj.bias",
        ]
        mappings[f"{p}.self_attn.o_proj_weight"] = f"{p}.self_attn.o_proj.weight"
        mappings[f"{p}.self_attn.o_proj_bias"] = f"{p}.self_attn.o_proj.bias"
        mappings[f"{p}.mlp.experts.post_attention_layernorm.weight"] = (
            f"{p}.post_attention_layernorm.weight"
        )
        mappings[f"{p}.mlp.experts.router_weight"] = f"{p}.mlp.router.weight"
        mappings[f"{p}.mlp.experts.router_bias"] = f"{p}.mlp.router.bias"
        mappings[f"{p}.mlp.experts.gate_up_proj_weight"] = (
            f"{p}.mlp.experts.gate_up_proj"
        )
        mappings[f"{p}.mlp.experts.down_proj_weight"] = f"{p}.mlp.experts.down_proj"
    return mappings


@pytest.mark.parametrize("num_stages", [2, 4])
def test_a_stage_reads_only_its_own_checkpoint_tensors(num_stages):
    per_stage = []
    for stage in _stages(num_stages):
        reset_pipeline_stage()
        keys = _checkpoint_keys_referenced(_build(stage))
        layer_ids = {
            int(k.split("model.layers.")[1].split(".")[0])
            for k in keys
            if k.startswith("model.layers.")
        }
        assert layer_ids == set(stage.layer_ids)
        per_stage.append(keys)

    # Layer tensors are read by exactly one stage. The shared ends
    # (embedding, final norm, LM head) are each read by exactly one too,
    # because only one stage builds them.
    for a_idx, a in enumerate(per_stage):
        for b_idx, b in enumerate(per_stage):
            if a_idx < b_idx:
                assert not (a & b), sorted(a & b)


def test_the_pipeline_reads_the_same_checkpoint_tensors_as_a_single_stage():
    whole = _checkpoint_keys_referenced(_build(None))
    union: set[str] = set()
    for stage in _stages(4):
        reset_pipeline_stage()
        union |= _checkpoint_keys_referenced(_build(stage))
    assert union == whole


# ---------------------------------------------------------------------------
# The forward interface across a boundary
# ---------------------------------------------------------------------------


def test_a_non_first_stage_refuses_to_run_without_incoming_activations():
    """Better a named error than a stage quietly re-embedding token IDs."""
    stage = _stages(4)[1]
    model = _build(stage)
    attn_metadata = {
        "layers.2.self_attn": {"max_query_len": 1, "decode_token_threshold": 1}
    }
    with pytest.raises(ValueError, match="requires incoming hidden states"):
        model.model(
            input_ids=torch.zeros(4, dtype=torch.long, device="meta"),
            positions=torch.zeros(4, dtype=torch.long, device="meta"),
            attn_metadata=attn_metadata,
            hidden_states_in=None,
        )
