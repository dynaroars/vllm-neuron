# SPDX-License-Identifier: Apache-2.0
"""What a pipeline-parallel launch is allowed to ask for, and what it is told.

The first pipeline release supports one shape: GPT-OSS in BF16, tensor-parallel
inside each stage, one scheduled batch at a time. Everything else that touches a
stage boundary is refused. These tests exist because the *manner* of refusal is
the feature: a configuration that is silently accepted and then fails somewhere
inside a stage's forward pass -- or worse, produces plausible wrong text -- costs
far more than one that says which flag to change at startup.

They also pin the two things that must NOT change: PP=1 is untouched by any of
this, and asynchronous scheduling is turned off rather than left to break the
earlier stages' token bookkeeping.
"""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from vllm_neuron.vllm.platform import NeuronPlatform  # noqa: E402

NUM_LAYERS = 8


def make_config(**overrides):
    """A minimally-populated stand-in carrying only what the validator reads."""
    neuron_config = {"quantization": "bf16"}
    neuron_config.update(overrides.pop("neuron_config", {}))

    parallel = SimpleNamespace(
        pipeline_parallel_size=overrides.pop("pp", 2),
        tensor_parallel_size=overrides.pop("tp", 1),
        data_parallel_size=overrides.pop("dp", 1),
        enable_expert_parallel=overrides.pop("enable_expert_parallel", False),
        decode_context_parallel_size=overrides.pop("dcp", 1),
        prefill_context_parallel_size=overrides.pop("pcp", 1),
    )
    parallel.world_size = overrides.pop(
        "world_size", parallel.pipeline_parallel_size * parallel.tensor_parallel_size
    )
    parallel.local_world_size = overrides.pop("local_world_size", parallel.world_size)

    config = SimpleNamespace(
        parallel_config=parallel,
        model_config=SimpleNamespace(
            architecture=overrides.pop("architecture", "GptOssForCausalLM"),
            hf_config=SimpleNamespace(
                num_hidden_layers=overrides.pop("num_layers", NUM_LAYERS)
            ),
        ),
        additional_config={"neuron_config": neuron_config},
        scheduler_config=SimpleNamespace(
            async_scheduling=overrides.pop("async_scheduling", True)
        ),
        speculative_config=overrides.pop("speculative_config", None),
        kv_transfer_config=overrides.pop("kv_transfer_config", None),
        ec_transfer_config=overrides.pop("ec_transfer_config", None),
    )
    assert not overrides, f"unused overrides: {sorted(overrides)}"
    return config


def validate(config):
    NeuronPlatform._validate_pipeline_parallel_config(config)


# ---------------------------------------------------------------------------
# PP=1 is untouched
# ---------------------------------------------------------------------------


def test_single_stage_is_not_validated_at_all():
    """Every restriction below is a pipeline restriction, not a Neuron one.

    A PP=1 server must keep running MXFP4, expert parallelism, speculative
    decoding, DI connectors and async scheduling exactly as before.
    """
    config = make_config(
        pp=1,
        architecture="Qwen3MoeForCausalLM",
        neuron_config={"quantization": "mxfp4", "ep_degree": 8},
        enable_expert_parallel=True,
        speculative_config=SimpleNamespace(method="eagle3"),
        kv_transfer_config=SimpleNamespace(kv_connector="NeuronNixlConnector"),
        dcp=4,
        async_scheduling=True,
    )
    validate(config)
    assert config.scheduler_config.async_scheduling is True


def test_a_supported_pipeline_configuration_passes():
    config = make_config(pp=4, tp=1)
    validate(config)


# ---------------------------------------------------------------------------
# Model family and precision
# ---------------------------------------------------------------------------


def test_another_model_family_is_refused_by_name():
    """A family is admitted only once it has a stage-partitioned form.

    Relaxing the list without one does not produce a pipeline -- it produces
    every stage building the whole model and the last one answering.
    """
    config = make_config(architecture="LlamaForCausalLM")
    with pytest.raises(ValueError, match="not yet partitioned across stages"):
        validate(config)


@pytest.mark.parametrize("quantization", [None, "mxfp4", "mxfp8"])
def test_gpt_oss_bf16_must_be_asked_for_explicitly(quantization):
    """The GPT-OSS factory picks MXFP4 by default on trn3.

    Accepting an unset quantization would let a trn3 launch silently select the
    MXFP4 implementation, which has no stage-partitioned form.
    """
    config = make_config(neuron_config={"quantization": quantization})
    with pytest.raises(ValueError, match="quantization="):
        validate(config)


@pytest.mark.parametrize(
    "architecture",
    ["Qwen3_5ForCausalLM", "Qwen3_5ForConditionalGeneration"],
)
@pytest.mark.parametrize("quantization", ["bf16", "fp8", None])
def test_qwen3_5_is_accepted_in_both_precisions(architecture, quantization):
    """Qwen3.5's FP8 path is its BF16 modules with quantized projections
    swapped in, so both are partitioned by construction -- unlike GPT-OSS,
    where MXFP4 is a separate implementation.

    Both architecture names matter: every released checkpoint declares the
    ``ForConditionalGeneration`` wrapper, so omitting it would leave real
    checkpoints unservable under PP while tests using the bare name passed.
    """
    validate(
        make_config(
            architecture=architecture,
            neuron_config={"quantization": quantization},
        )
    )


def test_a_precision_qwen_has_no_partitioned_form_is_refused():
    config = make_config(
        architecture="Qwen3_5ForCausalLM",
        neuron_config={"quantization": "mxfp4"},
    )
    with pytest.raises(ValueError, match="quantization="):
        validate(config)


# ---------------------------------------------------------------------------
# Parallelism dimensions that must stay collapsed
# ---------------------------------------------------------------------------


def test_expert_parallelism_is_refused():
    config = make_config(enable_expert_parallel=True)
    with pytest.raises(ValueError, match="expert parallelism"):
        validate(config)


def test_an_explicit_ep_degree_is_refused_too():
    config = make_config(neuron_config={"ep_degree": 4})
    with pytest.raises(ValueError, match="expert parallelism"):
        validate(config)


def test_data_parallelism_is_refused():
    config = make_config(dp=2)
    with pytest.raises(ValueError, match="data_parallel_size=2"):
        validate(config)


@pytest.mark.parametrize(
    "field",
    ["attention_dp_size", "embedding_dp_size", "lm_head_dp_size", "mlp_dp_size"],
)
def test_component_data_parallelism_is_refused(field):
    config = make_config(neuron_config={field: 2})
    with pytest.raises(ValueError, match=f"{field}=2"):
        validate(config)


def test_sampling_data_parallelism_is_refused():
    config = make_config(
        neuron_config={"on_device_sampling_config": {"sampling_dp_degree": 2}}
    )
    with pytest.raises(ValueError, match="sampling_dp_degree=2"):
        validate(config)


@pytest.mark.parametrize("kind, key", [("decode", "dcp"), ("prefill", "pcp")])
def test_context_parallelism_is_refused(kind, key):
    config = make_config(**{key: 2})
    with pytest.raises(ValueError, match=f"{kind} context parallelism"):
        validate(config)


# ---------------------------------------------------------------------------
# Features whose control flow spans the boundary
# ---------------------------------------------------------------------------


def test_speculative_decoding_is_refused():
    config = make_config(speculative_config=SimpleNamespace(method="eagle3"))
    with pytest.raises(ValueError, match="speculative decoding"):
        validate(config)


def test_a_kv_connector_is_refused():
    config = make_config(
        kv_transfer_config=SimpleNamespace(kv_connector="NeuronNixlConnector")
    )
    with pytest.raises(ValueError, match="disaggregated KV connector"):
        validate(config)


def test_an_encoder_connector_is_refused():
    config = make_config(
        ec_transfer_config=SimpleNamespace(ec_connector="NeuronNixlECConnector")
    )
    with pytest.raises(ValueError, match="disaggregated encoder connector"):
        validate(config)


# ---------------------------------------------------------------------------
# Async scheduling
# ---------------------------------------------------------------------------


def test_default_async_scheduling_is_turned_off_not_refused():
    """vLLM resolves the async default to True before this hook runs.

    Under PP the earlier stages learn each step's sampled tokens from
    SchedulerOutput.new_token_ids, which upstream only populates when
    scheduling is synchronous. Silently leaving async on would feed them stale
    tokens, so the default is corrected rather than rejected.
    """
    config = make_config(async_scheduling=True)
    validate(config)
    assert config.scheduler_config.async_scheduling is False


def test_explicitly_requested_async_scheduling_is_refused(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        ["vllm", "serve", "m", "--async-scheduling", "--pipeline-parallel-size", "2"],
    )
    config = make_config(async_scheduling=True)
    with pytest.raises(ValueError, match="asynchronous scheduling"):
        validate(config)


def test_the_equals_spelling_of_the_flag_is_also_caught(monkeypatch):
    monkeypatch.setattr("sys.argv", ["vllm", "serve", "m", "--async-scheduling=True"])
    with pytest.raises(ValueError, match="asynchronous scheduling"):
        validate(make_config(async_scheduling=True))


# ---------------------------------------------------------------------------
# Placement
# ---------------------------------------------------------------------------


def test_a_world_that_is_not_tp_times_pp_is_refused():
    config = make_config(pp=2, tp=2, world_size=6)
    with pytest.raises(ValueError, match="Workers must be homogeneous"):
        validate(config)


def test_a_tensor_parallel_group_may_not_straddle_two_hosts():
    """TP collectives run on Neuron device links, which do not span hosts."""
    # TP=4, PP=2, but only 2 ranks per host: each TP group would be split.
    config = make_config(pp=2, tp=4, world_size=8, local_world_size=2)
    with pytest.raises(ValueError, match="must not cross a host boundary"):
        validate(config)


def test_whole_tensor_parallel_groups_per_host_are_accepted():
    config = make_config(pp=2, tp=4, world_size=8, local_world_size=4)
    validate(config)


# ---------------------------------------------------------------------------
# The layer partition, resolved at startup
# ---------------------------------------------------------------------------


def test_an_impossible_partition_fails_at_startup_with_the_real_layer_count():
    config = make_config(pp=2, neuron_config={"pipeline_layer_counts": [4, 3]})
    with pytest.raises(ValueError, match="sums to 7 but the model has 8"):
        validate(config)


def test_a_partition_with_the_wrong_number_of_stages_is_refused():
    config = make_config(pp=4, neuron_config={"pipeline_layer_counts": [4, 4]})
    with pytest.raises(ValueError, match="exactly one count per stage"):
        validate(config)


def test_an_empty_stage_is_refused():
    config = make_config(pp=2, neuron_config={"pipeline_layer_counts": [8, 0]})
    with pytest.raises(ValueError, match="positive integer"):
        validate(config)


def test_more_stages_than_layers_is_refused():
    config = make_config(pp=8, num_layers=4, world_size=8, local_world_size=8)
    with pytest.raises(ValueError, match="exceeds the model's decoder-layer count"):
        validate(config)


def test_a_valid_explicit_partition_is_accepted():
    validate(make_config(pp=2, neuron_config={"pipeline_layer_counts": [6, 2]}))
