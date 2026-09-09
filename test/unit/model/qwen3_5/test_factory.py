# SPDX-License-Identifier: Apache-2.0
"""Factory validation and registry gating for the Qwen3.5 family.

These exercise ``_validate_config`` directly rather than going through
``_select_implementation``, so they stay independent of the device model.
"""

import os
from unittest import mock

import pytest

from vllm_neuron.model.qwen3_5.config import Qwen3_5TextConfig
from vllm_neuron.model.qwen3_5.factory import Qwen3_5ForCausalLM
from vllm_neuron.model.qwen3_5.quantization import (
    Qwen3_5QuantizationSpec,
    WeightFormat,
)
from vllm_neuron.model.registry import get_models

#: The factory logs cached-prefill selection at INFO, and this package's
#: logging config leaves module loggers above that, so caplog has to name
#: the logger rather than only raising the root level.
_FACTORY_LOGGER = "vllm_neuron.model.qwen3_5.factory"


class _NeuronConfigStub:
    def __init__(self, quantization=None, kv_segment_size_buckets=None):
        self.quantization = quantization
        # Set by the engine whenever max_num_batched_tokens < max_model_len,
        # i.e. whenever segmented/chunked prefill is on.
        self.kv_segment_size_buckets = kv_segment_size_buckets


# ---------------------------------------------------------------------------
# Registry gating
# ---------------------------------------------------------------------------


def test_not_registered_by_default():
    """Registering unconditionally would advertise support that isn't ready."""
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("VLLM_NEURON_ENABLE_QWEN3_5", None)
        names = [name for name, _ in get_models()]
    assert "Qwen3_5ForCausalLM" not in names
    assert "Qwen3_5ForConditionalGeneration" not in names


def test_registered_under_the_env_gate():
    with mock.patch.dict(os.environ, {"VLLM_NEURON_ENABLE_QWEN3_5": "1"}):
        registered = dict(get_models())

    # Both the text arch and the multimodal wrapper resolve to the text model:
    # the shipped 3.6/3.8 checkpoints declare the ForConditionalGeneration name.
    assert registered["Qwen3_5ForCausalLM"] is Qwen3_5ForCausalLM
    assert registered["Qwen3_5ForConditionalGeneration"] is Qwen3_5ForCausalLM


def test_gate_does_not_disturb_existing_models():
    with mock.patch.dict(os.environ, {"VLLM_NEURON_ENABLE_QWEN3_5": "1"}):
        names = [name for name, _ in get_models()]
    for expected in ("LlamaForCausalLM", "Qwen3ForCausalLM", "GptOssForCausalLM"):
        assert expected in names


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------


def test_accepts_bf16():
    config = Qwen3_5TextConfig()
    for quantization in (None, "bf16"):
        Qwen3_5ForCausalLM._validate_config(config, _NeuronConfigStub(quantization))


@pytest.mark.parametrize("quantization", ["mxfp4", "mxfp8", "int8"])
def test_rejects_quantized_configs(quantization):
    """MX formats need Trn3 micro-scales, which Trainium2 does not have."""
    with pytest.raises(ValueError, match="is not supported for the"):
        Qwen3_5ForCausalLM._validate_config(
            Qwen3_5TextConfig(), _NeuronConfigStub(quantization)
        )


def test_accepts_fp8_and_says_what_it_costs(caplog):
    """FP8 is lossy in a way BF16 is not, and no startup check can verify
    output quality, so accepting it must come with the number attached."""
    with mock.patch("torch_neuronx.utils.get_platform_target", return_value="trn3"):
        with caplog.at_level("WARNING"):
            Qwen3_5ForCausalLM._validate_config(
                Qwen3_5TextConfig(), _NeuronConfigStub("fp8")
            )
    assert "2.6%" in caplog.text
    assert "BF16 baseline" in caplog.text


_HLO_CAST = (
    "--internal-hlo2tensorizer-options=--experimental-unsafe-fp8e4m3fn-as-fp8e4m3"
)


def test_fp8_on_trn2_is_accepted_once_the_hlo_cast_is_enabled(monkeypatch):
    """Trn2 FP8 works: the MLP hands the CTE kernel a packed fp8 activation.

    This used to be refused outright, on the belief that ROW could not accept
    a pre-quantized activation. It can -- the scale is packed into the tensor.
    """
    monkeypatch.setenv("NEURON_CC_FLAGS", _HLO_CAST)
    with mock.patch("torch_neuronx.utils.get_platform_target", return_value="trn2"):
        Qwen3_5ForCausalLM._validate_config(
            Qwen3_5TextConfig(), _NeuronConfigStub("fp8")
        )


def test_fp8_on_trn2_without_the_hlo_cast_fails_at_startup(monkeypatch):
    """neuronx-cc rejects F8E4M3FN at a graph entry (NCC_EVRF051).

    Without this gate the operator waits out graph extraction to be told by
    the compiler, in a message quoting only the offending custom-call line.
    """
    monkeypatch.delenv("NEURON_CC_FLAGS", raising=False)
    with mock.patch("torch_neuronx.utils.get_platform_target", return_value="trn2"):
        with pytest.raises(ValueError, match="HLO-boundary e4m3fn cast"):
            Qwen3_5ForCausalLM._validate_config(
                Qwen3_5TextConfig(), _NeuronConfigStub("fp8")
            )


def test_the_trn2_message_names_the_flag_that_actually_works(monkeypatch):
    """The flag NCC_EVRF051 recommends does not exist in this compiler.

    So the message has to carry the working pass-through spelling, or it sends
    the reader to an unrecognized-argument error.
    """
    monkeypatch.delenv("NEURON_CC_FLAGS", raising=False)
    with mock.patch("torch_neuronx.utils.get_platform_target", return_value="trn2"):
        with pytest.raises(ValueError) as excinfo:
            Qwen3_5ForCausalLM._validate_config(
                Qwen3_5TextConfig(), _NeuronConfigStub("fp8")
            )
    assert _HLO_CAST in str(excinfo.value)


def test_accepts_the_block_scaled_fp8_checkpoint_it_can_now_read(caplog):
    """The official FP8 release is readable, and says so.

    This used to raise. It had to, while nothing downstream read the scale
    tensors: ``text_weight_mappings`` names only ``.weight`` keys, so every
    ``.weight_scale_inv`` landed in ``unexpected_keys`` and the loader cast the
    raw ``float8_e4m3fn`` bytes to bfloat16 -- fluent, confidently wrong output
    announced by nothing. ``weight_loaders_fp8_checkpoint`` now reads it.
    """
    config = Qwen3_5TextConfig()
    config.quant_spec = Qwen3_5QuantizationSpec(
        weight_format=WeightFormat.FP8_BLOCK128
    )
    with caplog.at_level("INFO", logger=_FACTORY_LOGGER):
        Qwen3_5ForCausalLM._validate_config(config, _NeuronConfigStub())
    assert "block-scaled FP8" in caplog.text
    # The GDN surprise is worth saying out loud: this format quantizes it.
    assert "GatedDeltaNet" in caplog.text


def test_a_quantized_format_with_no_loader_is_still_refused():
    """Only the block-scaled format is readable. A format the parser learns to
    recognize later must raise until it has a loader too -- accepting it
    silently is the original failure mode."""

    class _FutureFormat:
        value = "some_future_format"

    spec = Qwen3_5QuantizationSpec(weight_format=WeightFormat.FP8_BLOCK128)
    # Bypass the frozen dataclass to stand in for a format that has no loader.
    object.__setattr__(spec, "weight_format", _FutureFormat())

    config = Qwen3_5TextConfig()
    config.quant_spec = spec
    with pytest.raises(ValueError, match="no loader for"):
        Qwen3_5ForCausalLM._validate_config(config, _NeuronConfigStub())


def test_an_unquantized_checkpoint_still_passes():
    """The complement, so the gate cannot be satisfied by rejecting everything."""
    config = Qwen3_5TextConfig()
    config.quant_spec = None
    Qwen3_5ForCausalLM._validate_config(config, _NeuronConfigStub())


def test_an_advertised_mtp_layer_neither_blocks_nor_alarms(caplog):
    """An advertised MTP layer must not block a real checkpoint.

    This once raised, on the premise that no released checkpoint ships MTP
    weights. That premise was wrong -- Qwen3.5-0.8B and Qwen3.8-27B both ship
    15 ``mtp.*`` tensors and both declare ``mtp_num_hidden_layers=1`` -- so
    raising made every real checkpoint unservable at every TP degree.

    It then warned "not implemented", which is now also wrong: the predictor
    lives in ``qwen3_5/mtp.py``. The target decoder still does not build it --
    speculation is opt-in through ``speculative_config`` -- so a checkpoint
    carrying a predictor nobody asked to use is the ordinary case and says so
    at INFO.
    """
    config = Qwen3_5TextConfig(mtp_num_hidden_layers=1)
    with caplog.at_level("INFO", logger=_FACTORY_LOGGER):
        Qwen3_5ForCausalLM._validate_config(config, _NeuronConfigStub())
    assert "mtp_num_hidden_layers=1" in caplog.text
    assert "'method': 'mtp'" in caplog.text
    assert "not implemented" not in caplog.text


def test_the_mtp_draft_is_registered_only_under_the_qwen3_5_gate():
    """The draft architecture must not advertise itself by default."""
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("VLLM_NEURON_ENABLE_QWEN3_5", None)
        names = [name for name, _ in get_models()]
    assert "Qwen3_5MTP" not in names

    with mock.patch.dict(os.environ, {"VLLM_NEURON_ENABLE_QWEN3_5": "1"}):
        registered = dict(get_models())
    from vllm_neuron.model.qwen3_5.mtp import Qwen3_5MTPForCausalLM

    assert registered["Qwen3_5MTP"] is Qwen3_5MTPForCausalLM
    assert registered["Qwen3_5MTPForCausalLM"] is Qwen3_5MTPForCausalLM
    # And it is a distinct class from the target factory: registering the
    # target under the draft's name would load a second full model.
    assert registered["Qwen3_5MTP"] is not registered["Qwen3_5ForCausalLM"]


def test_rejects_unsupported_tp_degree_at_startup():
    """An unsupported TP degree must fail loudly, not shard silently wrong."""
    config = Qwen3_5TextConfig(linear_num_key_heads=3, linear_num_value_heads=6)
    with mock.patch.object(Qwen3_5ForCausalLM, "_tp_degree", staticmethod(lambda: 2)):
        with pytest.raises(ValueError, match="not supported for Gated DeltaNet"):
            Qwen3_5ForCausalLM._validate_config(config, _NeuronConfigStub())


def test_accepts_bounded_cached_prefill_at_head_dim_256(caplog):
    with caplog.at_level("INFO", logger=_FACTORY_LOGGER):
        Qwen3_5ForCausalLM._validate_config(
            Qwen3_5TextConfig(), _NeuronConfigStub(kv_segment_size_buckets=[2048])
        )
    assert "bounded query tiles" in caplog.text
    assert "chunked prefill is on" in caplog.text


def test_single_shot_prefill_is_accepted_when_no_segment_buckets_are_set():
    """The complement: an empty bucket list is single-shot and must pass."""
    for buckets in (None, []):
        Qwen3_5ForCausalLM._validate_config(
            Qwen3_5TextConfig(), _NeuronConfigStub(kv_segment_size_buckets=buckets)
        )


def test_prefix_caching_is_refused_at_startup():
    """Refused because the layer kinds would disagree about history.

    A prefix hit shares full-attention KV between requests. It cannot share
    the GatedDeltaNet state, which is one page per request: the inheriting
    request owns a different page, never advanced over the shared prefix, and
    ``cached_seq_len > 0`` tells the layer to *keep* that page rather than
    zero it. Attention then sees the whole prefix and the recurrence sees
    none of it, with no error -- so this has to raise rather than warn.
    """
    config = Qwen3_5TextConfig()
    config.prefix_caching = True
    with pytest.raises(ValueError, match="does not support automatic prefix"):
        Qwen3_5ForCausalLM._validate_config(
            config, _NeuronConfigStub(kv_segment_size_buckets=None)
        )


def test_prefix_caching_is_refused_even_with_chunking_on():
    """Chunking does not make it safe; the two are independent.

    The runner requires segmented prefill *before* it will allow APC, so this
    is the combination a user would actually reach.
    """
    config = Qwen3_5TextConfig()
    config.prefix_caching = True
    with pytest.raises(ValueError, match="does not support automatic prefix"):
        Qwen3_5ForCausalLM._validate_config(
            config, _NeuronConfigStub(kv_segment_size_buckets=[2048])
        )


def test_the_refusal_names_the_flag_that_turns_it_off():
    """An operator has to be able to act on the message."""
    config = Qwen3_5TextConfig()
    config.prefix_caching = True
    with pytest.raises(ValueError) as excinfo:
        Qwen3_5ForCausalLM._validate_config(config, _NeuronConfigStub())
    message = str(excinfo.value)
    assert "--no-enable-prefix-caching" in message
    # And it must say chunked prefill is still fine, or the reader will
    # reasonably conclude that long prompts are broken too.
    assert "Chunked prefill" in message


def test_chunked_prefill_without_prefix_caching_is_still_announced(caplog):
    """The supported case: chunking on, prefix caching off."""
    with caplog.at_level("INFO", logger=_FACTORY_LOGGER):
        Qwen3_5ForCausalLM._validate_config(
            Qwen3_5TextConfig(), _NeuronConfigStub(kv_segment_size_buckets=[2048])
        )
    assert "chunked prefill is on" in caplog.text


def test_prefix_caching_defaults_off_outside_an_engine():
    """Unit tests and offline tools must get the single-shot path."""
    assert Qwen3_5ForCausalLM._prefix_caching_enabled() is False


def test_tp_degree_defaults_to_one_outside_an_engine():
    assert Qwen3_5ForCausalLM._tp_degree() == 1
