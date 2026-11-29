# SPDX-License-Identifier: Apache-2.0
"""Assembling the FP8 Qwen3.5 decoder.

These build real modules on the meta device -- no weights, no Neuron -- and
check the things that silently undo quantization if they go wrong: parameter
dtypes, scale shapes, checkpoint mappings, and the blanket dtype cast in
``load_weights``.
"""

import pytest
import torch

from vllm_neuron.model.qwen3_5.config import Qwen3_5TextConfig
from vllm_neuron.model.qwen3_5.model_fp8 import (
    SCALE_SUFFIX,
    Qwen3_5AttentionFP8,
    Qwen3_5MLPFP8,
    resolve_module_classes,
)
from vllm_neuron.model.qwen3_5.model import Qwen3_5Attention, Qwen3_5MLP
from vllm_neuron.model.qwen3_5.parallel import resolve_sharding
from vllm_neuron.model.qwen3_5.weight_loaders_fp8 import FP8_DTYPE
from vllm_neuron.utils.weight_loader import get_weight_loader

_PMAX = 128


def _small_config(**kw):
    """A tiny but structurally faithful config: both layer kinds, real dims."""
    base = dict(
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        vocab_size=128,
        layer_types=["linear_attention", "linear_attention",
                     "linear_attention", "full_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=2,
    )
    base.update(kw)
    return Qwen3_5TextConfig(**base)


def _policy(config):
    return resolve_sharding(config, 1)


# ---------------------------------------------------------------------------
# Module class selection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("quantization", [None, "bf16"])
def test_bf16_selects_the_unquantized_modules(quantization):
    assert resolve_module_classes(quantization, None) == (
        Qwen3_5Attention,
        Qwen3_5MLP,
    )


def test_fp8_selects_the_quantized_modules():
    assert resolve_module_classes("fp8", None) == (
        Qwen3_5AttentionFP8,
        Qwen3_5MLPFP8,
    )


def test_modules_to_not_convert_keeps_attention_in_bf16():
    """"MLP only" must be reachable by config, not by editing code."""
    attn, mlp = resolve_module_classes("fp8", ["self_attn"])
    assert attn is Qwen3_5Attention
    assert mlp is Qwen3_5MLPFP8


def test_modules_to_not_convert_keeps_the_mlp_in_bf16():
    attn, mlp = resolve_module_classes("fp8", ["mlp"])
    assert attn is Qwen3_5AttentionFP8
    assert mlp is Qwen3_5MLP


def test_excluding_everything_warns_rather_than_silently_doing_nothing(caplog):
    with caplog.at_level("WARNING"):
        resolve_module_classes("fp8", ["mlp", "self_attn"])
    assert "stays BF16" in caplog.text


# ---------------------------------------------------------------------------
# Parameter layout
# ---------------------------------------------------------------------------


def test_mlp_weights_are_fp8_with_a_scale_each():
    config = _small_config()
    with torch.device("meta"):
        mlp = Qwen3_5MLPFP8(config, _policy(config))

    for name in ("gate_proj_weight", "up_proj_weight", "down_proj_weight"):
        weight = getattr(mlp, name)
        scale = getattr(mlp, name + SCALE_SUFFIX)
        assert weight.dtype is FP8_DTYPE, name
        assert scale.dtype is torch.float32, name
        # One scale per output channel, broadcast across the partition dim.
        assert scale.shape == (_PMAX, weight.shape[1]), name


def test_the_qkv_projection_is_fp8_with_a_scale():
    config = _small_config()
    with torch.device("meta"):
        attn = Qwen3_5AttentionFP8(config, _policy(config), layer_idx=3)

    weight = attn.qkv_proj_weight
    scale = getattr(attn, "qkv_proj_weight" + SCALE_SUFFIX)
    assert weight.dtype is FP8_DTYPE
    assert scale.shape == (_PMAX, weight.shape[1])


def test_prepacked_qkv_chunks_match_fused_weight_and_scale(monkeypatch):
    from vllm_neuron.model.neuron_config import NeuronConfig
    from vllm_neuron.model.qwen3_5 import model
    from vllm_neuron.model.qwen3_5.weight_loaders import text_weight_mappings

    monkeypatch.setattr(model, "_MAX_FUSED_QKV_WIDTH", 384)
    cfg = _small_config(neuron_config=NeuronConfig(qwen_prepack_qkv=False))
    policy = _policy(cfg)
    with torch.device("meta"):
        baseline = Qwen3_5AttentionFP8(cfg, policy, layer_idx=3)
        cfg.neuron_config.qwen_prepack_qkv = True
        candidate = Qwen3_5AttentionFP8(cfg, policy, layer_idx=3)
    assert candidate.prepacked_qkv
    keys = text_weight_mappings(cfg)
    prefix = "model.layers.3.self_attn"
    assert keys[f"{prefix}.qkv_proj_weight"] == keys[f"{prefix}.qkv_tail_weight"]
    columns = (
        cfg.num_attention_heads * 2, cfg.num_key_value_heads, cfg.num_key_value_heads
    )
    generator = torch.Generator().manual_seed(13)
    slices = [
        torch.randn(heads * cfg.head_dim, cfg.hidden_size, generator=generator).bfloat16()
        for heads in columns
    ]
    for suffix in ("", "_scale"):
        fused = getattr(baseline, "qkv_proj_weight" + suffix)
        reference = get_weight_loader(fused).load(slices, 0)
        parts = [
            get_weight_loader(getattr(candidate, name + suffix)).load(slices, 0)
            for name in ("qkv_proj_weight", "qkv_tail_weight")
        ]
        assert all(part.is_contiguous() for part in parts)
        assert torch.equal(torch.cat(parts, dim=1).view(torch.uint8), reference.view(torch.uint8))


def test_input_major_gdn_uses_original_shard_order():
    from vllm_neuron.model.neuron_config import NeuronConfig
    from vllm_neuron.model.qwen3_5.gated_deltanet import Qwen3_5GatedDeltaNet

    cfg = _small_config(neuron_config=NeuronConfig())
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        baseline = Qwen3_5GatedDeltaNet(cfg, layer_idx=0)
        cfg.neuron_config.qwen_prepack_gdn = True
        torch.manual_seed(42)
        candidate = Qwen3_5GatedDeltaNet(cfg, layer_idx=0)
    generator = torch.Generator().manual_seed(42)
    for name in ("in_proj_qkv", "in_proj_z", "out_proj"):
        original = getattr(baseline, name)
        packed = getattr(candidate, name)
        assert torch.equal(packed.weight.T, original.weight)
        checkpoint = torch.randn(original.weight.shape, generator=generator).bfloat16()
        shard = get_weight_loader(original.weight).load([checkpoint], 0)
        loaded = get_weight_loader(packed.weight).load([checkpoint], 0)
        assert loaded.is_contiguous() and torch.equal(loaded.T, shard)
        packed.weight = torch.nn.Parameter(loaded, requires_grad=False)
        for tokens in (1, 5):
            hidden = torch.randn(2, tokens, shard.shape[1], generator=generator).bfloat16()
            assert torch.equal(packed(hidden), torch.nn.functional.linear(hidden, shard))


def test_the_output_projection_stays_bf16():
    """The o-proj ROW kernel asserts D <= 128 of the 4D layout and N <= 17 of
    the 2D one; this model's head_dim is 256, so neither reading is reachable.
    Quantizing it anyway compiles nothing -- it fails at graph extraction."""
    config = _small_config()
    with torch.device("meta"):
        attn = Qwen3_5AttentionFP8(config, _policy(config), layer_idx=3)

    assert attn.o_proj_weight.dtype is torch.bfloat16
    assert not hasattr(attn, "o_proj_weight" + SCALE_SUFFIX)
    # ...and it therefore uses the unquantized projection unchanged.
    assert type(attn)._out_proj is Qwen3_5Attention._out_proj


def test_fp8_modules_keep_the_bf16_shapes():
    """Quantization must change dtype only -- a shape change would mean the
    sharding or transposition logic was accidentally restated."""
    config = _small_config()
    with torch.device("meta"):
        bf16 = Qwen3_5MLPFP8(config, _policy(config))
        ref = Qwen3_5MLP(config, _policy(config))
    for name in ("gate_proj_weight", "up_proj_weight", "down_proj_weight"):
        assert getattr(bf16, name).shape == getattr(ref, name).shape


def test_every_fp8_parameter_carries_a_loader():
    """A parameter with no loader is silently filled with the raw checkpoint
    slice -- bf16 bytes into an fp8 tensor."""
    config = _small_config()
    with torch.device("meta"):
        mlp = Qwen3_5MLPFP8(config, _policy(config))
    for name, param in mlp.named_parameters():
        assert get_weight_loader(param).transform is not None, name


def test_scales_are_parameters_so_the_loader_pipeline_fills_them():
    """``checkpoints.py`` iterates ``named_parameters()`` only, so a scale
    declared as a buffer would never be loaded at all."""
    config = _small_config()
    with torch.device("meta"):
        mlp = Qwen3_5MLPFP8(config, _policy(config))
    names = {n for n, _ in mlp.named_parameters()}
    assert "gate_proj_weight" + SCALE_SUFFIX in names
    assert not list(mlp.named_buffers())


# ---------------------------------------------------------------------------
# Checkpoint wiring
# ---------------------------------------------------------------------------


def _build_model(quantization):
    from vllm_neuron.model.neuron_config import NeuronConfig
    from vllm_neuron.model.qwen3_5.model import Qwen3_5TextForCausalLM

    # On-device sampling builds a Sampler against the TP process group, which
    # does not exist outside an engine. Irrelevant to weight precision.
    neuron_config = NeuronConfig(
        quantization=quantization, on_device_sampling_config=None
    )
    config = _small_config(neuron_config=neuron_config)
    with torch.device("meta"):
        return Qwen3_5TextForCausalLM(config)


def test_scale_parameters_map_to_their_weight_checkpoint_key():
    """The scale is derived from the weight, so it reads the same key. Without
    a mapping it would be looked up under its own name, which no checkpoint
    has, and strict loading would fail."""
    model = _build_model("fp8")
    from vllm_neuron.model.qwen3_5.weight_loaders import text_weight_mappings

    mappings = text_weight_mappings(model.config)
    extra = model._fp8_scale_mappings(mappings)

    assert extra, "fp8 model produced no scale mappings"
    for scale_name, key in extra.items():
        weight_name = scale_name[: -len(SCALE_SUFFIX)]
        assert key == mappings[weight_name]

    # The fused QKV weight maps to a list of three keys; its scale must too.
    qkv = [k for k in extra if "qkv_proj_weight" in k]
    assert qkv
    assert isinstance(extra[qkv[0]], list)
    assert len(extra[qkv[0]]) == 3


def test_the_bf16_model_produces_no_scale_mappings():
    model = _build_model(None)
    from vllm_neuron.model.qwen3_5.weight_loaders import text_weight_mappings

    assert model._fp8_scale_mappings(text_weight_mappings(model.config)) == {}


def test_gated_deltanet_layers_stay_bf16_under_fp8():
    """Their five projections are plain nn.Linear with no kernel quant path,
    so 20.7% of the 27B is deliberately left alone. If this ever changes, the
    coverage numbers in the docs change with it."""
    model = _build_model("fp8")
    # ``layers`` is a ModuleDict keyed by the *global* layer ID (pipeline
    # stages hold a contiguous run of global indices), so the key is "0".
    linear_layer = model.model.layers["0"]
    assert linear_layer.is_linear
    assert linear_layer.linear_attn.in_proj_qkv.weight.dtype is torch.bfloat16
    # ...while the MLP on that same layer is quantized.
    assert linear_layer.mlp.gate_proj_weight.dtype is FP8_DTYPE


def test_embeddings_and_lm_head_stay_bf16_under_fp8():
    model = _build_model("fp8")
    assert model.lm_head.weight.dtype is torch.bfloat16
    assert model.model.embed_tokens.weight.dtype is torch.bfloat16


# ---------------------------------------------------------------------------
# Platform gate
# ---------------------------------------------------------------------------


def test_trn2_is_allowed_once_the_hlo_cast_is_enabled(monkeypatch):
    """The blanket trn2 refusal was wrong and is gone.

    The CTE kernel's transpose-dtype assertion is real, but it is avoided by
    handing the kernel a packed fp8 activation -- ROW's input scale travels
    inside the tensor. What is left to check is the compiler flag, not the
    platform.
    """
    from unittest import mock

    from vllm_neuron.model.qwen3_5 import model_fp8

    monkeypatch.setenv("NEURON_CC_FLAGS", model_fp8._HLO_FP8FN_CAST_FLAG)
    with mock.patch("torch_neuronx.utils.get_platform_target", return_value="trn2"):
        assert model_fp8.unsupported_platform_reason() is None


def test_trn2_without_the_hlo_cast_names_the_compiler_error(monkeypatch):
    """UNSAFE_FP8FNCAST covers NKI only; the HLO entry boundary needs its own
    cast, and neuronx-cc's refusal (NCC_EVRF051) quotes just a custom-call
    line, so the startup message has to carry the identifier and the fix."""
    from unittest import mock

    from vllm_neuron.model.qwen3_5 import model_fp8

    monkeypatch.delenv("NEURON_CC_FLAGS", raising=False)
    with mock.patch("torch_neuronx.utils.get_platform_target", return_value="trn2"):
        reason = model_fp8.unsupported_platform_reason()
    assert reason is not None
    assert "NCC_EVRF051" in reason
    assert model_fp8._HLO_FP8FN_CAST_FLAG in reason


def test_an_existing_neuron_cc_flags_value_is_recognised(monkeypatch):
    """Operators append; the check must not demand an exact match."""
    from unittest import mock

    from vllm_neuron.model.qwen3_5 import model_fp8

    monkeypatch.setenv(
        "NEURON_CC_FLAGS", f"-O1 {model_fp8._HLO_FP8FN_CAST_FLAG} --verbose=INFO"
    )
    with mock.patch("torch_neuronx.utils.get_platform_target", return_value="trn2"):
        assert model_fp8.unsupported_platform_reason() is None


def test_trn3_is_allowed():
    from unittest import mock

    from vllm_neuron.model.qwen3_5 import model_fp8

    with mock.patch("torch_neuronx.utils.get_platform_target", return_value="trn3"):
        assert model_fp8.unsupported_platform_reason() is None


def test_a_cpu_run_with_no_runtime_is_not_this_functions_business():
    """`get_platform_target` raises without NRT. Nothing compiles on a bare CPU
    run anyway, so the gate must not turn that into an error."""
    from unittest import mock

    from vllm_neuron.model.qwen3_5 import model_fp8

    with mock.patch(
        "torch_neuronx.utils.get_platform_target", side_effect=RuntimeError("no NRT")
    ):
        assert model_fp8.unsupported_platform_reason() is None


# ---------------------------------------------------------------------------
# The MLP owns the post-attention RMSNorm
# ---------------------------------------------------------------------------


def _bound_fp8_mlp(config):
    """A real (non-meta) FP8 MLP with its norm bound and weights filled."""
    from vllm_neuron.model.qwen3_5.attention import Qwen3_5RMSNorm
    from vllm_neuron.model.qwen3_5.weight_loaders_fp8 import row_scale
    from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX

    torch.manual_seed(0)
    mlp = Qwen3_5MLPFP8(config, _policy(config))
    norm = Qwen3_5RMSNorm(config.hidden_size, config.rms_norm_eps, torch.bfloat16)
    with torch.no_grad():
        norm.weight.copy_(torch.rand(config.hidden_size) * 0.5 + 0.75)
    mlp.bind_post_attention_norm(norm)

    dense = {}
    for name in ("gate_proj_weight", "up_proj_weight", "down_proj_weight"):
        shape = getattr(mlp, name).shape
        w = (torch.randn(*shape, dtype=torch.float32) * 0.02).to(torch.bfloat16)
        dense[name] = w
        s = row_scale(w)
        q = (w.float() / s).clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX).to(FP8_DTYPE)
        with torch.no_grad():
            getattr(mlp, name).copy_(q)
            getattr(mlp, name + SCALE_SUFFIX).copy_(
                s.unsqueeze(0).expand(_PMAX, -1)
            )
    return mlp, norm, dense


def test_the_fp8_mlp_declares_that_it_owns_the_norm():
    """The decoder layer reads this to decide whether to normalize."""
    assert Qwen3_5MLPFP8.owns_post_attention_norm is True
    assert Qwen3_5MLP.owns_post_attention_norm is False


def test_an_unbound_norm_is_an_error_not_an_unnormalized_forward():
    config = _small_config()
    with torch.device("meta"):
        mlp = Qwen3_5MLPFP8(config, _policy(config))
    with pytest.raises(RuntimeError, match="no norm module was bound"):
        mlp._norm_weight()


def test_binding_the_norm_does_not_re_register_its_weight():
    """A second registration would give the norm weight two paths in
    named_parameters, and the dedup would silently move the name the
    checkpoint loader has to match."""
    config = _small_config()
    with torch.device("meta"):
        mlp = Qwen3_5MLPFP8(config, _policy(config))
        from vllm_neuron.model.qwen3_5.attention import Qwen3_5RMSNorm

        norm = Qwen3_5RMSNorm(config.hidden_size, config.rms_norm_eps, torch.bfloat16)
        mlp.bind_post_attention_norm(norm)
    names = dict(mlp.named_parameters()).keys()
    assert not any("layernorm" in n for n in names), sorted(names)
    # ...but it is still reachable, and is the *same object*.
    assert mlp.post_attention_layernorm is norm


def test_the_decoder_layer_does_not_also_normalize():
    """Normalization must be applied exactly once. The FP8 MLP fuses it with
    the activation quant, so the layer has to hand over the raw hidden state.
    """
    import inspect

    from vllm_neuron.model.qwen3_5.model import Qwen3_5DecoderLayer

    src = inspect.getsource(Qwen3_5DecoderLayer.forward)
    assert "owns_post_attention_norm" in src, (
        "the decoder layer must consult the MLP before applying "
        "post_attention_layernorm, or FP8 normalizes twice"
    )


def test_prefill_normalizes_exactly_once_and_matches_a_bf16_reference():
    """End to end on CPU: norm + FP8 SwiGLU against a dequantized reference.

    Catches a double-applied norm, a dropped norm, and a dropped weight
    scale -- each of which changes the answer by far more than e4m3's ~2.6%.
    """
    config = _small_config()
    mlp, norm, dense = _bound_fp8_mlp(config)

    x = torch.randn(16, config.hidden_size, dtype=torch.bfloat16)
    got = mlp.forward(x, is_prefill=True).float()

    normed = norm(x).float()
    g = normed @ dense["gate_proj_weight"].float()
    u = normed @ dense["up_proj_weight"].float()
    want = (torch.nn.functional.silu(g) * u) @ dense["down_proj_weight"].float()

    rel = ((got - want).norm() / want.norm()).item()
    assert rel < 0.08, f"relative error {rel:.2%} is too large for e4m3"


def test_a_doubly_normalized_forward_would_have_been_caught():
    """Guards the guard: normalizing twice must fail the comparison above, or
    that test proves nothing about where the norm is applied."""
    config = _small_config()
    mlp, norm, dense = _bound_fp8_mlp(config)

    x = torch.randn(16, config.hidden_size, dtype=torch.bfloat16)
    doubled = mlp.forward(norm(x), is_prefill=True).float()

    normed = norm(x).float()
    g = normed @ dense["gate_proj_weight"].float()
    u = normed @ dense["up_proj_weight"].float()
    want = (torch.nn.functional.silu(g) * u) @ dense["down_proj_weight"].float()

    rel = ((doubled - want).norm() / want.norm()).item()
    assert rel > 0.08, (
        "a second normalization did not change the result, so the "
        "exactly-once test cannot detect one"
    )


def test_decode_keeps_the_bf16_input_path():
    """Decode never packed and does not need to: TKG quantizes on device.
    It must still normalize, since the layer no longer does."""
    config = _small_config()
    mlp, norm, dense = _bound_fp8_mlp(config)

    x = torch.randn(4, config.hidden_size, dtype=torch.bfloat16)
    got = mlp.forward(x, is_prefill=False).float()

    normed = norm(x).float()
    g = normed @ dense["gate_proj_weight"].float()
    u = normed @ dense["up_proj_weight"].float()
    want = (torch.nn.functional.silu(g) * u) @ dense["down_proj_weight"].float()

    rel = ((got - want).norm() / want.norm()).item()
    assert rel < 0.08, f"decode relative error {rel:.2%}"
