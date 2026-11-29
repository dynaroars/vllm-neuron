# SPDX-License-Identifier: Apache-2.0
"""Per-channel FP8 variants of the Qwen3.5 MLP and full-attention modules.

These subclass their BF16 siblings and override two things: the parameter
declarations (FP8 weight plus an fp32 row scale) and the kernel call. Every
other part of the module -- sequence-parallel collectives, QK-norm, partial
RoPE, the output gate, cache reads -- is precision independent and stays in
:mod:`vllm_neuron.model.qwen3_5.model`.

That is a deliberate departure from ``llama3``, which keeps a full 1300-line
copy of its attention and MLP per quantization mode. Qwen3.5's kernel calls
were factored into ``_mlp``/``_qkv_proj``/``_out_proj`` seams precisely so the
quantized path could be a handful of overrides instead, and so a change to
RoPE or the output gate cannot land in one precision and be forgotten in the
other.

Coverage
--------
This reaches the three kernel-path projections -- **69.9%** of the served
weights of the 27B (MLP 61.6%, attention 6.0%, measured from the checkpoint).
The 48 GatedDeltaNet layers (20.7%) keep BF16: their five projections are
plain ``nn.Linear`` with no kernel quantization path. ``embed_tokens`` and
``lm_head`` (9.5%) also stay BF16.

Why ROW
-------
``QuantizationType.ROW`` is Trn2 per-channel FP8 whose *activation* scales are
computed on device at runtime (``mlp_parameters.py:179``). The alternative,
``STATIC``, asserts ``*_in_scale`` tensors that neither the BF16 checkpoint nor
the official ``Qwen/Qwen3.8-27B-FP8`` release (``activation_scheme="dynamic"``)
provides. ROW therefore needs no calibration set and no offline artifact, and
measured on the real checkpoint it is no less accurate than per-tensor scaling
-- the error is set by e4m3's 3-bit mantissa, not by scale granularity.
"""

import logging
import os

import torch
from nkilib.core.utils.common_types import QuantizationType
from torch import nn

import vllm_neuron.functional as NF
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    get_weight_loader,
    set_weight_loader,
)

from .model import Qwen3_5Attention, Qwen3_5MLP, _qkv_chunks
from .weight_loaders_fp8 import (
    FP8_CLAMP_MAX,
    FP8_DTYPE,
    fp8_scale_loader,
    fp8_weight_loader,
)

logger = logging.getLogger(__name__)

#: Partition dim the kernels broadcast a weight scale across.
_PMAX = 128

#: Suffix appended to a weight parameter's name to form its scale parameter.
#: The scale is a ``Parameter`` rather than a buffer on purpose: the checkpoint
#: loader iterates ``model.named_parameters()`` only
#: (``utils/checkpoints.py:348``), so a non-persistent buffer would never be
#: filled. llama3 works around that with a second manual load pass; declaring a
#: parameter lets the existing pipeline do it.
SCALE_SUFFIX = "_scale"


def _enable_legacy_fp8_cast() -> None:
    """Tell NKI to read ``torch.float8_e4m3fn`` as Trn2's legacy ``e4m3``.

    Without this, tracing dies at the first quantized kernel with::

        RuntimeError: float8_e4m3fn is not supported in nki.
        Set UNSAFE_FP8FNCAST to enable e4m3fn -> e4m3 casting.

    Torch has no legacy-e4m3 dtype, so an FP8 weight can only be *stored* as
    ``float8_e4m3fn``; Trn2's tensor engine only speaks legacy ``e4m3``. This
    flag is the documented bridge between the two
    (``nki/compiler/target.py:148-160``): on TRN2 it is the only setting under
    which ``float8_e4m3fn`` compiles at all.

    "Unsafe" refers to values in (240, 448] -- representable in OCP e4m3fn,
    but inf or NaN in legacy e4m3. That cannot happen here:
    :func:`~vllm_neuron.model.qwen3_5.weight_loaders_fp8.quantize_row_fp8`
    clamps every value to ``FP8_CLAMP_MAX``, which *is* 240 on Trn2, and the
    two encodings are bit-identical below it. The reinterpretation is exact.

    Set here rather than left to the operator because the two halves must
    agree: the flag without the clamp silently turns large weights into NaN,
    and the clamp without the flag simply fails to compile.
    """
    current = os.environ.get("UNSAFE_FP8FNCAST", "")
    if current.lower() not in ("1", "true", "yes", "on"):
        os.environ["UNSAFE_FP8FNCAST"] = "1"
        logger.info(
            "Qwen3.5 FP8: set UNSAFE_FP8FNCAST=1 so NKI reads float8_e4m3fn "
            "as Trn2's legacy e4m3. Exact here -- weights are clamped to %s.",
            FP8_CLAMP_MAX,
        )


#: The neuronx-cc option that casts F8E4M3FN to E4M3 at the HLO *entry
#: boundary*. Must be passed through to hlo2tensorizer: at driver level the
#: spelling ``NCC_EVRF051`` recommends does not exist in neuronx-cc
#: 2.27.5334.0, and the ``--internal-`` spelling that *is* accepted there is a
#: silent no-op for the verifier.
_HLO_FP8FN_CAST_FLAG = (
    "--internal-hlo2tensorizer-options=--experimental-unsafe-fp8e4m3fn-as-fp8e4m3"
)

#: Substring that identifies the flag above in ``NEURON_CC_FLAGS`` regardless
#: of how the operator spelled the pass-through or ordered other options.
_HLO_FP8FN_CAST_MARKER = "experimental-unsafe-fp8e4m3fn-as-fp8e4m3"


def unsupported_platform_reason() -> str | None:
    """Why FP8 cannot run here, or ``None`` if it can.

    Trn2 is supported. An earlier revision of this function refused it
    outright, and that refusal was wrong -- see the module docstring of
    ``tools/qwen3_5/run_fp8_component_gate.py`` for the measurement that
    replaced it. The reasoning it rested on is worth keeping, because it is
    the trap anyone re-treading this will hit:

    With quantized weights the CTE MLP kernel sets the PE-transpose
    destination dtype to the weight dtype (``mlp_cte_constants.py:145-157``)
    while the tensor being transposed is the bf16 hidden state, and gen3's
    transpose-mode ``nc_matmul`` requires the two to match::

        nc_matmul (transpose mode) dst dtype must match input dtype on gen3+,
        got dst=float8_e4m3 but input=bfloat16

    That is real, and it is not specific to ``ROW`` -- per-tensor ``STATIC``
    fails identically with a bf16 activation. The false step was concluding
    that ``ROW`` could not hand the kernel an fp8 activation instead, "because
    ROW has no input-scale argument". It has one; it is *packed into the
    activation tensor* rather than passed alongside it. nkilib's
    ``mlpp_input_has_packed_scale`` is true for logical-ROW as well as MX, and
    ``load_packed_hidden_scales`` reads a per-token fp32 multiplier from a
    trailing 4 bytes. So no calibration set and no ``STATIC`` migration are
    needed: :class:`Qwen3_5MLPFP8` owns the post-attention RMSNorm and calls
    ``NF.rmsnorm_quant(ROW)``, exactly as llama3's Trn2 static-FP8 MLP does.

    What remains genuinely required on Trn2 is an environment setting, and it
    is the one thing this function still checks. ``UNSAFE_FP8FNCAST`` (set by
    :func:`_enable_legacy_fp8_cast`) covers only the NKI-internal cast; the
    HLO entry boundary still carries F8E4M3FN and the compiler's verifier
    rejects it with ``NCC_EVRF051``. That cast is safe for the same reason as
    the NKI one -- the quantizer clamps to 240 and the encodings are
    bit-identical below it -- but it is a *compiler* flag, so it is reported
    rather than set behind the operator's back: ``NEURON_CC_FLAGS`` also
    carries unrelated options, and silently rewriting it would be a surprise
    the next failure could not be traced back to.
    """
    from torch_neuronx.utils import get_platform_target

    try:
        target = get_platform_target()
    except RuntimeError:
        # No NRT and no override: a bare CPU run, where nothing compiles
        # anyway. Not this function's business to fail.
        return None

    if not target.startswith("trn2"):
        return None

    if _HLO_FP8FN_CAST_MARKER in os.environ.get("NEURON_CC_FLAGS", ""):
        return None

    return (
        "FP8 on trn2 needs the HLO-boundary e4m3fn cast, which is not "
        "enabled. Torch can only store an FP8 weight as float8_e4m3fn, and "
        "neuronx-cc rejects that dtype at a graph entry on TRN1/TRN2:\n"
        "  [NCC_EVRF051] Data type F8E4M3FN is not supported on TRN1/TRN2.\n"
        "Set, before starting the server:\n"
        f'  NEURON_CC_FLAGS="{_HLO_FP8FN_CAST_FLAG}"\n'
        "(append it if NEURON_CC_FLAGS is already set). The cast is exact "
        "here: weights and activations are clamped to 240 and the legacy "
        "e4m3 and OCP e4m3fn encodings are bit-identical below it.\n"
        "Note that NCC_EVRF051 itself recommends "
        "'--experimental-unsafe-fp8e4m3fn-as-fp8e4m3' at driver level, which "
        "neuronx-cc 2.27.5334.0 does not recognize, and that the driver-level "
        "'--internal-' spelling is accepted but does nothing. The "
        "hlo2tensorizer pass-through above is the form that works. "
        "Alternatively use quantization='bf16'."
    )


def _quantize_parameter(module: nn.Module, name: str) -> None:
    """Swap one ``[contraction, out]`` weight for an FP8 weight + row scale.

    Reuses the loader the BF16 constructor already attached, wrapping it rather
    than restating the sharding, transposition and QKV-fusion rules -- those
    live in ``weight_loaders.py`` and must not be duplicated per precision.
    """
    param = getattr(module, name)
    base_loader = get_weight_loader(param)
    contraction, out = param.shape

    weight = nn.Parameter(
        torch.empty(contraction, out, dtype=FP8_DTYPE, device=param.device),
        requires_grad=False,
    )
    set_weight_loader(weight, fp8_weight_loader(base_loader))
    setattr(module, name, weight)

    scale = nn.Parameter(
        torch.empty(_PMAX, out, dtype=torch.float32, device=param.device),
        requires_grad=False,
    )
    set_weight_loader(scale, fp8_scale_loader(base_loader))
    setattr(module, name + SCALE_SUFFIX, scale)


class Qwen3_5MLPFP8(Qwen3_5MLP):
    """SwiGLU MLP with FP8 gate/up/down weights. 61.6% of the 27B.

    Owns the post-attention RMSNorm
    ----------------------------------
    Unlike the BF16 sibling, this module applies the norm itself, so the
    decoder layer must **not** (see ``owns_post_attention_norm``). That is not
    a tidiness choice: on prefill the norm and the activation quantization are
    one fused kernel call, because the CTE MLP kernel cannot take a bf16
    activation against FP8 weights at all. gen3's ``nc_matmul`` requires the
    transpose destination dtype to match its input, and with quantized weights
    the destination is fp8 while a bf16 hidden state is not -- the assertion
    that made FP8 prefill look impossible here. Feeding the kernel an already
    quantized activation removes the transpose entirely.

    ``NF.rmsnorm_quant(ROW)`` emits exactly the layout ``NF.mlp`` wants: FP8
    codes of width ``H+4`` carrying one fp32 per-token dequant multiplier in
    the trailing four bytes. Decode keeps the plain bf16-input path, which
    always worked -- TKG quantizes on device and needs no pack.
    """

    _FP8_WEIGHTS = ("gate_proj_weight", "up_proj_weight", "down_proj_weight")

    #: Tells :class:`Qwen3_5DecoderLayer` to hand over the un-normalized hidden
    #: state and skip its own ``post_attention_layernorm``, so the
    #: normalization is applied exactly once.
    owns_post_attention_norm = True

    def __init__(self, config, policy):
        super().__init__(config, policy)
        for name in self._FP8_WEIGHTS:
            _quantize_parameter(self, name)
        self.rms_norm_eps = config.rms_norm_eps
        #: Bound by the decoder layer, which constructs the norm module. Held
        #: inside a tuple so ``nn.Module.__setattr__`` does not register it as
        #: a *submodule of the MLP as well*: the norm already belongs to the
        #: decoder layer, and a second registration would give its weight two
        #: paths in ``named_parameters`` (deduplicated to whichever is walked
        #: first), silently moving the name the checkpoint loader must match.
        self._norm_ref: tuple[nn.Module, ...] = ()

    def bind_post_attention_norm(self, norm: nn.Module) -> None:
        self._norm_ref = (norm,)

    @property
    def post_attention_layernorm(self) -> nn.Module:
        return self._norm_ref[0]

    def _norm_weight(self) -> torch.Tensor:
        """The folded gamma, as ``NF.rmsnorm_quant`` wants it (``[H]``).

        ``Qwen3_5RMSNorm`` stores HF's ``1.0 + weight`` already folded in by
        the loader and applies the ordinary ``weight * x_norm``, which is the
        form the fused kernel computes. So this passes the parameter straight
        through -- re-deriving or re-folding it here would double the fold.
        """
        if not self._norm_ref:
            raise RuntimeError(
                "Qwen3_5MLPFP8 owns the post-attention RMSNorm but no norm "
                "module was bound. Qwen3_5DecoderLayer must call "
                "bind_post_attention_norm(); without it the MLP would consume "
                "an un-normalized hidden state and quantize the wrong range."
            )
        return self.post_attention_layernorm.weight

    def _mlp(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """FP8 projections. ``hidden_states`` is packed on prefill, bf16 on decode."""
        return NF.mlp(
            hidden_states,
            self.gate_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
            quantization_type=QuantizationType.ROW,
            gate_w_scale=self.gate_proj_weight_scale,
            up_w_scale=self.up_proj_weight_scale,
            down_w_scale=self.down_proj_weight_scale,
        )

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        # Normalize *before* the sequence-parallel gather on the decode path
        # and after it on prefill -- both are correct, because RMSNorm is
        # per-token and sequence parallelism splits tokens (dim 0), never the
        # hidden dim. Prefill defers it so the norm can fuse with the quant.
        if not is_prefill:
            return super().forward(
                self.post_attention_layernorm(hidden_states), is_prefill
            )

        if self.world_size > 1:
            # Gather in BF16, then pack. Packing first would send the four
            # scale bytes through an FP8 collective, where they are indexed as
            # data: the gather concatenates along dim 0 so each rank's tail
            # would survive, but every downstream op treats [T, H+4] as one
            # dtype, and a reduce-style collective would arithmetically mix
            # scale bytes with codes. Gathering bf16 keeps the pack local and
            # makes the per-token scales exact for the tokens this rank sees.
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        packed = NF.rmsnorm_quant(
            hidden_states,
            self._norm_weight(),
            eps=self.rms_norm_eps,
            quantization_type=QuantizationType.ROW,
        )
        output = self._mlp(packed)

        if self.world_size > 1:
            output = self.tp_group.reduce_scatter(output, dim=0)
        return output


class Qwen3_5AttentionFP8(Qwen3_5Attention):
    """Full attention with an FP8 QKV projection. ~4% of the 27B.

    The attention itself still runs in BF16: ``flash_attention`` reads the
    dense KV cache, which this does not touch (KV-cache quantization is a
    separate, orthogonal feature driven by ``kv_cache_dtype``).

    The output projection stays BF16
    ------------------------------------
    It was quantized here originally, and cannot be. The o-proj kernel's ROW
    path requires the 4D ``[B, N, D, S]`` layout and asserts, of that layout,
    ``D <= 128`` and ``N <= 17``. This model's ``head_dim`` is **256**, so the
    D bound is exceeded whatever the caller does -- and passing the
    ``[B, S, N*D]`` layout the model actually uses makes the kernel infer
    ``N=128`` and trip the other bound instead. Measured at every prefill
    length:

        T=1/8/128   "Number of heads N must not exceed 17. Got N=128"
        T=256       "Head dimension D=256 exceeds 128, ... not yet supported
                     for ROW quantization"
        T=2048      the same, with D=2048

    -- so the "head dimension" in that message is the sequence length under
    the 2D layout, and the ROW o-proj path is unreachable for this model in
    both readings. BF16 o-proj compiles at every one of those lengths.

    The cost is small: the output projection is ~1.9% of the 27B's weights, so
    FP8 coverage goes from ~67.6% to ~65.7%. Quantizing it would need either a
    kernel that lifts ``D <= 128`` or a model with a 128-wide head.
    """

    def __init__(self, config, policy, layer_idx):
        super().__init__(config, policy, layer_idx)
        bounds = _qkv_chunks(self.qkv_proj_weight.shape[1])
        self.prepacked_qkv = bool(
            config.neuron_config
            and config.neuron_config.qwen_prepack_qkv
            and len(bounds) == 2
        )
        if self.prepacked_qkv:
            original = self.qkv_proj_weight
            loader = get_weight_loader(original)
            for (lo, hi), name in zip(bounds, ("qkv_proj_weight", "qkv_tail_weight")):
                # Shard and fuse in checkpoint order, then quantize only this
                # chunk's columns. Each ROW scale depends on one output column.
                weight = nn.Parameter(original.new_empty((original.shape[0], hi - lo)))

                def load_columns(slices, rank, start=lo, end=hi):
                    shard = loader.load(slices, rank)
                    return shard[:, start:end].contiguous()

                set_weight_loader(weight, SafetensorsWeightLoader(transform=load_columns))
                setattr(self, name, weight)
                _quantize_parameter(self, name)
        else:
            _quantize_parameter(self, "qkv_proj_weight")

    def _qkv_proj(self, hidden_states):
        if self.prepacked_qkv:
            first = self._qkv_projection(
                hidden_states,
                self.qkv_proj_weight,
                self.qkv_proj_weight_scale,
                quantization_type=QuantizationType.ROW,
            )
            second = self._qkv_projection(
                hidden_states,
                self.qkv_tail_weight,
                self.qkv_tail_weight_scale,
                quantization_type=QuantizationType.ROW,
            )
            return torch.cat((first, second), dim=-1)
        # Shares the BF16 path's output-dim split, which the 27B needs at TP=4
        # (fused width 3584 exceeds the kernel's SBUF budget, in *both*
        # precisions -- see Qwen3_5Attention._qkv_projection). Splitting a ROW
        # scale alongside its weight is exact: the scale is per output channel.
        return self._qkv_projection(
            hidden_states,
            self.qkv_proj_weight,
            scale=self.qkv_proj_weight_scale,
            quantization_type=QuantizationType.ROW,
        )

    # _out_proj is deliberately not overridden -- see the class docstring.


def resolve_module_classes(
    quantization: str | None, modules_to_not_convert: list[str] | None
) -> tuple[type, type]:
    """Return ``(AttentionCls, MLPCls)`` for the requested precision.

    ``modules_to_not_convert`` follows the convention already used by
    ``neuron_config`` (and by NxDI before it): a module stays BF16 if any
    entry matches its name. It is what makes "MLP only" reachable without a
    code change -- ``["self_attn"]`` keeps attention in BF16.
    """
    if quantization not in ("fp8",):
        return Qwen3_5Attention, Qwen3_5MLP

    _enable_legacy_fp8_cast()
    skip = tuple(modules_to_not_convert or ())

    def keep_bf16(module_name: str) -> bool:
        return any(entry and entry in module_name for entry in skip)

    attention_cls = Qwen3_5Attention if keep_bf16("self_attn") else Qwen3_5AttentionFP8
    mlp_cls = Qwen3_5MLP if keep_bf16("mlp") else Qwen3_5MLPFP8

    if attention_cls is Qwen3_5Attention and mlp_cls is Qwen3_5MLP:
        logger.warning(
            "Qwen3.5: quantization='fp8' but modules_to_not_convert=%s excludes "
            "both mlp and self_attn, so every weight stays BF16.",
            list(skip),
        )
    return attention_cls, mlp_cls
