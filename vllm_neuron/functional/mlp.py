# SPDX-License-Identifier: Apache-2.0
import math

import nki.language as nl
import torch
from torch import Tensor

from nkilib.core.mlp.mlp import mlp as nkilib_mlp
from nkilib.core.utils.common_types import (
    ActFnType,
    DtypeMode,
    NormType,
    QuantizationType,
)
from vllm_neuron import envs
from torch_neuronx.nki_hop import wrap_nki
from vllm_neuron.utils.neuron_utils import can_run_kernel

if envs.VLLM_NEURON_MLP_FORCE_TKG:
    import nki.isa as nisa
    from nkilib.core.mlp import mlp as _nkilib_mlp_module
    from nkilib.core.mlp import mlp_parameters

    _orig_is_mlp_tkg = mlp_parameters.is_mlp_tkg

    def _force_tkg_for_fp8(params):
        if (
            params.quant_params.is_quant()
            and not params.quant_params.is_dtype_mx()
            and nisa.get_nc_version() >= nisa.nc_version.gen3
        ):
            return True
        return _orig_is_mlp_tkg(params)

    mlp_parameters.is_mlp_tkg = _force_tkg_for_fp8
    _nkilib_mlp_module.is_mlp_tkg = _force_tkg_for_fp8

wrapped_mlp = wrap_nki(nkilib_mlp)

# nkilib kernel tiling constraints for grid=2 (lnc=2).
# from nkilib source code
# TODO: feature request - constants below needs to be exported by nki API
_NUM_HW_PSUM_BANKS = 8
_SRC_PROJ_INT_DIM_TILE_SIZE = 512
_TKG_BS_SEQLEN_THRESHOLD = 128
_MIN_H_FOR_I_SHARDING = 7168
_MIN_I_FOR_I_SHARDING = 1024
_MAX_T_FOR_I_SHARDING = 256

# A ROW-packed activation carries a per-row fp32 dequant scale in a trailing
# 4 bytes (one fp8 byte each), so the input is [T, H+4]. Not every caller packs
# (e.g. a bf16-in TKG path passes [T, H]); _can_use_kernel strips this tail only
# when present (H % 128 == 4).
#
# This is NOT MX-specific. nkilib takes a packed activation for any *logical
# ROW* mode -- ``mlpp_input_has_packed_scale`` is
# ``mlpp_has_quantized_input(p) and (p.quant_params.is_logical_quant_row() or
# is_quant_mx())`` -- and plain ``ROW`` FP8 reads the very same trailing fp32
# scalar via ``mlp_cte_basic_tensor_io.load_packed_hidden_scales``. Feeding it
# a pre-quantized FP8 activation is what clears the CTE transpose-dtype
# assertion ("nc_matmul (transpose mode) dst dtype must match input dtype on
# gen3+"), which fires whenever FP8 weights meet a bf16 activation.
_PACKED_SCALE_BYTES = 4

#: Back-compat alias: the MX weight loaders import this name.
_MX_PACKED_SCALE_BYTES = _PACKED_SCALE_BYTES

# Modes whose activation may arrive ROW-packed as [T, H+4]. ``MX`` additionally
# bypasses the 2D PSUM-bank check because its weights are pre-tiled and its
# ``gate_w.shape[1]`` is not I; plain ``ROW`` keeps 2D weights and so keeps that
# check. Compared against enum members directly rather than via
# ``is_logical_row()``: a bound-method call is not traceable by Dynamo
# ("Unexpected type in sourceless builder: method").
_PACKED_INPUT_QUANT_TYPES = (
    QuantizationType.MX,
    QuantizationType.ROW,
    QuantizationType.ROW_MX,
)

# MX weight-packing tile geometry (shared MX kernel layout, NOT model-specific).
# The H_X4_* / MX_CONTIGUOUS swizzles tile the contraction dim into 512-element
# tiles of 128 partitions x 4 x4-packed fp8 bytes. The per-model MX weight loaders
# (e.g. qwen3_vl) import these so the packed nn.Parameter shapes and the loader
# swizzle share one definition.
_PMAX = 128  # partition dim (nl.tile_size.pmax)
_Q_WIDTH = 4  # 4 float8_e4m3fn bytes per nl.float8_e4m3fn_x4 / uint32 element
_TILE_SIZE = _PMAX * _Q_WIDTH  # 512 -- the 512-element H/I tile of the MX layout


#: FP8 activation dtypes nkilib recognizes as a quantized input
#: (``mlpp_has_quantized_input``).
_FP8_INPUT_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)

#: nkilib stores a caller-supplied ``output_dtype`` without resolving it (see
#: ``_resolve_output_dtype``), so callers must hand it an nki dtype.
_TORCH_TO_NKI_DTYPE = {
    torch.bfloat16: nl.bfloat16,
    torch.float32: nl.float32,
    torch.float16: nl.float16,
}


def is_packed_row_input(
    hidden: Tensor, quantization_type: QuantizationType
) -> bool:
    """True when ``hidden`` is a ROW-packed FP8 activation of shape ``[T, H+4]``.

    The trailing 4 bytes hold one fp32 per-token dequant *multiplier*; nkilib
    reads it from the last fp32 column of the tensor viewed as fp32
    (``load_packed_hidden_scales``) and applies it once per projection, so
    ``x_fp8 * scale ~= x_bf16``. ``hidden_size`` is taken from
    ``down_w.shape[-1]``, never from this tensor, so the +4 does not perturb the
    kernel's geometry.

    Detected structurally (fp8 dtype *and* a +4 tail) rather than from the
    quantization mode alone, because a logical-ROW caller may legitimately pass
    an unpacked bf16 ``[T, H]`` activation on the decode path.
    """
    return (
        quantization_type in _PACKED_INPUT_QUANT_TYPES
        and hidden.dtype in _FP8_INPUT_DTYPES
        and hidden.shape[-1] % 128 == _PACKED_SCALE_BYTES
    )


def _resolve_output_dtype(output_dtype, hidden: Tensor, quantization_type):
    """Pick the ``output_dtype`` nkilib should allocate its HBM output with.

    Two nkilib behaviours make this necessary rather than a pass-through:

    * ``MLPParameters`` calls ``resolve_dtype_to_nki`` only on its ``None``
      branch (mlp_parameters.py:583) and otherwise stores the caller's value
      verbatim. A *torch* dtype therefore survives into ``sbm.alloc`` and is
      silently ignored, and the Native output metadata is declared from the
      hidden tensor instead.
    * With a quantized input that hidden tensor is FP8, so the declared output
      becomes ``f8e4m3fn`` while the kernel actually writes bf16
      (``_get_compute_data_type`` returns bf16 whenever the input is
      quantized). The mismatch does not fail in NKI -- it fails later in
      neuronx-cc, reported only as the offending custom-call line.

    So for a packed FP8 input we must name bf16 explicitly, as an *nki* dtype.
    """
    if output_dtype is not None:
        return _torch_dtype_to_nki(output_dtype)
    if is_packed_row_input(hidden, quantization_type):
        return nl.bfloat16
    return None


def _torch_dtype_to_nki(dtype):
    """Map a torch dtype to the nki dtype nkilib expects; pass nki dtypes through."""
    return _TORCH_TO_NKI_DTYPE.get(dtype, dtype)


def mlp(
    hidden: Tensor,
    gate_w: Tensor,
    up_w: Tensor,
    down_w: Tensor,
    eps: float = 1e-6,
    ln_w: Tensor | None = None,
    skip_gate: bool = False,
    act_fn: ActFnType = ActFnType.SiLU,
    gate_b: Tensor | None = None,
    up_b: Tensor | None = None,
    down_b: Tensor | None = None,
    norm_b: Tensor | None = None,
    norm_type: NormType = NormType.NO_NORM,
    fused_add_tensor: Tensor | None = None,
    store_fused_add_result: bool = False,
    quantization_type: QuantizationType = QuantizationType.NONE,
    gate_w_scale: Tensor | None = None,
    up_w_scale: Tensor | None = None,
    down_w_scale: Tensor | None = None,
    gate_up_in_scale: Tensor | None = None,
    down_in_scale: Tensor | None = None,
    quant_clipping_bound: float = 0.0,
    output_dtype: torch.dtype | None = None,
    gate_clamp_upper_limit: float | None = None,
    gate_clamp_lower_limit: float | None = None,
    up_clamp_upper_limit: float | None = None,
    up_clamp_lower_limit: float | None = None,
    gate_up_w_layout=None,
) -> Tensor | tuple[Tensor, Tensor]:
    """MLP API that automatically selects between nkilib NKI kernel and PyTorch fallback.

    This function checks kernel constraints and dispatches to:
    - nkilib MLP kernel: Default option when running on Neuron
    - PyTorch implementation: When in CPU mode (VLLM_NEURON_CPU_MODE=1) or constraints are violated

    Args:
        hidden: Input hidden state tensor with shape [T, H] where T is total tokens.
        gate_w: Gate projection weights with shape [H, I].
        up_w: Up projection weights with shape [H, I].
        down_w: Down projection weights with shape [I, H].
        eps: Epsilon for numerical stability in normalization (default: 1e-6).
        ln_w: Normalization weights (gamma) with shape [1, H].
        skip_gate: If True, skip gate projection and apply activation to up projection.
        act_fn: Activation function type (SiLU, GELU, GELU_Tanh_Approx, Swish).
        gate_b: Optional gate projection bias with shape [1, I].
        up_b: Optional up projection bias with shape [1, I].
        down_b: Optional down projection bias with shape [1, H].
        norm_b: Optional normalization bias with shape [1, H]. Only for LayerNorm.
        norm_type: Type of normalization (NO_NORM, RMS_NORM, RMS_NORM_SKIP_GAMMA, LAYER_NORM).
        fused_add_tensor: Optional tensor for fused residual add before normalization.
        store_fused_add_result: If True and fused_add_tensor is provided, return fused add
            result as second output.
        quantization_type: Quantization type (NONE, STATIC, ROW, MX).
        gate_w_scale: FP8 dequantization scales for gate weights.
        up_w_scale: FP8 dequantization scales for up weights.
        down_w_scale: FP8 dequantization scales for down weights.
        gate_up_in_scale: FP8 dequantization scales for gate/up input (static quant).
        down_in_scale: FP8 dequantization scales for down input (static quant).
        quant_clipping_bound: Clipping bound for FP8 row quantization (default: 0.0).
        output_dtype: Output tensor data type. If None, uses hidden tensor's dtype.
        gate_clamp_upper_limit: Upper clamp bound for gate projection results.
        gate_clamp_lower_limit: Lower clamp bound for gate projection results.
        up_clamp_upper_limit: Upper clamp bound for up projection results.
        up_clamp_lower_limit: Lower clamp bound for up projection results.

    Returns:
        Tensor with shape [T, H] normally, or tuple[Tensor, Tensor] when
        fused_add_tensor is provided and store_fused_add_result is True.

    Example:
        >>> import torch
        >>> from vllm_neuron.functional.mlp import mlp
        >>>
        >>> T, H, I = 32, 256, 512
        >>> hidden = torch.randn(T, H)
        >>> gate_w = torch.randn(H, I)
        >>> up_w = torch.randn(H, I)
        >>> down_w = torch.randn(I, H)
        >>> output = mlp(hidden, gate_w, up_w, down_w)
        >>> output.shape
        torch.Size([32, 256])
    """
    T, H = hidden.shape

    if _can_use_kernel(hidden, gate_w, gate_b, up_b, down_b, quantization_type):
        # Reshape [T, H] -> [1, T, H] for kernel (kernel expects [B, S, H])
        hidden_3d = hidden.unsqueeze(0)

        # Provide default normalization weights if norm is requested but ln_w is None
        if norm_type != NormType.NO_NORM and ln_w is None:
            ln_w = torch.ones((1, H), dtype=hidden.dtype, device=hidden.device)

        # Reshape fused_add_tensor to 3D if provided
        fused_add_3d = None
        if fused_add_tensor is not None:
            fused_add_3d = fused_add_tensor.unsqueeze(0)

        # The MXFP hardware path (MX / STATIC_MX / ROW_MX) does not use column
        # tiling -- the kernel asserts ``use_tkg_*_column_tiling=False`` whenever
        # ``is_dtype_mx()`` (mlp_parameters: "MX quantization (mxfp) does not use
        # column tiling"). Compare against the enum members directly rather than
        # calling ``quantization_type.is_mx()``: a bound-method call is not
        # traceable by Dynamo ("Unexpected type in sourceless builder: method"),
        # whereas the membership check is. Covers MX and ROW_MX, not only STATIC_MX.
        _column_tiling = quantization_type not in (
            QuantizationType.MX,
            QuantizationType.STATIC_MX,
            QuantizationType.ROW_MX,
        )

        result = wrapped_mlp[2](
            hidden_tensor=hidden_3d,
            gate_proj_weights_tensor=gate_w,
            up_proj_weights_tensor=up_w,
            down_proj_weights_tensor=down_w,
            normalization_weights_tensor=ln_w,
            gate_proj_bias_tensor=gate_b,
            up_proj_bias_tensor=up_b,
            down_proj_bias_tensor=down_b,
            normalization_bias_tensor=norm_b,
            fused_add_tensor=fused_add_3d,
            store_fused_add_result=store_fused_add_result,
            activation_fn=act_fn,
            normalization_type=norm_type,
            quantization_type=quantization_type,
            gate_w_scale=gate_w_scale,
            up_w_scale=up_w_scale,
            down_w_scale=down_w_scale,
            gate_up_in_scale=gate_up_in_scale,
            down_in_scale=down_in_scale,
            quant_clipping_bound=quant_clipping_bound,
            output_dtype=_resolve_output_dtype(
                output_dtype, hidden, quantization_type
            ),
            store_output_in_sbuf=False,
            eps=eps,
            skip_gate_proj=skip_gate,
            use_tkg_gate_up_proj_column_tiling=_column_tiling,
            use_tkg_down_proj_column_tiling=_column_tiling,
            use_tkg_down_proj_optimized_layout=False,
            gate_clamp_upper_limit=gate_clamp_upper_limit,
            gate_clamp_lower_limit=gate_clamp_lower_limit,
            up_clamp_upper_limit=up_clamp_upper_limit,
            up_clamp_lower_limit=up_clamp_lower_limit,
            force_cte_mode=False,
            dtype_mode=DtypeMode.AUTO,
            **(
                {"gate_up_w_layout": gate_up_w_layout}
                if gate_up_w_layout is not None
                else {}
            ),
        )

        # Handle return value: nkilib returns list/tuple when store_fused_add_result
        if isinstance(result, (tuple, list)):
            if store_fused_add_result and len(result) == 2:
                return result[0].squeeze(0), result[1].squeeze(0)
            return result[0].squeeze(0)
        return result.squeeze(0)
    else:
        # ``_torch_mlp_impl`` takes no scale arguments: it is a *bf16* reference
        # and cannot reconstruct quantized weights. Reaching it with quantized
        # weights used to produce one of two silent wrongnesses -- a
        # "matmul: input datatypes mismatched" RuntimeError from torch (bf16
        # activation against fp8 weights), or, once the dtypes happened to
        # agree, an answer computed from raw FP8 codes with the dequant scales
        # dropped on the floor. Neither is an acceptable fallback, so say what
        # is wrong and what would fix it.
        if quantization_type != QuantizationType.NONE and can_run_kernel(hidden):
            raise NotImplementedError(
                "NF.mlp: no NKI kernel is available for this quantized "
                f"configuration (quantization_type={quantization_type!r}, "
                f"hidden={tuple(hidden.shape)} {hidden.dtype}, "
                f"gate_w={tuple(gate_w.shape)} {gate_w.dtype}), and the torch "
                "fallback ignores weight scales, so it would return wrong "
                "numbers rather than slow ones. For CTE/prefill with FP8 "
                "weights, pass a ROW-packed FP8 activation of shape [T, H+4] "
                "(NF.rmsnorm_quant(QuantizationType.ROW) produces exactly "
                "that); a bf16 activation against FP8 weights cannot work on "
                "gen3+, where nc_matmul requires the transpose destination "
                "dtype to match its input."
            )
        if quantization_type != QuantizationType.NONE:
            # CPU / simulator reference. ``_torch_mlp_impl`` is a bf16
            # implementation, so reconstruct the operands it expects using the
            # *same* scale convention the kernel uses -- a per-token multiplier
            # from the packed tail, and one fp32 multiplier per weight output
            # channel. Without this the reference silently computes on raw FP8
            # codes and disagrees with the device by the scale factors.
            hidden, gate_w, up_w, down_w = _dequantize_for_reference(
                hidden,
                gate_w,
                up_w,
                down_w,
                quantization_type,
                gate_w_scale,
                up_w_scale,
                down_w_scale,
            )
        return _torch_mlp_impl(
            hidden=hidden,
            ln_w=ln_w,
            gate_w=gate_w,
            up_w=up_w,
            down_w=down_w,
            eps=eps,
            skip_gate=skip_gate,
            act_fn=act_fn,
            gate_b=gate_b,
            up_b=up_b,
            down_b=down_b,
            norm_b=norm_b,
            norm_type=norm_type,
            fused_add_tensor=fused_add_tensor,
            store_fused_add_result=store_fused_add_result,
        )


def _can_use_kernel(
    hidden: Tensor,
    gate_w: Tensor,
    gate_b: Tensor | None = None,
    up_b: Tensor | None = None,
    down_b: Tensor | None = None,
    quantization_type: QuantizationType = QuantizationType.NONE,
) -> bool:
    """Check if the nkilib NKI kernel can be used for the given dimensions.

    Returns False when ``VLLM_NEURON_CPU_MODE`` is enabled, the hidden tensor is on
    CPU, hidden dimension is not aligned to 128, or the model dimensions
    violate nkilib tiling constraints for grid=2 (lnc=2).

    The grid=2 constraints checked are:
    - **TKG mode** (T <= 96): Hidden dim is sharded across 2 cores, so
      ``H // 128`` must be even, i.e. ``H % 256 == 0``.
    - **CTE mode** (T > 96): Intermediate dim tiles must fit in PSUM banks.
      ``ceil(effective_I / 512) <= 8`` where ``effective_I`` is ``I // 2``
      when I-sharding is active, otherwise ``I``.

    Native-MX (``QuantizationType.MX``) is a special case, and it is path-neutral
    here (CTE *and* TKG share this gate; nkilib's ``is_mlp_tkg`` does the CTE/TKG
    split internally by ``B*S`` — this function never picks the path). ``gate_w`` is
    a pre-tiled swizzled weight whose ``shape[1]`` is NOT ``I``, and the activation
    may be EITHER ROW-packed FP8 ``[T, H+4]`` (CTE prefill: per-row dequant scale in
    a trailing 4 bytes) OR plain ``[T, H]`` (e.g. a TKG path that quantizes a bf16
    input on-device). Both break the plain 2D checks above, so for MX we:
      * strip a trailing +4 from H *only when present* (``H % 128 == 4``) before the
        128-alignment check, so a packed ``H+4`` and an unpacked ``H`` both validate;
      * bypass the ``gate_w.shape[1]``-derived PSUM-bank check entirely — the MX
        kernel pre-tiles the intermediate dim and validates its own layout/PSUM
        budget at trace time, failing loud if a config doesn't fit.

    Note: The nkilib kernel supports bfloat16 and float8 (float8_e4m3) dtypes.
    Other dtypes are not supported and will cause a validation error from nkilib.
    Callers are responsible for providing tensors with a supported dtype.

    Args:
        hidden: Input hidden state tensor with shape [T, H] (or [T, H+4] for MX).
        gate_w: Gate projection weights with shape [H, I] (or 6D for MX).
        gate_b: Optional gate projection bias with shape [1, I].
        up_b: Optional up projection bias with shape [1, I].
        down_b: Optional down projection bias with shape [1, H].
        quantization_type: Quantization type; ``MX`` takes the packed-input path.

    Returns:
        True if the NKI kernel can be used, False otherwise.

    Example:
        >>> hidden = torch.randn(32, 256, dtype=torch.bfloat16)
        >>> gate_w = torch.randn(256, 512, dtype=torch.bfloat16)
        >>> _can_use_kernel(hidden, gate_w)
        True
    """
    if not can_run_kernel(hidden):
        return False
    T, H = hidden.shape

    # Native-MX: strip a row-packed +4 tail when present (see _MX_PACKED_SCALE_BYTES),
    # then require 128-alignment. A real MX weight always has H % 128 == 0 (the
    # H_X4_INNERMOST swizzle requires it), so the H % 128 == 4 arm only ever fires on
    # a genuine ROW-packed [T, H+4] activation -- it can't silently eat 4 real
    # elements of an unpacked input. The kernel does its own I-tiling/PSUM-bank
    # validation, so skip the 2D-weight-derived bank check below.
    # Strip a ROW-packed +4 tail when present, for every mode that can carry one.
    # A real MX weight always has H % 128 == 0 (the H_X4_INNERMOST swizzle requires
    # it) and so does a plain [H, I] FP8 weight, so the H % 128 == 4 arm only ever
    # fires on a genuine ROW-packed [T, H+4] activation -- it can't silently eat 4
    # real elements of an unpacked input.
    packed_row_input = is_packed_row_input(hidden, quantization_type)
    if quantization_type in _PACKED_INPUT_QUANT_TYPES:
        H = H - _PACKED_SCALE_BYTES if H % 128 == _PACKED_SCALE_BYTES else H

    # Native-MX: the kernel pre-tiles the intermediate dim and validates its own
    # layout/PSUM budget at trace time, and gate_w.shape[1] is not I, so the
    # 2D-weight-derived bank check below cannot be applied.
    if quantization_type == QuantizationType.MX:
        return H % 128 == 0

    if H % 128 != 0:
        return False

    if T <= _TKG_BS_SEQLEN_THRESHOLD:
        # A ROW-packed activation is a *prefill* input and is not validated on
        # this path. nkilib reads the packed per-token scale in the CTE loader
        # (``mlp_cte_basic_tensor_io.load_packed_hidden_scales``); the TKG
        # decode path quantizes a bf16 input on device and has no need to
        # unpack one. Returning True here would hand the decode kernel a
        # tensor whose last four bytes are a scale it will treat as data, so
        # say no and let the caller's guard raise with the reason -- rather
        # than silently taking an unvalidated path or a scale-unaware
        # fallback. The FP8 model never gets here: it packs only on prefill.
        if packed_row_input:
            return False
        # TKG: hidden dim sharded across 2 cores, H1 = H//128 must be even
        if H % 256 != 0:
            return False
        return True

    # A ROW-packed FP8 activation defers to the kernel's own PSUM budgeting.
    # The CTE tiling for a *pre-quantized* input is not the tiling the 2D check
    # below models, and the kernel validates its layout at trace time. Measured
    # on device at H=5120, T=256: I=4352 -- which the check below rejects, since
    # ceil(4352/512) = 9 > 8 -- compiles and matches a scale-aware CPU reference
    # to 2.63%, the e4m3 error floor. Falling back here would be strictly worse
    # than deferring: the torch fallback ignores the weight scales entirely.
    if packed_row_input:
        return True

    # CTE: PSUM bank constraint on intermediate dimension
    I = gate_w.shape[1]
    has_bias = gate_b is not None or up_b is not None or down_b is not None
    can_shard_on_i = (
        H >= _MIN_H_FOR_I_SHARDING
        and I >= _MIN_I_FOR_I_SHARDING
        and T <= _MAX_T_FOR_I_SHARDING
        and not has_bias
    )
    effective_i = I // 2 if can_shard_on_i else I
    return math.ceil(effective_i / _SRC_PROJ_INT_DIM_TILE_SIZE) <= _NUM_HW_PSUM_BANKS


def unpack_row_scale(hidden: Tensor) -> tuple[Tensor, Tensor]:
    """Split a ROW-packed ``[T, H+4]`` FP8 activation into ``(codes, scale)``.

    Inverse of the packing ``NF.rmsnorm_quant(ROW)`` performs. ``scale`` is the
    fp32 per-token dequant multiplier read from the trailing 4 bytes, shaped
    ``[T, 1]`` so it broadcasts against ``[T, H]``.
    """
    b = hidden.view(torch.uint8)
    codes = b[..., : -_PACKED_SCALE_BYTES].view(hidden.dtype)
    scale = b[..., -_PACKED_SCALE_BYTES:].contiguous().view(torch.float32)
    return codes, scale


def _row_weight_scale(scale: Tensor | None) -> Tensor | None:
    """Reduce a ``(128, N)`` broadcast weight scale to a ``[N]`` vector.

    nkilib wants the scale pre-broadcast across the 128 partitions
    (mlp_parameters.py:222-234); every row is the same value, so the reference
    only needs the first.
    """
    if scale is None:
        return None
    return scale[0].float() if scale.ndim == 2 else scale.float()


def _dequantize_for_reference(
    hidden: Tensor,
    gate_w: Tensor,
    up_w: Tensor,
    down_w: Tensor,
    quantization_type: QuantizationType,
    gate_w_scale: Tensor | None,
    up_w_scale: Tensor | None,
    down_w_scale: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Reconstruct bf16 operands from quantized ones, kernel scale convention.

    Weights are stored ``[contraction, out]`` with one fp32 multiplier per
    output channel, so the dequant broadcasts along dim 0. A ROW-packed
    activation additionally carries a per-token multiplier in its tail.

    Only the *logical ROW* per-channel convention is reconstructed here. The MX
    modes store weights in a pre-tiled 4-byte-packed swizzle whose layout this
    2D dequant does not describe, so they are passed through untouched rather
    than silently mis-unpacked.
    """
    if quantization_type in (
        QuantizationType.MX,
        QuantizationType.STATIC_MX,
        QuantizationType.ROW_MX,
    ):
        return hidden, gate_w, up_w, down_w

    out_dtype = torch.bfloat16
    if is_packed_row_input(hidden, quantization_type):
        codes, scale = unpack_row_scale(hidden)
        hidden = (codes.float() * scale).to(out_dtype)

    def deq(w: Tensor, s: Tensor | None) -> Tensor:
        s = _row_weight_scale(s)
        if s is None or w.dtype not in _FP8_INPUT_DTYPES:
            return w
        return (w.float() * s).to(out_dtype)

    return hidden, deq(gate_w, gate_w_scale), deq(up_w, up_w_scale), deq(
        down_w, down_w_scale
    )


def _get_activation_fn(act_fn: ActFnType):
    """Get the corresponding torch activation function.

    Args:
        act_fn: Activation function type from nkilib's ActFnType enum.

    Returns:
        A callable torch activation function.

    Raises:
        ValueError: If the activation function type is unsupported.

    Example:
        >>> fn = _get_activation_fn(ActFnType.SiLU)
        >>> fn(torch.tensor([1.0]))
        tensor([0.7311])
    """
    if act_fn == ActFnType.SiLU or act_fn == ActFnType.Swish:
        return torch.nn.functional.silu
    elif act_fn == ActFnType.GELU:
        return torch.nn.functional.gelu
    elif act_fn == ActFnType.GELU_Tanh_Approx:
        return lambda x: torch.nn.functional.gelu(x, approximate="tanh")
    else:
        raise ValueError(f"Unsupported activation function: {act_fn}")


def _torch_rms_norm(x: Tensor, weight: Tensor, eps: float, skip_gamma: bool) -> Tensor:
    """RMSNorm implementation in PyTorch."""
    # x: [T, H], weight: [1, H]
    variance = x.pow(2).mean(dim=-1, keepdim=True)
    x_normed = x * torch.rsqrt(variance + eps)
    if not skip_gamma:
        x_normed = x_normed * weight
    return x_normed


def _torch_layer_norm(
    x: Tensor, weight: Tensor | None, bias: Tensor | None, eps: float
) -> Tensor:
    """LayerNorm implementation in PyTorch."""
    # x: [T, H], weight: [1, H], bias: [1, H] or None
    mean = x.mean(dim=-1, keepdim=True)
    variance = (x - mean).pow(2).mean(dim=-1, keepdim=True)
    x_normed = (x - mean) * torch.rsqrt(variance + eps)
    if weight is not None:
        x_normed = x_normed * weight
    if bias is not None:
        x_normed = x_normed + bias
    return x_normed


def _torch_mlp_impl(
    hidden: Tensor,
    ln_w: Tensor | None,
    gate_w: Tensor,
    up_w: Tensor,
    down_w: Tensor,
    eps: float,
    skip_gate: bool,
    act_fn: ActFnType,
    gate_b: Tensor | None,
    up_b: Tensor | None,
    down_b: Tensor | None,
    norm_b: Tensor | None,
    norm_type: NormType | None,
    fused_add_tensor: Tensor | None = None,
    store_fused_add_result: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """PyTorch implementation of MLP with optional normalization and fused residual add.

    Computation flow:
    0. Optional fused residual add
    1. Optional normalization (RMSNorm or LayerNorm)
    2. Gate projection: x @ gate_w + gate_b (if not skip_gate)
    3. Up projection: x @ up_w + up_b
    4. Activation: act_fn(gate) * up  OR  act_fn(up) if skip_gate
    5. Down projection: result @ down_w + down_b

    Args:
        hidden: Input hidden state tensor with shape [T, H].
        ln_w: Normalization weights (gamma) with shape [1, H].
        gate_w: Gate projection weights with shape [H, I].
        up_w: Up projection weights with shape [H, I].
        down_w: Down projection weights with shape [I, H].
        eps: Epsilon for numerical stability.
        skip_gate: If True, skip gate projection.
        act_fn: Activation function type.
        gate_b: Optional gate projection bias.
        up_b: Optional up projection bias.
        down_b: Optional down projection bias.
        norm_b: Optional normalization bias.
        norm_type: Type of normalization.
        fused_add_tensor: Optional tensor for fused residual add.
        store_fused_add_result: If True, return fused add result as second output.

    Returns:
        Tensor or tuple[Tensor, Tensor]: MLP output, optionally with fused add result.

    Example:
        >>> hidden = torch.randn(32, 256)
        >>> gate_w = torch.randn(256, 512)
        >>> up_w = torch.randn(256, 512)
        >>> down_w = torch.randn(512, 256)
        >>> output = _torch_mlp_impl(hidden, None, gate_w, up_w, down_w, 1e-6,
        ...     False, ActFnType.SiLU, None, None, None, None, NormType.NO_NORM)
        >>> output.shape
        torch.Size([32, 256])
    """

    x = hidden

    # Step 0: Fused residual add
    fused_add_output = None
    if fused_add_tensor is not None:
        x = x + fused_add_tensor
        if store_fused_add_result:
            fused_add_output = x.clone()

    # Step 1: Apply normalization
    if norm_type == NormType.RMS_NORM:
        x = _torch_rms_norm(x, ln_w, eps, skip_gamma=False)
    elif norm_type == NormType.RMS_NORM_SKIP_GAMMA:
        x = _torch_rms_norm(x, ln_w, eps, skip_gamma=True)
    elif norm_type == NormType.LAYER_NORM:
        x = _torch_layer_norm(x, ln_w, norm_b, eps)
    # NormType.NO_NORM: skip normalization

    # Step 2 & 3: Gate and Up projections
    if not skip_gate:
        # Gate projection
        gate = x @ gate_w
        if gate_b is not None:
            gate = gate + gate_b

    # Up projection
    up = x @ up_w
    if up_b is not None:
        up = up + up_b

    # Step 4: Apply activation
    activation_fn = _get_activation_fn(act_fn)

    if skip_gate:
        # When skip_gate is True, apply activation directly to up projection
        activated = activation_fn(up)
    else:
        # Standard GLU-style: act(gate) * up
        activated = activation_fn(gate) * up

    # Step 5: Down projection
    output = activated @ down_w
    if down_b is not None:
        output = output + down_b

    if fused_add_output is not None:
        return output, fused_add_output
    return output
