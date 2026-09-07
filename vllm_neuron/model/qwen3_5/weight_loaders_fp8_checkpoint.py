# SPDX-License-Identifier: Apache-2.0
"""Serving the *official* FP8 Qwen3.5-family checkpoint.

``weight_loaders_fp8`` quantizes a BF16 checkpoint on the loader thread. This
module handles the other direction: a checkpoint that is **already** FP8, in
the format the producer chose rather than the one the Neuron kernels want.

``Qwen/Qwen3.8-27B-FP8`` declares::

    {"quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic",
     "weight_block_size": [128, 128], "modules_to_not_convert": [...]}

so each quantized linear ships ``weight`` as ``float8_e4m3fn`` plus
``weight_scale_inv`` holding one fp32 scale per 128x128 tile. The Neuron
kernels want per-*output-channel* scales (``QuantizationType.ROW``), and
neither granularity converts into the other: a 128x128 tile spans 128 output
channels *and* 128 contraction rows, so one tile scale is not a channel scale
and 128 channel scales are not a tile column.

The route is therefore dequantize-then-requantize, and the order matters:

1. Dequantize the tiles to BF16, in the checkpoint's own ``[out, in]``
   storage orientation.
2. Let the model's **existing** loader do the sharding, QKV fusion,
   transposition and padding. None of that logic is restated here.
3. Requantize the shard this rank actually owns to ROW FP8.

Doing it in that order is what keeps the result correct at TP>1. A rank owns
whole output channels of ``gate``/``up``/``qkv`` and a slice of the
contraction dim of ``down``/``o_proj``; a ROW scale must be the amax over the
shard the rank ends up holding, which is only knowable after sharding.

Blocks are dequantized **on demand**. :class:`_BlockDequantSlice` presents the
weight as a normal ``[out, in]`` BF16 slice and materializes only the
128x128 tiles a given read touches, so a TP=4 rank reading its quarter of
``gate_proj`` never dequantizes the other three quarters. That matters: the
27B's ``gate_proj`` is 5120x17408, which is 356 MiB dequantized to fp32 and
would otherwise be paid 64 times over, per projection.

Note the name: ``weight_scale_inv`` is the *inverse* of a quantization
divisor, i.e. a dequant **multiplier** -- ``w = codes * scale``. The
DeepSeek-V3 lineage this format comes from uses the same convention, and
:func:`dequantize_fp8_blocks` asserts the shape rather than trusting it,
because a transposed scale grid is the one error here that produces
plausible-looking output instead of an exception.
"""

import math

import torch

from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader

from .weight_loaders_fp8 import FP8_DTYPE, broadcast_row_scale, row_scale

#: Tile size for ``weight_block_size: [128, 128]``. Not configurable here: the
#: caller passes the block shape it read from the checkpoint, and anything
#: other than a square 128 tile is rejected rather than guessed at.
FP8_BLOCK = 128

#: Dtype the dequantized weight is presented as. BF16 rather than fp32 because
#: that is what the model's existing loaders and the requantizer expect, and
#: the values came from 8 bits -- fp32 would carry no more information and
#: double the peak footprint of every block read.
_DEQUANT_DTYPE = torch.bfloat16


def dequantize_fp8_blocks(
    codes: torch.Tensor,
    scale: torch.Tensor,
    block: int = FP8_BLOCK,
) -> torch.Tensor:
    """``float8_e4m3fn [R, C]`` + one scale per ``block x block`` tile -> BF16.

    ``scale`` is a dequant multiplier (``weight_scale_inv``), so this
    multiplies. Shapes are checked, not assumed: a scale grid that is
    transposed or off by one tile still broadcasts arithmetically under a
    naive implementation and yields weights that look like weights.

    Raises:
        ValueError: if ``codes`` is not 2-D, if the scale grid does not have
            exactly one entry per tile, or if any scale is non-finite. A NaN
            or inf scale would otherwise propagate silently into the requantized
            amax and take a whole output channel with it.
    """
    if codes.ndim != 2:
        raise ValueError(f"expected a 2-D fp8 weight, got {tuple(codes.shape)}")
    rows, cols = codes.shape
    expected = (
        (rows + block - 1) // block,
        (cols + block - 1) // block,
    )
    if tuple(scale.shape) != expected:
        raise ValueError(
            f"fp8 block scale has shape {tuple(scale.shape)} but weight "
            f"{tuple(codes.shape)} needs {expected} (one scale per "
            f"{block}x{block} tile). A transposed scale grid is the likely "
            "cause, and it would otherwise produce plausible-looking weights."
        )
    scale = scale.float()
    if not torch.isfinite(scale).all():
        raise ValueError(
            "fp8 block scale contains non-finite values; refusing to "
            "dequantize. One inf or NaN scale silently destroys every output "
            "channel in its tile once the shard's amax is taken."
        )
    # repeat_interleave rather than an expand/reshape: the last tile in each
    # dimension is partial whenever the dim is not a multiple of the block, and
    # a reshape-based expansion silently requires exact divisibility.
    full = scale.repeat_interleave(block, dim=0).repeat_interleave(block, dim=1)
    return (codes.float() * full[:rows, :cols]).to(_DEQUANT_DTYPE)


def _as_slice(index, extent: int) -> tuple[slice, bool]:
    """Normalize one dimension of a ``__getitem__`` index to a slice.

    Returns ``(slice, squeeze)`` where ``squeeze`` marks an integer index, so
    the caller can drop that dimension exactly as a real tensor read would.
    """
    if isinstance(index, slice):
        start, stop, step = index.indices(extent)
        if step != 1:
            raise NotImplementedError(
                "block-dequantizing checkpoint reads support contiguous "
                f"slices only, got a step of {step}"
            )
        return slice(start, stop), False
    if isinstance(index, int):
        pos = index + extent if index < 0 else index
        if not 0 <= pos < extent:
            raise IndexError(f"index {index} out of range for extent {extent}")
        return slice(pos, pos + 1), True
    raise TypeError(
        f"unsupported index type {type(index).__name__} for a "
        "block-dequantizing checkpoint read"
    )


class _BlockDequantSlice:
    """A ``PySafeSlice``-alike presenting FP8 tiles as a BF16 ``[out, in]`` slice.

    Wraps the checkpoint's ``weight`` and ``weight_scale_inv`` slices and
    dequantizes lazily: a read expands to the 128x128 tile boundaries that
    cover it, dequantizes just those tiles, and returns the requested window.
    This is what lets the model's existing sharding loaders run unmodified
    over an FP8 checkpoint while still only touching the blocks they need.
    """

    def __init__(self, weight, scale, block: int = FP8_BLOCK):
        self._weight = weight
        self._scale = scale
        self._block = block

    def get_shape(self):
        return list(self._weight.get_shape())

    @property
    def shape(self):
        return tuple(self.get_shape())

    def __getitem__(self, index) -> torch.Tensor:
        rows, cols = self.get_shape()
        if not isinstance(index, tuple):
            index = (index,)
        if len(index) > 2:
            raise IndexError(
                f"expected at most 2 indices for a 2-D weight, got {len(index)}"
            )
        row_idx, squeeze_row = _as_slice(
            index[0] if len(index) > 0 else slice(None), rows
        )
        col_idx, squeeze_col = _as_slice(
            index[1] if len(index) > 1 else slice(None), cols
        )

        b = self._block
        r0 = (row_idx.start // b) * b
        r1 = min(rows, math.ceil(row_idx.stop / b) * b)
        c0 = (col_idx.start // b) * b
        c1 = min(cols, math.ceil(col_idx.stop / b) * b)
        if r0 >= r1 or c0 >= c1:
            # An empty read (a rank owning nothing) must stay empty rather
            # than becoming a whole-tile read.
            return torch.empty(
                (row_idx.stop - row_idx.start, col_idx.stop - col_idx.start),
                dtype=_DEQUANT_DTYPE,
            )

        codes = self._weight[r0:r1, c0:c1]
        scale = self._scale[r0 // b : math.ceil(r1 / b), c0 // b : math.ceil(c1 / b)]
        block = dequantize_fp8_blocks(codes, scale, b)

        out = block[
            row_idx.start - r0 : row_idx.stop - r0,
            col_idx.start - c0 : col_idx.stop - c0,
        ]
        if squeeze_col:
            out = out.squeeze(1)
        if squeeze_row:
            out = out.squeeze(0)
        return out


def _split_weight_and_scale_slices(slices):
    """Split the flat ``slices`` list into ``[(weight, scale), ...]`` pairs.

    The mapping for a quantized parameter lists its checkpoint keys as
    ``weight, scale`` per source tensor -- one pair for a plain projection,
    three for a fused QKV. Interleaved rather than grouped
    (``w, s, w, s, w, s`` and not ``w, w, w, s, s, s``) so the pairing is
    local: a fused mapping that grows or shrinks a source cannot silently
    re-pair the others.
    """
    if len(slices) % 2 != 0:
        raise ValueError(
            f"expected weight/scale pairs, got {len(slices)} slices. A "
            "quantized parameter's mapping must list one weight_scale_inv "
            "key after each weight key."
        )
    return [(slices[i], slices[i + 1]) for i in range(0, len(slices), 2)]


def with_block_dequantized_slices(
    loader: SafetensorsWeightLoader,
    block: int = FP8_BLOCK,
) -> SafetensorsWeightLoader:
    """Wrap *any* loader so its slices arrive already block-dequantized to BF16.

    This is the whole adaptation, and it composes rather than replaces. A
    parameter's existing loader -- whatever it does: shard, fuse QKV,
    transpose, pad, requantize to ROW FP8 -- keeps doing exactly that; it just
    reads from a BF16 view of the FP8 tiles instead of from raw bf16 slices.

    Which means the two cases the model actually has both fall out for free,
    with no per-module knowledge here:

    * a parameter whose loader already ends in a ROW requantization (the FP8
      MLP and attention projections) becomes
      dequantize-tiles -> shard -> requantize-shard, which is the order TP>1
      correctness requires;
    * a parameter with a plain sharding loader (GatedDeltaNet's projections,
      which this checkpoint also quantizes) becomes
      dequantize-tiles -> shard, landing in BF16 -- correct for a module with
      no kernel quantization path, and the alternative to the original bug,
      where the scales are dropped and the codes cast to bf16 as magnitudes.
    """
    inner = loader.transform or (lambda slices, rank: slices[0][:])

    def transform(slices, rank):
        pairs = _split_weight_and_scale_slices(slices)
        return inner([_BlockDequantSlice(w, s, block) for w, s in pairs], rank)

    return SafetensorsWeightLoader(transform=transform)


def block_fp8_weight_loader(
    base: SafetensorsWeightLoader,
    block: int = FP8_BLOCK,
) -> SafetensorsWeightLoader:
    """Read block-scaled FP8, shard it with ``base``, requantize to ROW FP8."""
    from .weight_loaders_fp8 import fp8_weight_loader

    return with_block_dequantized_slices(fp8_weight_loader(base), block)


def block_fp8_scale_loader(
    base: SafetensorsWeightLoader,
    block: int = FP8_BLOCK,
) -> SafetensorsWeightLoader:
    """The matching ``(128, out)`` ROW scale for :func:`block_fp8_weight_loader`.

    Recomputes from the same checkpoint slices, for the reason given in
    ``weight_loaders_fp8.fp8_scale_loader``: the two parameters are loaded by
    independent threads, and threading a cache between them would put
    cross-parameter state in the one concurrent part of the loader. Only the
    blocks this rank's shard covers are dequantized either way.
    """
    from .weight_loaders_fp8 import fp8_scale_loader

    return with_block_dequantized_slices(fp8_scale_loader(base), block)


def bf16_from_block_fp8_loader(
    base: SafetensorsWeightLoader,
    block: int = FP8_BLOCK,
) -> SafetensorsWeightLoader:
    """Dequantize to BF16 and stop -- for modules that stay unquantized."""
    return with_block_dequantized_slices(base, block)


#: Suffix the producer gives a block-scale tensor.
SCALE_INV_SUFFIX = ".weight_scale_inv"

#: Checkpoint-key suffixes ``Qwen/Qwen3.8-27B-FP8`` actually quantizes, in the
#: text decoder. Held explicitly rather than derived from
#: ``modules_to_not_convert``, whose entries are module paths that do not all
#: substring-match the parameter keys we look up (``model.embed_tokens`` never
#: matches ``model.language_model.embed_tokens.weight``, for one). The set is
#: asserted against the real checkpoint by
#: ``tools/qwen3_5/run_fp8_checkpoint_gate.py``, which is what keeps it honest:
#: a key quantized in the checkpoint but missing here would have its scale
#: discarded and its codes cast to bf16, the exact failure this module exists
#: to prevent.
#:
#: Note ``linear_attn.*``: GatedDeltaNet's three big projections *are*
#: quantized in this release, though the BF16 bring-up recorded GDN as
#: unquantized throughout. ``in_proj_a``, ``in_proj_b``, ``in_proj_ba``,
#: ``conv1d``, ``dt_bias``, ``A_log`` and every norm are genuinely not.
FP8_QUANTIZED_SUFFIXES = (
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "linear_attn.in_proj_qkv.weight",
    "linear_attn.in_proj_z.weight",
    "linear_attn.out_proj.weight",
)


def is_block_quantized_key(checkpoint_key: str) -> bool:
    """Whether the official FP8 release stores this key as block-scaled FP8."""
    return checkpoint_key.endswith(FP8_QUANTIZED_SUFFIXES)


def scale_key_for(checkpoint_key: str) -> str:
    """``...q_proj.weight`` -> ``...q_proj.weight_scale_inv``."""
    if not checkpoint_key.endswith(".weight"):
        raise ValueError(
            f"expected a key ending in '.weight', got {checkpoint_key!r}"
        )
    return checkpoint_key[: -len(".weight")] + SCALE_INV_SUFFIX


def interleave_scale_keys(keys: str | list[str]) -> str | list[str]:
    """Follow each quantized key with its ``weight_scale_inv`` key.

    A single unquantized key is returned unchanged, so the BF16 mappings pass
    through untouched. A fused mapping (QKV) becomes
    ``[q, q_scale, k, k_scale, v, v_scale]`` -- interleaved so
    :func:`_split_weight_and_scale_slices` pairs them locally, and a source
    added to or removed from the fusion cannot silently re-pair the rest.

    A fusion that mixes quantized and unquantized sources is rejected: the
    positional pairing has no way to express it, and Qwen3.5 has no such
    fusion, so encountering one means the format changed.
    """
    if isinstance(keys, str):
        if not is_block_quantized_key(keys):
            return keys
        return [keys, scale_key_for(keys)]

    quantized = [is_block_quantized_key(k) for k in keys]
    if not any(quantized):
        return list(keys)
    if not all(quantized):
        raise ValueError(
            "a fused mapping mixes block-quantized and unquantized sources "
            f"({[k for k, q in zip(keys, quantized) if not q]}); the "
            "weight/scale pairing cannot express that. The checkpoint format "
            "has changed and this needs revisiting rather than guessing."
        )
    out = []
    for k in keys:
        out += [k, scale_key_for(k)]
    return out


def block_fp8_mappings(mappings: dict) -> dict:
    """Rewrite BF16 checkpoint mappings to also read every block-scale tensor.

    Returns a new dict; the input is not mutated, so the BF16 path stays
    provably untouched.
    """
    return {name: interleave_scale_keys(keys) for name, keys in mappings.items()}


def mapping_reads_block_scales(keys: str | list[str]) -> bool:
    """Whether a (rewritten) mapping value now includes scale keys."""
    if isinstance(keys, str):
        return False
    return any(k.endswith(SCALE_INV_SUFFIX) for k in keys)


def adapt_for_block_fp8_checkpoint(
    model,
    mappings: dict,
    block: int = FP8_BLOCK,
) -> dict:
    """Point ``model``'s loaders at a block-scaled FP8 checkpoint.

    One pass, no per-module knowledge: every parameter whose mapping gained
    scale keys has its *existing* loader wrapped so the slices arrive
    dequantized. Whatever that loader already did -- shard, fuse, transpose,
    pad, requantize to ROW -- keeps happening, in the same order, which is
    what makes this correct for the FP8 projections and for the BF16 modules
    the checkpoint also quantizes (GatedDeltaNet) at the same time.

    Returns the rewritten mappings. The caller's dict is not mutated.
    """
    from vllm_neuron.utils.weight_loader import get_weight_loader, set_weight_loader

    rewritten = block_fp8_mappings(mappings)
    for name, param in model.named_parameters():
        keys = rewritten.get(name)
        if keys is None or not mapping_reads_block_scales(keys):
            continue
        set_weight_loader(
            param, with_block_dequantized_slices(get_weight_loader(param), block)
        )
    return rewritten


def _row_clamp() -> float:
    """Trn2's 240 / Trn3's 448, resolved at call time.

    Read through a function so a test can monkeypatch the platform without
    this module having captured the value at import.
    """
    from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX

    return FP8_CLAMP_MAX
