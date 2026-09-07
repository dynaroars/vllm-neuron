# SPDX-License-Identifier: Apache-2.0
"""Reading the official block-scaled FP8 checkpoint.

The checkpoint stores one fp32 scale per 128x128 tile; the kernels want one
per output channel. Those granularities do not convert into each other, so the
loader dequantizes, lets the model's existing loader shard, and requantizes
the shard. These tests pin the parts of that which fail *quietly*:

* a tile scale grid read transposed or off by one still broadcasts
  arithmetically and yields weights that look like weights;
* a ROW scale computed before sharding instead of after is wrong at TP>1, but
  only by a factor -- the output stays finite and plausible;
* an excluded module read raw casts FP8 bytes to bf16 as if they were
  magnitudes, which is the exact failure this module exists to prevent.

No device and no checkpoint on disk: a stub slice stands in for
``PySafeSlice``, which is all the loader contract needs.
"""

import math

import pytest
import torch

from vllm_neuron.model.qwen3_5.weight_loaders_fp8 import FP8_DTYPE
from vllm_neuron.model.qwen3_5.weight_loaders_fp8_checkpoint import (
    FP8_BLOCK,
    _BlockDequantSlice,
    bf16_from_block_fp8_loader,
    block_fp8_scale_loader,
    block_fp8_weight_loader,
    dequantize_fp8_blocks,
)
from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader

_PMAX = 128


class _StubSlice:
    """The bit of ``PySafeSlice`` the loaders use: ``get_shape`` and ``[...]``."""

    def __init__(self, tensor: torch.Tensor):
        self._t = tensor
        self.reads = []

    def get_shape(self):
        return list(self._t.shape)

    def __getitem__(self, index):
        self.reads.append(index)
        return self._t[index]


def _block_quantize(w: torch.Tensor, block: int = FP8_BLOCK):
    """bf16 ``[R, C]`` -> (fp8 codes, per-tile dequant multiplier grid)."""
    rows, cols = w.shape
    nr, nc = math.ceil(rows / block), math.ceil(cols / block)
    scale = torch.empty(nr, nc, dtype=torch.float32)
    codes = torch.empty(rows, cols, dtype=torch.float32)
    for i in range(nr):
        for j in range(nc):
            tile = w[i * block : (i + 1) * block, j * block : (j + 1) * block].float()
            s = (tile.abs().amax() / 240.0).clamp_min(1e-12)
            scale[i, j] = s
            codes[i * block : (i + 1) * block, j * block : (j + 1) * block] = (
                tile / s
            ).clamp(-240.0, 240.0)
    return codes.to(FP8_DTYPE), scale


def _pair(w: torch.Tensor):
    codes, scale = _block_quantize(w)
    return _StubSlice(codes), _StubSlice(scale)


class TestBlockDequantization:
    def test_round_trip_recovers_the_weight(self):
        torch.manual_seed(0)
        w = torch.randn(256, 384, dtype=torch.bfloat16) * 0.02
        codes, scale = _block_quantize(w)
        got = dequantize_fp8_blocks(codes, scale)
        rel = ((got.float() - w.float()).norm() / w.float().norm()).item()
        assert rel < 0.05, f"{rel:.2%}"

    def test_a_partial_final_tile_is_handled(self):
        """5120 and 17408 are multiples of 128, but a vocab or head dim need
        not be, and a reshape-based scale expansion requires exact divisibility."""
        torch.manual_seed(0)
        w = torch.randn(200, 300, dtype=torch.bfloat16) * 0.02
        codes, scale = _block_quantize(w)
        assert scale.shape == (2, 3)
        got = dequantize_fp8_blocks(codes, scale)
        assert got.shape == (200, 300)
        rel = ((got.float() - w.float()).norm() / w.float().norm()).item()
        assert rel < 0.05

    def test_per_tile_scales_are_applied_to_their_own_tile(self):
        """The failure a norm-based check misses: right values, wrong places."""
        codes = torch.ones(256, 256, dtype=torch.float32).to(FP8_DTYPE)
        scale = torch.tensor(
            [[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32
        )
        got = dequantize_fp8_blocks(codes, scale).float()
        assert got[0, 0] == 1.0
        assert got[0, 200] == 2.0
        assert got[200, 0] == 3.0
        assert got[200, 200] == 4.0

    def test_a_transposed_scale_grid_is_rejected(self):
        codes = torch.ones(256, 384, dtype=torch.float32).to(FP8_DTYPE)
        scale = torch.ones(3, 2, dtype=torch.float32)  # should be (2, 3)
        with pytest.raises(ValueError, match="transposed"):
            dequantize_fp8_blocks(codes, scale)

    def test_a_missing_tile_is_rejected(self):
        codes = torch.ones(256, 384, dtype=torch.float32).to(FP8_DTYPE)
        with pytest.raises(ValueError, match="one scale per"):
            dequantize_fp8_blocks(codes, torch.ones(2, 2, dtype=torch.float32))

    @pytest.mark.parametrize("bad", [float("nan"), float("inf")])
    def test_a_non_finite_scale_is_rejected(self, bad):
        """One inf scale takes out every output channel in its tile once the
        shard amax is taken, so it must not reach the requantizer."""
        codes = torch.ones(128, 128, dtype=torch.float32).to(FP8_DTYPE)
        scale = torch.tensor([[bad]], dtype=torch.float32)
        with pytest.raises(ValueError, match="non-finite"):
            dequantize_fp8_blocks(codes, scale)

    def test_a_1d_weight_is_rejected(self):
        with pytest.raises(ValueError, match="2-D"):
            dequantize_fp8_blocks(
                torch.ones(128, dtype=torch.float32).to(FP8_DTYPE),
                torch.ones(1, 1),
            )


class TestLazyBlockReads:
    def test_a_full_read_matches_a_full_dequantization(self):
        torch.manual_seed(0)
        w = torch.randn(256, 256, dtype=torch.bfloat16) * 0.02
        ws, ss = _pair(w)
        got = _BlockDequantSlice(ws, ss)[:]
        codes, scale = _block_quantize(w)
        assert torch.equal(got, dequantize_fp8_blocks(codes, scale))

    def test_a_shard_read_matches_the_same_window_of_a_full_dequant(self):
        torch.manual_seed(0)
        w = torch.randn(512, 256, dtype=torch.bfloat16) * 0.02
        ws, ss = _pair(w)
        codes, scale = _block_quantize(w)
        full = dequantize_fp8_blocks(codes, scale)
        assert torch.equal(_BlockDequantSlice(ws, ss)[128:384, :], full[128:384, :])
        assert torch.equal(_BlockDequantSlice(ws, ss)[:, 64:192], full[:, 64:192])

    def test_a_read_inside_one_tile_touches_only_that_tile(self):
        """The point of the adapter: a TP=4 rank must not dequantize the other
        three quarters of a 356 MiB projection."""
        torch.manual_seed(0)
        w = torch.randn(512, 512, dtype=torch.bfloat16) * 0.02
        ws, ss = _pair(w)
        _BlockDequantSlice(ws, ss)[0:64, 0:64]
        assert ws.reads == [(slice(0, 128), slice(0, 128))]
        assert ss.reads == [(slice(0, 1), slice(0, 1))]

    def test_an_unaligned_read_expands_to_tile_bounds_and_trims_back(self):
        torch.manual_seed(0)
        w = torch.randn(384, 384, dtype=torch.bfloat16) * 0.02
        ws, ss = _pair(w)
        got = _BlockDequantSlice(ws, ss)[100:300, 100:300]
        codes, scale = _block_quantize(w)
        assert got.shape == (200, 200)
        assert torch.equal(got, dequantize_fp8_blocks(codes, scale)[100:300, 100:300])
        # It had to read tiles 0..2 in each dim to cover [100, 300).
        assert ss.reads == [(slice(0, 3), slice(0, 3))]

    def test_an_integer_index_drops_its_dimension(self):
        torch.manual_seed(0)
        w = torch.randn(256, 256, dtype=torch.bfloat16) * 0.02
        ws, ss = _pair(w)
        assert _BlockDequantSlice(ws, ss)[5].shape == (256,)
        assert _BlockDequantSlice(ws, ss)[:, 5].shape == (256,)
        assert _BlockDequantSlice(ws, ss)[5, 7].shape == ()

    def test_shape_is_the_weights_shape_not_the_scale_grids(self):
        ws, ss = _pair(torch.randn(256, 384, dtype=torch.bfloat16))
        s = _BlockDequantSlice(ws, ss)
        assert s.get_shape() == [256, 384]
        assert s.shape == (256, 384)

    def test_a_strided_read_is_refused_rather_than_silently_wrong(self):
        ws, ss = _pair(torch.randn(256, 256, dtype=torch.bfloat16))
        with pytest.raises(NotImplementedError, match="contiguous"):
            _BlockDequantSlice(ws, ss)[::2]

    def test_a_three_index_read_is_refused(self):
        ws, ss = _pair(torch.randn(256, 256, dtype=torch.bfloat16))
        with pytest.raises(IndexError, match="at most 2"):
            _BlockDequantSlice(ws, ss)[0:1, 0:1, 0:1]


def _shard_dim0(shard_size):
    """A stand-in for the model's real column-parallel sharding loader."""
    return SafetensorsWeightLoader(
        transform=lambda slices, rank: slices[0][
            rank * shard_size : (rank + 1) * shard_size, :
        ]
    )


class TestRequantizationAfterSharding:
    def test_the_row_scale_is_the_amax_of_the_owned_shard(self):
        """Computed before sharding it would be the whole tensor's amax --
        finite, plausible, and wrong by a factor on every rank but one."""
        torch.manual_seed(0)
        w = torch.randn(512, 256, dtype=torch.bfloat16) * 0.02
        # Give rank 1 a much larger range than rank 0.
        w[128:256] *= 40.0
        ws, ss = _pair(w)

        base = _shard_dim0(128)
        codes, scale = _block_quantize(w)
        full = dequantize_fp8_blocks(codes, scale)

        for rank in (0, 1):
            got = block_fp8_scale_loader(base).transform([ws, ss], rank)
            want = (
                full[rank * 128 : (rank + 1) * 128].float().abs().amax(dim=0) / 240.0
            ).clamp_min(1e-12)
            assert torch.allclose(got[0], want, rtol=1e-5), rank
        # ...and the two ranks really do disagree, or the test proves nothing.
        s0 = block_fp8_scale_loader(base).transform([ws, ss], 0)
        s1 = block_fp8_scale_loader(base).transform([ws, ss], 1)
        assert not torch.allclose(s0[0], s1[0])

    def test_the_weight_lands_as_fp8_and_reconstructs(self):
        torch.manual_seed(0)
        w = torch.randn(256, 128, dtype=torch.bfloat16) * 0.02
        ws, ss = _pair(w)
        base = _shard_dim0(128)

        codes = block_fp8_weight_loader(base).transform([ws, ss], 0)
        scale = block_fp8_scale_loader(base).transform([ws, ss], 0)
        assert codes.dtype is FP8_DTYPE
        assert scale.shape == (_PMAX, 128)

        recon = codes.float() * scale[0]
        cq, cs = _block_quantize(w)
        want = dequantize_fp8_blocks(cq, cs)[0:128].float()
        rel = ((recon - want).norm() / want.norm()).item()
        assert rel < 0.05, f"{rel:.2%}"

    def test_nothing_exceeds_the_platform_clamp(self):
        """A code above 240 is an inf on Trn2, not a large number."""
        torch.manual_seed(0)
        w = torch.randn(256, 128, dtype=torch.bfloat16) * 5.0
        ws, ss = _pair(w)
        codes = block_fp8_weight_loader(_shard_dim0(256)).transform([ws, ss], 0)
        assert codes.float().abs().max() <= 240.0
        assert torch.isfinite(codes.float()).all()

    def test_the_scale_is_broadcast_across_the_partition_dim(self):
        ws, ss = _pair(torch.randn(128, 64, dtype=torch.bfloat16) * 0.02)
        scale = block_fp8_scale_loader(_shard_dim0(128)).transform([ws, ss], 0)
        assert scale.shape == (_PMAX, 64)
        assert scale.dtype is torch.float32
        assert torch.equal(scale[0], scale[127])


class TestFusedMappings:
    def test_weight_and_scale_keys_pair_up_positionally(self):
        """Three sources fuse into one parameter, so six slices arrive. Pairing
        them wrongly mixes one projection's codes with another's scales."""
        torch.manual_seed(0)
        parts = [torch.randn(64, 128, dtype=torch.bfloat16) * (i + 1) for i in range(3)]
        slices = []
        for p in parts:
            w, s = _pair(p)
            slices += [w, s]

        fuse = SafetensorsWeightLoader(
            transform=lambda sl, rank: torch.cat([s[:] for s in sl], dim=0)
        )
        got = bf16_from_block_fp8_loader(fuse).transform(slices, 0)
        assert got.shape == (192, 128)
        for i, p in enumerate(parts):
            block = got[i * 64 : (i + 1) * 64].float()
            rel = ((block - p.float()).norm() / p.float().norm()).item()
            assert rel < 0.05, f"source {i}: {rel:.2%}"

    def test_an_odd_number_of_slices_is_rejected(self):
        """A mapping that lists a weight without its scale must not be read as
        if the next weight were a scale grid."""
        ws, ss = _pair(torch.randn(128, 128, dtype=torch.bfloat16))
        with pytest.raises(ValueError, match="weight/scale pairs"):
            block_fp8_weight_loader(_shard_dim0(128)).transform([ws, ss, ws], 0)


class TestExcludedModules:
    def test_an_excluded_module_is_dequantized_not_requantized(self):
        """GDN, embeddings and the LM head have no kernel quant path. Reading
        them raw is the original bug: FP8 bytes cast to bf16 as magnitudes."""
        torch.manual_seed(0)
        w = torch.randn(256, 128, dtype=torch.bfloat16) * 0.02
        ws, ss = _pair(w)
        got = bf16_from_block_fp8_loader(_shard_dim0(256)).transform([ws, ss], 0)
        assert got.dtype is torch.bfloat16
        rel = ((got.float() - w.float()).norm() / w.float().norm()).item()
        assert rel < 0.05, f"{rel:.2%}"

    def test_reading_the_codes_raw_would_have_been_visibly_wrong(self):
        """Guards the guard: confirms the failure mode is detectable at all."""
        torch.manual_seed(0)
        w = torch.randn(256, 128, dtype=torch.bfloat16) * 0.02
        codes, _ = _block_quantize(w)
        raw = codes[0:256].to(torch.bfloat16).float()
        rel = ((raw - w.float()).norm() / w.float().norm()).item()
        assert rel > 1.0, (
            "casting raw FP8 codes to bf16 should be wildly wrong; if it is "
            "not, the exclusion test above cannot detect the real bug"
        )
