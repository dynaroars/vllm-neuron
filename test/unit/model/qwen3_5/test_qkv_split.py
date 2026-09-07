# SPDX-License-Identifier: Apache-2.0
"""Chunking the QKV projection when its output is too wide for the kernel.

The 27B at TP=4 has a fused QKV width of 3584 and the Trn2 kernel cannot run
it -- 229380 bytes of per-partition SBUF wanted against 212984 available, in
BF16 *and* FP8, at every prefill bucket size, with no SBUF knob that lifts it.

The obvious fix is the wrong one, and that is the point of this file. Splitting
at ``q_gate_size`` -- the seam between the q+gate block and the KV blocks --
puts the large half at 3072, and FP8 ROW at width 3072 **compiles cleanly and
returns numbers that are 122% off**. It was chosen from compile results, and
it produced a server that started, generated deterministically at a plausible
latency, and emitted ``' 999999...'``.

So the width matters, not the seam. The output is chunked into pieces inside
the numerically verified region (3584 -> 1792 + 1792), and these tests pin
both halves of that: chunks tile the width exactly, none of them lands on a
width known to be silently wrong, and chunking is value-for-value identical to
a single call.

CPU only -- ``NF.qkv_proj`` falls back to torch here, which is the right level
for equivalence and dispatch. The width table itself is a device fact,
measured by ``tools/qwen3_5/run_fp8_qkv_numeric_gate.py`` (numerics) and
``run_fp8_qkv_sbuf_probe.py`` (the SBUF ceiling).
"""

import sys

import pytest
import torch

from vllm_neuron.model.qwen3_5.config import Qwen3_5TextConfig
from vllm_neuron.model.qwen3_5.model import (
    _MAX_FUSED_QKV_WIDTH,
    Qwen3_5Attention,
    _qkv_chunks,
)
from vllm_neuron.model.qwen3_5.parallel import resolve_sharding


def _config(**kw):
    base = dict(
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        vocab_size=128,
        layer_types=[
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ],
        linear_num_key_heads=2,
        linear_num_value_heads=2,
    )
    base.update(kw)
    return Qwen3_5TextConfig(**base)


def _attention(config, tp=1):
    return Qwen3_5Attention(config, resolve_sharding(config, tp), layer_idx=3)


#: The largest QKV width measured numerically correct for FP8 ROW on device.
#: 2944 raises; 3072 compiles and is 122% wrong; 3584 exceeds SBUF.
_LAST_VERIFIED_WIDTH = 2816

#: Width that compiles cleanly and returns wrong numbers. Never chunk to this.
_SILENTLY_WRONG_WIDTH = 3072


class TestTheLimitItself:
    def test_the_cap_stays_inside_the_verified_region(self):
        """The constant is a measurement, so pin both sides of it.

        Too low and TP=8's 2048 starts splitting for no reason; too high and
        a chunk lands on 3072, which compiles and is 122% wrong. An earlier
        revision of this file asserted ``3072 <= cap``, which is exactly the
        mistake -- it was written from *compile* results.
        """
        assert 2048 <= _MAX_FUSED_QKV_WIDTH <= _LAST_VERIFIED_WIDTH

    def test_no_chunk_ever_lands_on_the_silently_wrong_width(self):
        """The failure that motivated all of this, guarded directly."""
        for width in (2048, 2560, 3072, 3584, 4096, 5120, 7168, 14336):
            for lo, hi in _qkv_chunks(width):
                assert hi - lo != _SILENTLY_WRONG_WIDTH, width

    def test_chunks_stay_within_the_verified_region_and_tile_the_width(self):
        for width in (512, 1536, 2048, 2560, 3584, 7168, 14336):
            chunks = _qkv_chunks(width)
            assert chunks[0][0] == 0 and chunks[-1][1] == width, width
            for (_, prev_hi), (lo, _) in zip(chunks, chunks[1:]):
                assert prev_hi == lo, f"{width}: gap or overlap"
            for lo, hi in chunks:
                assert hi - lo <= _MAX_FUSED_QKV_WIDTH, width

    def test_the_real_27b_widths_land_on_the_expected_side(self):
        """TP=4 must chunk, TP=8 must not."""
        # q_gate = q_heads_per_rank * 2 * head_dim, kv = kv_heads * head_dim.
        tp4 = 6 * 2 * 256 + 2 * (1 * 256)
        tp8 = 3 * 2 * 256 + 2 * (1 * 256)
        assert tp4 == 3584 and tp8 == 2048
        assert _qkv_chunks(tp8) == [(0, 2048)]
        # ...and TP=4 becomes two equal halves, both verified on device.
        assert _qkv_chunks(tp4) == [(0, 1792), (1792, 3584)]

    def test_chunking_does_not_split_at_the_q_gate_seam(self):
        """The obvious seam is the wrong one: q_gate_size is 3072 at TP=4."""
        assert (0, 3072) not in _qkv_chunks(3584)


class TestEquivalence:
    """A split call must equal the fused one, value for value."""

    @staticmethod
    def _fused_reference(attn, x, w):
        return (x.float() @ w.float()).to(x.dtype)

    def test_a_split_matches_a_single_call_exactly(self, monkeypatch):
        torch.manual_seed(0)
        config = _config()
        attn = _attention(config)
        H = config.hidden_size
        width = attn.qkv_proj_weight.shape[1]

        x = torch.randn(8, H, dtype=torch.bfloat16)
        w = (torch.randn(H, width, dtype=torch.float32) * 0.02).to(torch.bfloat16)
        with torch.no_grad():
            attn.qkv_proj_weight.copy_(w)

        fused = attn._qkv_projection(x, attn.qkv_proj_weight)
        # Force the split path on the same weights.
        monkeypatch.setattr(
            "vllm_neuron.model.qwen3_5.model._MAX_FUSED_QKV_WIDTH", 1
        )
        split = attn._qkv_projection(x, attn.qkv_proj_weight)

        assert split.shape == fused.shape
        assert torch.equal(split, fused), "the split changed the values"

    def test_the_split_preserves_the_q_gate_kv_boundaries(self, monkeypatch):
        """``_project`` slices at q_gate_size and q_gate_size + kv_size, so a
        concatenation in the wrong order would silently reinterpret q as k."""
        torch.manual_seed(0)
        config = _config()
        attn = _attention(config)
        H = config.hidden_size
        width = attn.qkv_proj_weight.shape[1]

        # A weight whose columns are distinguishable by index: column j is a
        # one-hot on row j % H, so output column j reveals which column it is.
        w = torch.zeros(H, width, dtype=torch.bfloat16)
        for j in range(width):
            w[j % H, j] = 1.0
        with torch.no_grad():
            attn.qkv_proj_weight.copy_(w)
        x = torch.arange(H, dtype=torch.bfloat16).reshape(1, H)

        fused = attn._qkv_projection(x, attn.qkv_proj_weight)
        monkeypatch.setattr(
            "vllm_neuron.model.qwen3_5.model._MAX_FUSED_QKV_WIDTH", 1
        )
        split = attn._qkv_projection(x, attn.qkv_proj_weight)
        assert torch.equal(split, fused)
        # And the boundary the caller uses is where it thinks it is.
        assert attn.q_gate_size + 2 * attn.kv_size == width


class TestDispatch:
    def test_a_narrow_fused_width_stays_one_call(self, monkeypatch):
        config = _config()
        attn = _attention(config)
        calls = []
        import vllm_neuron.functional as NF

        real = NF.qkv_proj

        def counting(**kw):
            calls.append(kw["qkv_weights"].shape[1])
            return real(**kw)

        monkeypatch.setattr(
            sys.modules["vllm_neuron.model.qwen3_5.model"].NF, "qkv_proj", counting
        )
        x = torch.randn(4, config.hidden_size, dtype=torch.bfloat16)
        attn._qkv_projection(x, attn.qkv_proj_weight)
        assert len(calls) == 1, f"expected one fused call, got widths {calls}"

    def test_a_wide_fused_width_becomes_several_calls(self, monkeypatch):
        config = _config()
        attn = _attention(config)
        calls = []
        import vllm_neuron.functional as NF

        real = NF.qkv_proj

        def counting(**kw):
            calls.append(kw["qkv_weights"].shape[1])
            return real(**kw)

        monkeypatch.setattr(
            "vllm_neuron.model.qwen3_5.model._MAX_FUSED_QKV_WIDTH", 1
        )
        monkeypatch.setattr(
            sys.modules["vllm_neuron.model.qwen3_5.model"].NF, "qkv_proj", counting
        )
        x = torch.randn(4, config.hidden_size, dtype=torch.bfloat16)
        attn._qkv_projection(x, attn.qkv_proj_weight)
        width = attn.qkv_proj_weight.shape[1]
        assert len(calls) > 1, calls
        assert sum(calls) == width, calls
        assert calls == [hi - lo for lo, hi in _qkv_chunks(width)], calls


class TestFP8ScaleSplitting:
    def test_a_row_scale_is_split_alongside_its_weight(self, monkeypatch):
        """A ROW scale is per output channel, so it slices with the columns.

        Getting this wrong -- passing the whole scale to a narrowed weight --
        is a shape error on a good day and a misaligned dequantization on a
        bad one.
        """
        config = _config()
        attn = _attention(config)
        width = attn.qkv_proj_weight.shape[1]
        seen = []
        import vllm_neuron.functional as NF

        real = NF.qkv_proj

        def counting(**kw):
            seen.append(
                (kw["qkv_weights"].shape[1], kw["qkv_w_scale"].shape[1])
            )
            return real(**{k: v for k, v in kw.items() if k != "qkv_w_scale"})

        monkeypatch.setattr(
            "vllm_neuron.model.qwen3_5.model._MAX_FUSED_QKV_WIDTH", 1
        )
        monkeypatch.setattr(
            sys.modules["vllm_neuron.model.qwen3_5.model"].NF, "qkv_proj", counting
        )
        scale = torch.ones(128, width, dtype=torch.float32)
        x = torch.randn(4, config.hidden_size, dtype=torch.bfloat16)
        attn._qkv_projection(x, attn.qkv_proj_weight, scale=scale)

        assert [w for w, _ in seen] == [s for _, s in seen], (
            f"weight and scale widths disagree: {seen}"
        )

    def test_no_scale_is_passed_when_there_is_none(self, monkeypatch):
        """The BF16 path must not hand the kernel a qkv_w_scale=None kwarg it
        would then treat as a quantized call."""
        config = _config()
        attn = _attention(config)
        seen = []
        import vllm_neuron.functional as NF

        real = NF.qkv_proj

        def counting(**kw):
            seen.append("qkv_w_scale" in kw)
            return real(**kw)

        monkeypatch.setattr(
            sys.modules["vllm_neuron.model.qwen3_5.model"].NF, "qkv_proj", counting
        )
        x = torch.randn(4, config.hidden_size, dtype=torch.bfloat16)
        attn._qkv_projection(x, attn.qkv_proj_weight)
        assert seen == [False]
