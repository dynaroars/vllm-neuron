# SPDX-License-Identifier: Apache-2.0
"""The packed-ROW FP8 contract of ``NF.mlp``, on CPU.

``NF.mlp`` takes a *pre-quantized* activation for FP8 prefill: FP8 codes of
width ``H+4``, with one fp32 per-token dequant multiplier in the trailing four
bytes. That layout is what clears the CTE transpose-dtype assertion, so the
tests here pin the three things that silently break it:

* the packed tail is recognised (and an unpacked activation is not
  mis-recognised, which would eat four real elements);
* ``output_dtype`` reaches nkilib as an *nki* dtype, since nkilib stores a
  caller value unresolved and would otherwise declare an FP8 output that
  fails to compile;
* quantized weights never reach the scale-unaware torch fallback on device.

No Neuron device and no kernel: these are the wrapper's dispatch and scale
conventions, which is exactly the layer that was wrong before.
"""

import importlib
import sys

import pytest
import torch

import nki.language as nl
from nkilib.core.utils.common_types import QuantizationType

# ``vllm_neuron.functional.__init__`` re-exports ``mlp`` as a *function*, which
# shadows the module of the same name, so reach the module through sys.modules.
importlib.import_module("vllm_neuron.functional.mlp")
mlp_mod = sys.modules["vllm_neuron.functional.mlp"]

H = 512
_CMAX = 240.0


def _packed(T: int, h: int = H) -> torch.Tensor:
    return torch.zeros((T, h + 4), dtype=torch.uint8).view(torch.float8_e4m3fn)


def _pack(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [T, H] bf16 to the packed ROW layout; return (packed, scale)."""
    T, h = x.shape
    s = (x.float().abs().amax(dim=1) / _CMAX).clamp_min(1e-12)
    q = (x.float() / s[:, None]).clamp(-_CMAX, _CMAX).to(torch.float8_e4m3fn)
    buf = torch.empty((T, h + 4), dtype=torch.uint8)
    buf[:, :h] = q.view(torch.uint8)
    buf[:, h:] = s.contiguous().view(torch.uint8).reshape(T, 4)
    return buf.view(torch.float8_e4m3fn), s


class TestPackedInputDetection:
    def test_fp8_with_plus_four_tail_is_packed(self):
        assert mlp_mod.is_packed_row_input(_packed(8), QuantizationType.ROW)

    @pytest.mark.parametrize(
        "qt",
        [QuantizationType.ROW, QuantizationType.ROW_MX, QuantizationType.MX],
    )
    def test_every_logical_row_mode_can_carry_a_pack(self, qt):
        assert mlp_mod.is_packed_row_input(_packed(8), qt)

    def test_unpacked_bf16_activation_is_not_packed(self):
        """The decode path passes bf16 [T, H] under ROW; it must not be stripped."""
        x = torch.zeros((8, H), dtype=torch.bfloat16)
        assert not mlp_mod.is_packed_row_input(x, QuantizationType.ROW)

    def test_unpacked_fp8_activation_is_not_packed(self):
        x = torch.zeros((8, H), dtype=torch.float8_e4m3fn)
        assert not mlp_mod.is_packed_row_input(x, QuantizationType.ROW)

    def test_unquantized_mode_is_never_packed(self):
        assert not mlp_mod.is_packed_row_input(_packed(8), QuantizationType.NONE)


class TestOutputDtypeResolution:
    """nkilib resolves ``output_dtype`` only on its ``None`` branch.

    ``mlp_parameters.py`` stores a caller-supplied value verbatim, so a torch
    dtype is silently ignored and the Native output metadata is taken from the
    hidden tensor -- FP8, for a quantized input. That mismatch does not fail in
    NKI; it fails later in neuronx-cc, reported only as the offending
    custom-call line. So the wrapper must hand nkilib an nki dtype.
    """

    def test_torch_dtype_is_translated_to_nki(self):
        got = mlp_mod._resolve_output_dtype(
            torch.bfloat16, _packed(8), QuantizationType.ROW
        )
        assert got is nl.bfloat16

    def test_packed_input_defaults_to_bf16_not_the_fp8_input_dtype(self):
        got = mlp_mod._resolve_output_dtype(None, _packed(8), QuantizationType.ROW)
        assert got is nl.bfloat16, (
            "a packed FP8 input must not inherit its own dtype as the output "
            "dtype: the kernel writes bf16 whenever the input is quantized"
        )

    def test_unquantized_default_is_left_to_nkilib(self):
        x = torch.zeros((8, H), dtype=torch.bfloat16)
        assert mlp_mod._resolve_output_dtype(None, x, QuantizationType.NONE) is None

    def test_an_nki_dtype_passes_through(self):
        got = mlp_mod._resolve_output_dtype(
            nl.float32, _packed(8), QuantizationType.ROW
        )
        assert got is nl.float32


@pytest.fixture
def on_device(monkeypatch):
    """Make the wrapper believe it is on a NeuronCore.

    ``can_run_kernel`` short-circuits to False under ``VLLM_NEURON_CPU_MODE``
    (unless ``NKI_SIMULATOR=1``), which the unit tier sets, so the *dispatch*
    decisions cannot be exercised without overriding it. ``mlp.py`` imports the
    symbol into its own namespace, so patch it there.
    """
    monkeypatch.setattr(mlp_mod, "can_run_kernel", lambda *_a, **_k: True)


class TestKernelEligibility:
    @staticmethod
    def _hidden(T, h, dtype):
        return torch.zeros((T, h), dtype=dtype, device="meta")

    def test_packed_row_admits_a_shard_the_psum_heuristic_rejects(self, on_device):
        """I=4352 gives ceil(4352/512)=9 > 8 banks, yet compiles and matches.

        Measured on device at H=5120, T=256: rel_err 2.63% against a
        scale-aware CPU reference. The 2D bank heuristic does not describe the
        tiling CTE uses for a pre-quantized input, and falling back would be
        strictly worse -- the torch fallback drops the weight scales.
        """
        hidden = self._hidden(256, 5120 + 4, torch.float8_e4m3fn)
        gate_w = torch.zeros((5120, 4352), dtype=torch.float8_e4m3fn, device="meta")
        assert mlp_mod._can_use_kernel(
            hidden, gate_w, quantization_type=QuantizationType.ROW
        )

    def test_bf16_activation_against_fp8_weights_is_rejected(self, on_device):
        """The TP=4 bug: ceil(4352/512) > 8 sent this into the torch fallback."""
        hidden = self._hidden(256, 5120, torch.bfloat16)
        gate_w = torch.zeros((5120, 4352), dtype=torch.float8_e4m3fn, device="meta")
        assert not mlp_mod._can_use_kernel(
            hidden, gate_w, quantization_type=QuantizationType.ROW
        )

    def test_a_packed_input_at_decode_length_is_refused(self, on_device):
        """A pack is a prefill input; TKG would read the scale bytes as data.

        nkilib unpacks the per-token scale in the CTE loader only -- the decode
        path quantizes a bf16 input on device and never needs to. Accepting a
        pack here would hand the decode kernel four bytes of scale to treat as
        hidden state, so it is refused and the caller's guard explains why.
        """
        hidden = self._hidden(8, 5120 + 4, torch.float8_e4m3fn)
        gate_w = torch.zeros((5120, 2176), dtype=torch.float8_e4m3fn, device="meta")
        assert not mlp_mod._can_use_kernel(
            hidden, gate_w, quantization_type=QuantizationType.ROW
        )

    def test_an_unpacked_bf16_decode_input_is_still_accepted(self, on_device):
        """The working decode path must be untouched by the guard above."""
        hidden = self._hidden(8, 5120, torch.bfloat16)
        gate_w = torch.zeros((5120, 2176), dtype=torch.float8_e4m3fn, device="meta")
        assert mlp_mod._can_use_kernel(
            hidden, gate_w, quantization_type=QuantizationType.ROW
        )


def _quantized_meta_args():
    hidden = torch.zeros((256, 5120), dtype=torch.bfloat16, device="meta")
    gate = torch.zeros((5120, 4352), dtype=torch.float8_e4m3fn, device="meta")
    down = torch.zeros((4352, 5120), dtype=torch.float8_e4m3fn, device="meta")
    gate_scale = torch.ones((128, 4352), dtype=torch.float32, device="meta")
    down_scale = torch.ones((128, 5120), dtype=torch.float32, device="meta")
    return hidden, gate, down, gate_scale, down_scale


class TestQuantizedFallbackIsRefused:
    def test_device_quantized_without_a_kernel_raises(self, on_device):
        """Better a loud error than numbers computed from raw FP8 codes."""
        hidden, gate, down, gate_scale, down_scale = _quantized_meta_args()
        with pytest.raises(NotImplementedError, match="ignores weight scales"):
            mlp_mod.mlp(
                hidden,
                gate,
                gate,
                down,
                quantization_type=QuantizationType.ROW,
                gate_w_scale=gate_scale,
                up_w_scale=gate_scale,
                down_w_scale=down_scale,
            )

    def test_the_error_names_the_packed_layout_that_would_work(self, on_device):
        hidden, gate, down, gate_scale, down_scale = _quantized_meta_args()
        with pytest.raises(NotImplementedError) as excinfo:
            mlp_mod.mlp(
                hidden,
                gate,
                gate,
                down,
                quantization_type=QuantizationType.ROW,
                gate_w_scale=gate_scale,
                up_w_scale=gate_scale,
                down_w_scale=down_scale,
            )
        assert "[T, H+4]" in str(excinfo.value)
        assert "rmsnorm_quant" in str(excinfo.value)


class TestScaleConventions:
    def test_unpack_is_the_exact_inverse_of_packing(self):
        x = torch.randn(16, H, dtype=torch.bfloat16)
        packed, s = _pack(x)
        codes, scale = mlp_mod.unpack_row_scale(packed)
        assert torch.equal(scale.flatten(), s)
        assert codes.shape == (16, H)

    def test_dequantized_activation_recovers_the_original(self):
        """~2.6% is e4m3's mantissa, and is the error floor for this model."""
        x = torch.randn(16, H, dtype=torch.bfloat16)
        packed, _ = _pack(x)
        codes, scale = mlp_mod.unpack_row_scale(packed)
        rel = ((codes.float() * scale) - x.float()).norm() / x.float().norm()
        assert rel < 0.05

    def test_a_zero_row_survives_the_round_trip(self):
        """An all-zero token has no amax; the scale floor must keep it finite."""
        x = torch.randn(8, H, dtype=torch.bfloat16)
        x[3] = 0.0
        packed, _ = _pack(x)
        codes, scale = mlp_mod.unpack_row_scale(packed)
        out = codes.float() * scale
        assert torch.isfinite(out).all()
        assert out[3].abs().max() == 0.0

    def test_weight_scale_is_reduced_from_the_128_broadcast(self):
        s = torch.arange(8, dtype=torch.float32).unsqueeze(0).expand(128, -1)
        assert torch.equal(
            mlp_mod._row_weight_scale(s.contiguous()),
            torch.arange(8, dtype=torch.float32),
        )

    def test_reference_dequant_applies_scales_per_output_channel(self):
        """A weight scale broadcasts along the contraction dim, not across it."""
        w = torch.full((4, 3), 2.0).to(torch.float8_e4m3fn)
        s = torch.tensor([1.0, 10.0, 100.0]).unsqueeze(0).expand(128, -1).contiguous()
        _, g, _, _ = mlp_mod._dequantize_for_reference(
            torch.zeros((2, H), dtype=torch.bfloat16),
            w,
            w,
            w,
            QuantizationType.ROW,
            s,
            s,
            s,
        )
        assert torch.allclose(g.float(), torch.tensor([2.0, 20.0, 200.0]).expand(4, 3))

    def test_mx_weights_are_not_touched_by_the_2d_dequant(self):
        """MX stores a pre-tiled x4-packed swizzle this 2D dequant misdescribes."""
        w = torch.zeros((4, 3), dtype=torch.float8_e4m3fn)
        s = torch.ones((128, 3), dtype=torch.float32)
        h = _packed(2)
        h2, g, _, _ = mlp_mod._dequantize_for_reference(
            h, w, w, w, QuantizationType.MX, s, s, s
        )
        assert g is w and h2 is h
