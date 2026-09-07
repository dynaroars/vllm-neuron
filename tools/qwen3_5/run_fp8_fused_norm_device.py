#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Device check for the fused rmsnorm-quant -> FP8 MLP prefill pair.

``run_fp8_component_gate.py`` proves ``NF.mlp`` accepts a packed activation.
This proves the two kernels compose on hardware: ``NF.rmsnorm_quant(ROW)``
produces the pack that ``NF.mlp`` consumes, at the real 27B hidden size, with
no bf16 round trip in between. The CPU tests cover the same composition but
through torch fallbacks, so they cannot catch a layout the *kernels* disagree
about.

Compared against a reference that normalizes in fp32 and dequantizes with the
same convention, so a dropped norm, a doubled norm or a dropped scale all
show up as a large relative error rather than a plausible-looking one.

Expect ~4.6%, not the ~2.6% of the component gate. That gate quantizes the
activation itself and compares against the *same* codes, so only the weight
error is visible; here the reference keeps the activation in fp32, so
activation and weight error compound. Both are the e4m3 floor.

A note on reading a failure here: if the reference is built as
``w * scale`` from the original bf16 weight rather than from the dequantized
codes, every projection is scaled by ``amax/240`` a second time -- about 1e10
across three of them. That reads as a catastrophic kernel bug and is not one.

Environment: see the module docstring of run_fp8_component_gate.py -- this
needs the same UNSAFE_FP8FNCAST=1 and the same
NEURON_CC_FLAGS hlo2tensorizer pass-through.
"""

import os
import sys

os.environ.setdefault("UNSAFE_FP8FNCAST", "1")

import torch
import torch_neuronx

import vllm_neuron.functional as NF
from nkilib.core.utils.common_types import QuantizationType
from vllm_neuron.model.qwen3_5.weight_loaders_fp8 import FP8_DTYPE, row_scale
from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX as CMAX

H = 5120
EPS = 1e-6
torch_neuronx.set_device(0)
dev = torch.device("neuron")
torch.manual_seed(0)


def qw(w):
    """ROW-quantize a [contraction, out] weight.

    Returns the device fp8 weight, the device ``(128, out)`` broadcast scale,
    and the *dequantized* weight on CPU. The reference must be built from the
    dequantized codes, not from ``w`` -- reconstructing it as ``w * scale``
    instead scales every weight by ``amax/240`` a second time, which for three
    projections is a factor of ~1e10 and looks like a catastrophic kernel bug
    rather than a mistake in the reference.
    """
    s = row_scale(w)
    q = (w.float() / s).clamp(-CMAX, CMAX).to(FP8_DTYPE)
    return q.to(dev), s.unsqueeze(0).expand(128, -1).contiguous().to(dev), q.float() * s


def reference(x, gamma, g, u, d):
    """RMSNorm in fp32, then SwiGLU on the dequantized weights."""
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS) * gamma.float()
    gate = normed @ g
    up = normed @ u
    return (torch.nn.functional.silu(gate) * up) @ d


def case(name, I, T):
    gw = torch.randn(H, I, dtype=torch.bfloat16) * 0.02
    uw = torch.randn(H, I, dtype=torch.bfloat16) * 0.02
    dw = torch.randn(I, H, dtype=torch.bfloat16) * 0.02
    x = torch.randn(T, H, dtype=torch.bfloat16)
    # Folded gamma, as Qwen3_5RMSNorm stores it (HF's 1.0 + weight).
    gamma = torch.rand(H, dtype=torch.bfloat16) * 0.5 + 0.75

    gq, gs, g_deq = qw(gw)
    uq, us, u_deq = qw(uw)
    dq, ds, d_deq = qw(dw)

    packed = NF.rmsnorm_quant(
        x.to(dev), gamma.to(dev), eps=EPS, quantization_type=QuantizationType.ROW
    )
    tail = packed.shape[-1] - H
    out = NF.mlp(
        packed,
        gq,
        uq,
        dq,
        quantization_type=QuantizationType.ROW,
        gate_w_scale=gs,
        up_w_scale=us,
        down_w_scale=ds,
    )
    got = out.float().cpu()
    want = reference(x, gamma, g_deq, u_deq, d_deq)
    rel = ((got - want).norm() / want.norm()).item()
    ok = tail == 4 and tuple(got.shape) == (T, H) and rel < 0.06
    print(
        f"  {name:<28} I={I:<5} T={T:<5} pack_tail={tail} "
        f"out={tuple(got.shape)} {out.dtype} rel_err={rel:.4%} "
        f"{'OK' if ok else 'FAIL'}",
        flush=True,
    )
    return ok


def main():
    print("== fused rmsnorm_quant(ROW) -> NF.mlp(ROW), on device ==")
    results = [
        case("TP=8 shard", 2176, 256),
        case("TP=4 shard", 4352, 256),
        case("TP=4, 2K prefill bucket", 4352, 2048),
    ]
    print(f"\nRESULT: {'ALL PASS' if all(results) else 'FAILURES'}")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
