#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Does the FP8 QKV projection compute the right *numbers* on device?

The MLP had a numerical gate from the start. The QKV projection did not -- it
was only ever shown to compile, and that gap cost a wrong deployment: a split
chosen from compile results put the large half at width 3072, where
``NF.qkv_proj`` under ``QuantizationType.ROW`` compiles cleanly and returns
numbers 122% off. The server started, generated deterministically at a
plausible latency, and emitted ``' 999999...'``.

So this gate exists to say, per width, whether the answer is *right* -- not
whether it builds. The measured picture at H=5120, T=256:

    512 / 1024 / 1536 / 2048 / 2560 / 2688 / 2816   0.23%  correct
    2944                                            RuntimeError
    3072                                            122%   COMPILES, WRONG
    3584                                            SBUF budget exceeded

``fused W=3072`` failing is therefore the load-bearing result, and this script
says so loudly if it ever stops failing -- that would mean the kernel changed
and ``_MAX_FUSED_QKV_WIDTH`` should be re-measured rather than assumed.

None of this can be checked on CPU: ``qkv_proj``'s torch fallback raises
"QKV Projection torch fallback currently does not support quantization"
instead of dequantizing, so the FP8 attention path has no CPU reference.

Environment: as run_fp8_component_gate.py (UNSAFE_FP8FNCAST plus the
hlo2tensorizer e4m3fn cast in NEURON_CC_FLAGS).
"""

import os
import sys

os.environ.setdefault("UNSAFE_FP8FNCAST", "1")

import torch
import torch_neuronx

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

import vllm_neuron.functional as NF  # noqa: E402
from nkilib.core.utils.common_types import QuantizationType  # noqa: E402
from vllm_neuron.model.qwen3_5.model import _qkv_chunks  # noqa: E402
from vllm_neuron.model.qwen3_5.weight_loaders_fp8 import (  # noqa: E402
    FP8_DTYPE,
    row_scale,
)
from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX as CMAX  # noqa: E402

H = 5120
torch_neuronx.set_device(0)
dev = torch.device("neuron")
torch.manual_seed(0)
FAIL = []

#: Weight-only FP8 on a single matmul measures ~0.23%, so a percent is already
#: far outside the noise. Kept tight on purpose: the bug this gate exists for
#: showed up as 122%, but a subtler scale error would show up as a few percent
#: and must not be waved through as "quantization error".
TOL = 0.01


def _quantize(w):
    s = row_scale(w)
    q = (w.float() / s).clamp(-CMAX, CMAX).to(FP8_DTYPE)
    return q, s


def _call(x_dev, w_dev, s_dev):
    return NF.qkv_proj(
        hidden=x_dev.unsqueeze(0),
        qkv_weights=w_dev,
        bias=None,
        quantization_type=QuantizationType.ROW,
        qkv_w_scale=s_dev,
    ).squeeze(0)


def _broadcast(s_cpu, lo, hi):
    return s_cpu[lo:hi].unsqueeze(0).expand(128, -1).contiguous().to(dev)


def _chunked(x_cpu, q_cpu, s_cpu, bounds):
    """Chunked call, slicing on the host before the device transfer.

    Slicing an FP8 tensor that already lives on the device raises
    "Unsupported element type: f8e4m3fn" in eager mode. It is fine inside a
    traced graph, which is where the model does it, but not here.
    """
    parts = [
        _call(x_cpu.to(dev), q_cpu[:, lo:hi].contiguous().to(dev), _broadcast(s_cpu, lo, hi))
        for lo, hi in bounds
    ]
    return torch.cat(parts, dim=-1)


def case(name, T, W, chunked=False, tol=TOL):
    w = torch.randn(H, W, dtype=torch.bfloat16) * 0.02
    x = torch.randn(T, H, dtype=torch.bfloat16)
    q, s = _quantize(w)
    want = (x.float() @ (q.float() * s)).float()
    bounds = _qkv_chunks(W)
    try:
        got = (
            _chunked(x, q, s, bounds)
            if chunked
            else _call(x.to(dev), q.to(dev), _broadcast(s, 0, W))
        ).float().cpu()
    except Exception as e:
        print(
            f"  {name:<40} T={T:<5} W={W:<5} -> FAIL "
            f"{type(e).__name__}: {str(e).splitlines()[0][:70]}"
        )
        FAIL.append(name)
        return
    rel = ((got - want).norm() / want.norm()).item()
    ok = tuple(got.shape) == (T, W) and rel < tol
    widths = [hi - lo for lo, hi in bounds] if chunked else [W]
    print(
        f"  {name:<40} T={T:<5} W={W:<5} chunks={widths} "
        f"rel_err={rel:.4%} {'OK' if ok else '*** FAIL ***'}"
    )
    if not ok:
        FAIL.append(name)


def main():
    print("== one FP8 QKV call per width, against a scale-aware CPU reference ==")
    print("   (NUMERICAL results -- every width below compiles)")
    for W in (512, 1024, 1536, 2048, 2560, 2688, 2816, 3072):
        case(f"fused W={W}", 256, W)

    print("\n== the real 27B widths, through the model's own chunking ==")
    case("TP=8 (2048), one call", 256, 2048)
    case("TP=8 (2048), 2K prefill", 2048, 2048)
    case("TP=4 (3584), chunked", 256, 3584, chunked=True)
    case("TP=4 (3584), chunked, 2K prefill", 2048, 3584, chunked=True)
    case("TP=4 (3584), chunked, decode", 1, 3584, chunked=True)

    print("\n== chunked vs one call, at a width where both are legal ==")
    W, T = 2048, 256
    w = torch.randn(H, W, dtype=torch.bfloat16) * 0.02
    x = torch.randn(T, H, dtype=torch.bfloat16)
    q, s = _quantize(w)
    a = _call(x.to(dev), q.to(dev), _broadcast(s, 0, W)).float().cpu()
    b = _chunked(x, q, s, [(0, 1024), (1024, 2048)]).float().cpu()
    exact = torch.equal(a, b)
    rel = ((a - b).norm() / a.norm().clamp_min(1e-9)).item()
    print(
        f"  bitwise_equal={exact}  rel_err={rel:.2e} "
        f"{'OK' if exact or rel < 1e-6 else '*** FAIL ***'}"
    )
    if not (exact or rel < 1e-6):
        FAIL.append("chunked-vs-fused")

    expected_bad = {"fused W=3072"}
    if "fused W=3072" in FAIL:
        print("\n  (fused W=3072 failing is the expected result: it compiles and")
        print("   is wrong, which is the whole reason the width cap exists.)")
    else:
        print("\n  WARNING: fused W=3072 did NOT fail. The kernel may have been")
        print("  fixed -- re-measure before raising _MAX_FUSED_QKV_WIDTH.")
    real = [f for f in FAIL if f not in expected_bad]
    print(f"\nRESULT: {'ALL PASS' if not real else 'FAILURES: ' + ', '.join(real)}")
    return 1 if real else 0


if __name__ == "__main__":
    sys.exit(main())
