#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Component gate for packed-ROW FP8 MLP, through the PUBLIC ``NF.mlp`` API.

Covers the real Qwen3.8-27B TP=4 and TP=8 shard dims, zero rows, extreme
values, and 2K padding, against a scale-aware CPU reference. Compilation alone
is not accepted as a pass -- every case is compared numerically, because a
scale-unaware path compiles perfectly well and returns wrong numbers.

Expect ~2.6% relative error everywhere: that is e4m3's 3-bit mantissa, not a
defect. It matches the 2.63-2.65% measured for this model's weights.

Needs two environment settings, both non-obvious:

  UNSAFE_FP8FNCAST=1   -- lets NKI read torch's float8_e4m3fn as Trn2 e4m3.
  NEURON_CC_FLAGS="--internal-hlo2tensorizer-options=--experimental-unsafe-fp8e4m3fn-as-fp8e4m3"

The second is the HLO *entry boundary* cast, which the first does not cover.
NCC_EVRF051 recommends ``--experimental-unsafe-fp8e4m3fn-as-fp8e4m3`` at the
driver level, which does not exist in neuronx-cc 2.27.5334.0; the driver-level
``--internal-`` spelling is accepted but is a silent no-op. Only the
``--internal-hlo2tensorizer-options=`` pass-through above works.

Both casts are safe here because the quantizer clamps to FP8_CLAMP_MAX (240 on
Trn2) and the two encodings are bit-identical below it.
"""
import os, sys
os.environ.setdefault("UNSAFE_FP8FNCAST", "1")
import torch, torch_neuronx
import vllm_neuron.functional as NF
import importlib; importlib.import_module("vllm_neuron.functional.mlp")
_m = sys.modules["vllm_neuron.functional.mlp"]
from nkilib.core.utils.common_types import QuantizationType
from vllm_neuron.model.qwen3_5.weight_loaders_fp8 import row_scale, FP8_DTYPE
from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX as CMAX

H = 5120
torch_neuronx.set_device(0)
dev = torch.device("neuron")
torch.manual_seed(0)
FAIL = []


def qw(w):
    s = row_scale(w)
    q = (w.float() / s).clamp(-CMAX, CMAX).to(FP8_DTYPE)
    return q, s.unsqueeze(0).expand(128, -1).contiguous()


def pack(x):
    T = x.shape[0]
    s = (x.float().abs().amax(dim=1) / CMAX).clamp_min(1e-12)
    q = (x.float() / s[:, None]).clamp(-CMAX, CMAX).to(FP8_DTYPE)
    buf = torch.empty((T, H + 4), dtype=torch.uint8)
    buf[:, :H] = q.view(torch.uint8)
    buf[:, H:] = s.contiguous().view(torch.uint8).reshape(T, 4)
    return buf.view(FP8_DTYPE), q, s


def ref(qx, sx, qg, sg, qu, su, qd, sd):
    x = qx.float() * sx[:, None]
    g = x @ (qg.float() * sg[0])
    u = x @ (qu.float() * su[0])
    return (torch.nn.functional.silu(g) * u) @ (qd.float() * sd[0])


def case(name, I, T, fill=None, tol=0.06):
    g = torch.randn(H, I, dtype=torch.bfloat16) * 0.02
    u = torch.randn(H, I, dtype=torch.bfloat16) * 0.02
    d = torch.randn(I, H, dtype=torch.bfloat16) * 0.02
    x = torch.randn(T, H, dtype=torch.bfloat16)
    if fill == "zero_rows":
        x[::4] = 0.0
    elif fill == "extreme":
        x[0] = 300.0; x[1] = -300.0; x[2] = 1e-4
    elif fill == "pad2k":
        x[T // 2:] = 0.0
    qg, sg = qw(g); qu, su = qw(u); qd, sd = qw(d)
    packed, qx, sx = pack(x)
    used = _m._can_use_kernel(packed.to(dev), qg.to(dev),
                              quantization_type=QuantizationType.ROW)
    try:
        out = NF.mlp(packed.to(dev), qg.to(dev), qu.to(dev), qd.to(dev),
                     quantization_type=QuantizationType.ROW,
                     gate_w_scale=sg.to(dev), up_w_scale=su.to(dev),
                     down_w_scale=sd.to(dev)).float().cpu()
    except Exception as e:
        print(f"  {name:<34} I={I:<5} T={T:<5} -> FAIL {type(e).__name__}: {str(e)[:150]}")
        FAIL.append(name); return
    e = ref(qx, sx, qg, sg, qu, su, qd, sd)
    shape_ok = tuple(out.shape) == (T, H)
    dt_ok = out.dtype == torch.float32  # .float() applied; kernel gave bf16
    rel = ((out - e).norm() / e.norm().clamp_min(1e-9)).item()
    ok = shape_ok and rel < tol
    print(f"  {name:<34} I={I:<5} T={T:<5} kernel={used} shape={tuple(out.shape)} "
          f"rel_err={rel:.4%} {'OK' if ok else 'FAIL'}")
    if not ok:
        FAIL.append(name)


print("== real shard dims ==")
case("TP=8 shard",               2176, 256)
case("TP=4 shard",               4352, 256)
print("== robustness ==")
case("TP=4 zero rows",           4352, 256, "zero_rows")
case("TP=4 extreme (clamp 240)", 4352, 256, "extreme")
case("TP=4 2K padding",          4352, 2048, "pad2k")
case("TP=8 2K padding",          2176, 2048, "pad2k")

print("\n== bf16 activation + FP8 weights must raise, not silently fall back ==")
g = torch.randn(H, 4352, dtype=torch.bfloat16) * 0.02
qg, sg = qw(g)
try:
    NF.mlp(torch.randn(256, H, dtype=torch.bfloat16).to(dev),
           qg.to(dev), qg.to(dev), qg.t().contiguous().to(dev),
           quantization_type=QuantizationType.ROW,
           gate_w_scale=sg.to(dev), up_w_scale=sg.to(dev),
           down_w_scale=sg.to(dev))
    print("  -> FAIL: returned instead of raising"); FAIL.append("bf16-guard")
except NotImplementedError as e:
    print(f"  -> OK raises NotImplementedError: {str(e)[:90]}...")
except Exception as e:
    print(f"  -> raised {type(e).__name__} (not the actionable guard): {str(e)[:120]}")
    FAIL.append("bf16-guard")

print(f"\nRESULT: {'ALL PASS' if not FAIL else 'FAILURES: ' + ', '.join(FAIL)}")
sys.exit(1 if FAIL else 0)
