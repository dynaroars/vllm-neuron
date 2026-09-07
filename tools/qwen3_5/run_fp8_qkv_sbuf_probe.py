#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Where does the FP8 QKV projection run out of SBUF?

The 27B at TP=4 fails to compile a 2048-token prefill with

  [NCC_INKI016] Kernel validation exception: SBUF budget exceeded even after
  reducing weight buffers: sbuf_tile_space_non_buffered=229380,
  available=212984

which is the *attention* projection, not the MLP -- ``NF.qkv_proj`` under
``QuantizationType.ROW``. This finds the largest prefill bucket that does fit,
one traced call per size, so the answer costs seconds instead of a server
launch and a multi-minute compile each.

Trace-only: the SBUF budget is checked during kernel validation, well before
any NEFF is produced, so no device is needed and nothing is measured that a
device run would contradict.

Run with PYTHONPATH pointing at this checkout (see serve_27b_fp8_tp4.sh for
why that is not optional).
"""

import os
import sys

os.environ.setdefault("UNSAFE_FP8FNCAST", "1")

import torch

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

import vllm_neuron.functional as NF  # noqa: E402
from nkilib.core.utils.common_types import QuantizationType  # noqa: E402
from vllm_neuron.model.qwen3_5.weight_loaders_fp8 import (  # noqa: E402
    FP8_DTYPE,
    row_scale,
)
from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX as CMAX  # noqa: E402

H = 5120
# Per-rank QKV width at TP=4: q carries an interleaved output gate, so it is
# 2 * 24 heads * 256, and k/v are 4 heads * 256 each.
# (2*24*256 + 2*4*256) / 4 = 3584.
QKV_TP4 = 3584
QKV_TP8 = 1792


def probe(T, qkv_width, quant):
    w = torch.randn(H, qkv_width, dtype=torch.bfloat16) * 0.02
    x = torch.randn(1, T, H, dtype=torch.bfloat16)
    kw = {}
    if quant == "fp8":
        s = row_scale(w)
        w = (w.float() / s).clamp(-CMAX, CMAX).to(FP8_DTYPE)
        kw = dict(
            quantization_type=QuantizationType.ROW,
            qkv_w_scale=s.unsqueeze(0).expand(128, -1).contiguous(),
        )
    x = x.to("meta")
    w = w.to("meta")
    kw = {k: (v.to("meta") if torch.is_tensor(v) else v) for k, v in kw.items()}
    tag = f"  T={T:<5} qkv={qkv_width:<5} {quant:<4}"
    try:
        NF.qkv_proj(hidden=x, qkv_weights=w, bias=None, **kw)
        print(f"{tag} -> OK")
        return True
    except Exception as e:
        txt = str(e)
        sbuf = [
            l.strip()
            for l in txt.splitlines()
            if "SBUF budget exceeded" in l or "sbuf_tile_space" in l
        ]
        if sbuf:
            import re

            m = re.search(r"non_buffered=(\d+), available=(\d+)", sbuf[0])
            if m:
                need, avail = int(m.group(1)), int(m.group(2))
                print(
                    f"{tag} -> SBUF over by {need - avail} "
                    f"({need}/{avail}, {100 * need / avail - 100:.1f}%)"
                )
                return False
        print(f"{tag} -> FAIL {type(e).__name__}: {txt.splitlines()[0][:140]}")
        return False


def main():
    print("== FP8 (ROW) QKV projection vs prefill bucket size, TP=4 ==")
    for T in (128, 256, 512, 1024, 2048):
        probe(T, QKV_TP4, "fp8")
    print("\n== the same sizes in BF16, for contrast ==")
    for T in (512, 1024, 2048):
        probe(T, QKV_TP4, "bf16")
    print("\n== TP=8 shard width, FP8 ==")
    for T in (1024, 2048):
        probe(T, QKV_TP8, "fp8")


if __name__ == "__main__":
    main()
