#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Find the QKV projection's SBUF ceiling, isolated from the model.

The 27B compiles at TP=8 and fails at TP=4 with

    [NCC_INKI016] SBUF budget exceeded even after reducing weight buffers:
    sbuf_tile_space_non_buffered=229380, available=212984

which is a property of one ``NF.qkv_proj`` call, not of the model. Driving that
call directly answers in minutes what a whole-model compile answers in hours --
the same trick the FP8 investigation used against ``NF.mlp``.

Why the widths differ. The 27B has 24 query heads, 4 KV heads and head_dim 256,
and its attention carries an output gate, so per rank

    width = q_heads * 2 * head_dim  +  2 * (kv_heads * head_dim)

The 4 KV heads stop splitting past TP=4, so they stay at 1 per rank above it:

    TP=8 -> 3 q, 1 kv -> 3*512 + 512 = 2048   (compiles today)
    TP=4 -> 6 q, 1 kv -> 6*512 + 512 = 3584   (fails today)

The question this answers: is the ceiling somewhere between 2048 and 3584, and
does splitting the TP=4 projection into two narrower calls clear it? The
projection is a plain matmul here -- no fused norm, no fused RoPE -- so
chunking along the output dimension is exact, not an approximation.

Usage::

    NEURON_VISIBLE_DEVICES=0 VLLM_NEURON_ENABLE_QWEN3_5=1 \\
        python tools/qwen3_5/run_qkv_sbuf_probe.py
"""

from __future__ import annotations

import argparse
import sys

import torch
import torch.nn as nn

import vllm_neuron  # noqa: F401  (registers the Neuron platform)
from vllm_neuron import functional as NF

# hidden size and the prefill bucket the real failure was reported at.
HIDDEN = 5120
SEQ = 128

# (width, label). 2048 is the TP=8 geometry that compiles today; 3584 is the
# TP=4 geometry that does not; 1792 is TP=4 split in two.
DEFAULT_WIDTHS = [
    (1792, "TP=4 split in two"),
    (2048, "TP=8 (known good)"),
    (2560, "between"),
    (3072, "between"),
    (3584, "TP=4 whole (known bad)"),
]


class QkvModule(nn.Module):
    """One op: the QKV projection, and nothing else in the graph."""

    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return NF.qkv_proj(hidden=hidden, qkv_weights=self.weight, bias=None)


def try_width(width: int, device: str, seq: int, dtype: torch.dtype) -> tuple[bool, str]:
    """Compile and run one projection width. Returns (ok, detail)."""
    torch.manual_seed(0)
    weight = torch.randn(HIDDEN, width, dtype=dtype) * 0.02
    hidden = torch.randn(1, seq, HIDDEN, dtype=dtype) * 0.02
    try:
        mod = torch.compile(
            QkvModule(weight).to(device), backend="neuron", fullgraph=True, dynamic=False
        )
        out = mod(hidden.to(device))
        got = tuple(out.shape)
        want = (1, seq, width)
        if got != want:
            return False, f"shape {got} != {want}"
        if not torch.isfinite(out.cpu().float()).all():
            return False, "non-finite output"
        return True, f"out{got}"
    except Exception as exc:  # noqa: BLE001 - we are classifying compiler errors
        text = str(exc)
        if "NCC_INKI016" in text or "SBUF budget exceeded" in text:
            marker = "sbuf_tile_space_non_buffered="
            detail = "SBUF budget exceeded"
            if marker in text:
                frag = text.split(marker, 1)[1].split("\\n", 1)[0]
                detail = f"SBUF exceeded ({marker}{frag.strip()})"
            return False, detail
        return False, text.strip().splitlines()[-1][:160]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="neuron:0")
    parser.add_argument("--seq", type=int, default=SEQ)
    parser.add_argument("--widths", help="comma-separated output widths")
    args = parser.parse_args()

    widths = DEFAULT_WIDTHS
    if args.widths:
        widths = [(int(w), "requested") for w in args.widths.split(",")]

    print(f"hidden={HIDDEN} seq={args.seq} dtype=bfloat16 device={args.device}")
    failures = 0
    for width, label in widths:
        ok, detail = try_width(width, args.device, args.seq, torch.bfloat16)
        status = "PASS" if ok else "FAIL"
        print(f"  width={width:<6} {status:<5} {label:<24} {detail}", flush=True)
        if not ok:
            failures += 1

    print(f"RESULT widths={len(widths)} failures={failures}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
