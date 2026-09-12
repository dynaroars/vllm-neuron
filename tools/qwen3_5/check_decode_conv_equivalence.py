#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Gate the width-1 causal-conv path against the general convolution.

The decode path in ``nki_gdn.causal_conv1d_with_state`` replaces a
convolution with a multiply-reduce when the window is exactly the filter
width. That is an algebraic identity, so it must hold exactly (to dtype), and
it must hold *across steps* -- the conv state is carried forward, so an error
in step 1 is invisible in step 1's output but corrupts every later step.

Checks, at several batch sizes:

* one decode step against ``F.conv1d`` on the same inputs;
* eight consecutive decode steps, carrying the returned state, against a
  reference that carries its own state through the general path;
* that the returned state itself matches, not only the output -- a path that
  returns the right token and the wrong state passes a single-step test and
  fails in serving.
"""

from __future__ import annotations

import sys

import torch

from vllm_neuron.model.qwen3_5 import nki_gdn


def reference_step(hidden, state, weight, activation):
    """The general path: concatenate, convolve, take the trailing window."""
    extended = torch.cat([state.to(hidden.dtype), hidden], dim=-1)
    out = nki_gdn._torch_causal_conv1d(extended, weight, activation)
    new_state = nki_gdn._trailing_window(extended, weight.shape[-1] - 1, None)
    return out[..., -hidden.shape[-1]:].to(hidden.dtype), new_state


def main() -> int:
    torch.manual_seed(0)
    kernel = 4
    channels = 512
    failures = []

    for batch in (1, 2, 8):
        weight = torch.randn(channels, kernel, dtype=torch.bfloat16) * 0.2
        state = torch.randn(batch, channels, kernel - 1, dtype=torch.bfloat16)

        # -- single step -------------------------------------------------
        hidden = torch.randn(batch, channels, 1, dtype=torch.bfloat16)
        got, got_state = nki_gdn.causal_conv1d_with_state(
            hidden, state, weight, activation="silu"
        )
        want, want_state = reference_step(hidden, state, weight, "silu")
        rel = ((got.float() - want.float()).norm()
               / want.float().norm().clamp_min(1e-9)).item()
        srel = ((got_state.float() - want_state.float()).norm()
                / want_state.float().norm().clamp_min(1e-9)).item()
        ok = rel < 0.02 and srel < 1e-6
        print(f"batch {batch:2d} single step : out_rel={rel:.3%} "
              f"state_rel={srel:.3e} {'OK' if ok else 'FAIL'}")
        if not ok:
            failures.append(f"single-step batch {batch}")

        # -- eight consecutive steps, state carried ----------------------
        got_state, want_state = state.clone(), state.clone()
        worst_out = worst_state = 0.0
        for step in range(8):
            hidden = torch.randn(batch, channels, 1, dtype=torch.bfloat16)
            got, got_state = nki_gdn.causal_conv1d_with_state(
                hidden, got_state, weight, activation="silu"
            )
            want, want_state = reference_step(hidden, want_state, weight, "silu")
            worst_out = max(
                worst_out,
                ((got.float() - want.float()).norm()
                 / want.float().norm().clamp_min(1e-9)).item(),
            )
            worst_state = max(
                worst_state,
                ((got_state.float() - want_state.float()).norm()
                 / want_state.float().norm().clamp_min(1e-9)).item(),
            )
        ok = worst_out < 0.02 and worst_state < 1e-6
        print(f"batch {batch:2d} 8 steps     : worst_out_rel={worst_out:.3%} "
              f"worst_state_rel={worst_state:.3e} {'OK' if ok else 'FAIL'}")
        if not ok:
            failures.append(f"multi-step batch {batch}")

    # -- the prefill shape must NOT take the decode path ------------------
    weight = torch.randn(channels, kernel, dtype=torch.bfloat16) * 0.2
    state = torch.zeros(2, channels, kernel - 1, dtype=torch.bfloat16)
    hidden = torch.randn(2, channels, 16, dtype=torch.bfloat16)
    got, _ = nki_gdn.causal_conv1d_with_state(hidden, state, weight, activation="silu")
    want, _ = reference_step(hidden, state, weight, "silu")
    rel = ((got.float() - want.float()).norm()
           / want.float().norm().clamp_min(1e-9)).item()
    ok = got.shape[-1] == 16 and rel < 0.02
    print(f"prefill T=16       : shape={tuple(got.shape)} rel={rel:.3%} "
          f"{'OK' if ok else 'FAIL'}")
    if not ok:
        failures.append("prefill")

    print("\nRESULT:", "ALL PASS" if not failures else "FAILURES: " + ", ".join(failures))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
