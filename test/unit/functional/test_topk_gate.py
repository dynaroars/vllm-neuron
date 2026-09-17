# SPDX-License-Identifier: Apache-2.0
"""CPU guard for the NKI top-k feasibility gate.

``_can_use_nki_topk`` is only reached on device (``can_run_kernel`` is False on
CPU), and it is the ONLY caller of the torch->NKI dtype helper on that path. A
stale name there does not break import or any CPU test -- it surfaces as a
Dynamo NameError during graph extraction at engine startup, and only when
on-device sampling with top-k is enabled. That is an expensive way to find a
typo, so patch the runtime gate off and exercise the body directly.
"""

import pytest
import torch

from vllm_neuron.functional import topk as topk_mod


@pytest.fixture
def force_kernel_runtime(monkeypatch):
    """Pretend the NKI runtime is available so the gate body actually runs."""
    monkeypatch.setattr(topk_mod, "can_run_kernel", lambda tensor: True)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "vocab_size, k, expected",
    [
        (1024, 8, True),
        (151936, 64, True),
        # Documented non-monotonic case: small k pins n_stages at the HW minimum,
        # so the per-stage chunk overflows the concatenated free dimension.
        (32768, 2, False),
    ],
)
def test_can_use_nki_topk_resolves_and_decides(
    force_kernel_runtime, dtype, vocab_size, k, expected
):
    logits = torch.zeros(4, vocab_size, dtype=dtype)
    assert topk_mod._can_use_nki_topk(logits, k=k, dim=-1) is expected


def test_can_use_nki_topk_rejects_degenerate_k(force_kernel_runtime):
    logits = torch.zeros(4, 1024, dtype=torch.bfloat16)
    assert topk_mod._can_use_nki_topk(logits, k=1024, dim=-1) is False
