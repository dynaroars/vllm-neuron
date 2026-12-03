# SPDX-License-Identifier: Apache-2.0
"""The on-device top-p filter must keep exactly the tokens vLLM's host sampler keeps.

vLLM keeps the smallest set of top tokens whose mass reaches top_p, including the token that
crosses it. Dropping that token instead turns two-way forks (0.53/0.47 at top_p=0.95) into
deterministic choices.
"""
import pytest
import torch
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch

from vllm_neuron.functional.sampling import _top_p_filter


def _vllm(probs: torch.Tensor, top_p: float) -> torch.Tensor:
    return apply_top_k_top_p_pytorch(
        probs.log(), None, torch.tensor([top_p]), allow_cpu_sync=True
    ).softmax(-1)


@pytest.mark.parametrize(
    "probs",
    [[0.94, 0.05, 0.01], [0.60, 0.30, 0.06, 0.04], [0.53, 0.47, 0.0001], [0.5, 0.3, 0.2]],
)
def test_keeps_the_crossing_token(probs):
    p = torch.tensor([probs])
    got = _top_p_filter(p.clone(), torch.tensor([[0.95]]))
    torch.testing.assert_close(got, _vllm(p, 0.95), atol=1e-6, rtol=0)


def test_matches_vllm_on_random_distributions():
    gen = torch.Generator().manual_seed(0)
    for _ in range(500):
        k = int(torch.randint(2, 257, (1,), generator=gen))
        top_p = float(torch.empty(1).uniform_(0.5, 0.999, generator=gen))
        p = torch.rand(1, k, generator=gen).pow(4)
        p = (p / p.sum()).sort(descending=True).values
        got = _top_p_filter(p.clone(), torch.tensor([[top_p]]))
        torch.testing.assert_close(got, _vllm(p, top_p), atol=1e-6, rtol=0)
