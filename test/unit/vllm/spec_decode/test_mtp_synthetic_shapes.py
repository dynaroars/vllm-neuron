# SPDX-License-Identifier: Apache-2.0
"""The sampler-output width does not follow from the token count.

Warmup has to produce the shapes the runtime produces, and the first decode
after a prefill is the one that breaks the obvious rule: it carries the full
speculative token width but a single-column sampler output, because there are
no drafts to verify yet. Inferring the width from the token count marks that
step as a verification batch and warms a shape that never occurs -- which is
exactly the bug this file pins down, observed on device as

    raw_sampled_token_ids: warmed [1, 3] != runtime [1, 1]

with every other entry in the call identical.
"""

import types

import pytest
import torch

from vllm_neuron.vllm.spec_decode.mtp import MTPProposer


K = 2


@pytest.fixture
def proposer():
    """A proposer reduced to what ``_build_synthetic_inputs`` reads.

    Constructed without ``__init__`` deliberately: the real one needs a
    VllmConfig, a world group and a device, none of which this shape question
    depends on.
    """
    instance = object.__new__(MTPProposer)
    instance.model = types.SimpleNamespace()
    instance.device = torch.device("cpu")
    instance.num_speculative_tokens = K
    # ``uncompiled_model`` is a property on the class; shadow what it reads.
    object.__setattr__(
        instance, "_uncompiled_for_test", types.SimpleNamespace(config=None)
    )
    return instance


def _inputs(proposer, num_tokens, num_reqs, hidden_size=16, **kwargs):
    """Call the builder with ``uncompiled_model`` stubbed to a hidden size."""
    stub = types.SimpleNamespace(config=types.SimpleNamespace(hidden_size=hidden_size))
    original = type(proposer).uncompiled_model
    type(proposer).uncompiled_model = property(lambda self: stub)
    try:
        return proposer._build_synthetic_inputs(num_tokens, num_reqs, **kwargs)
    finally:
        type(proposer).uncompiled_model = original


def test_verification_batch_gets_full_width(proposer):
    """Steady state: ``bs * (1 + K)`` tokens, ``[bs, K + 1]`` sampler output."""
    inputs = _inputs(proposer, num_tokens=3, num_reqs=1)
    assert tuple(inputs["raw_sampled_token_ids"].shape) == (1, K + 1)


def test_prefill_gets_one_column(proposer):
    """A prefill bucket is not a multiple of the width, and samples once."""
    inputs = _inputs(proposer, num_tokens=2048, num_reqs=1)
    assert tuple(inputs["raw_sampled_token_ids"].shape) == (1, 1)


def test_first_decode_after_prefill_needs_an_explicit_width(proposer):
    """The step the inference rule gets backwards.

    Full speculative token count, single sampler column. Nothing about
    ``num_tokens`` distinguishes it from a verification batch, so the caller
    that knows which step it is warming has to say.
    """
    inferred = _inputs(proposer, num_tokens=3, num_reqs=1)
    explicit = _inputs(proposer, num_tokens=3, num_reqs=1, sampler_columns=1)

    # Same token count, and the inference alone would never produce this.
    assert tuple(inferred["target_token_ids"].shape) == tuple(
        explicit["target_token_ids"].shape
    )
    assert tuple(inferred["raw_sampled_token_ids"].shape) == (1, K + 1)
    assert tuple(explicit["raw_sampled_token_ids"].shape) == (1, 1)


def test_explicit_width_overrides_the_inference_both_ways(proposer):
    """The parameter is authoritative, not merely a hint applied when unsure."""
    widened = _inputs(proposer, num_tokens=2048, num_reqs=1, sampler_columns=K + 1)
    assert tuple(widened["raw_sampled_token_ids"].shape) == (1, K + 1)


def test_the_two_decode_shapes_are_distinct_signatures(proposer):
    """They must not collapse: warming one has to leave the other uncovered.

    If they shared a signature the coverage check would pass while the graph
    still retraced, which is the failure mode the check exists to rule out.
    """
    from vllm_neuron.vllm.spec_decode.shape_coverage import signature_of

    verify = _inputs(proposer, num_tokens=3, num_reqs=1)
    first = _inputs(proposer, num_tokens=3, num_reqs=1, sampler_columns=1)
    assert signature_of(verify) != signature_of(first)
