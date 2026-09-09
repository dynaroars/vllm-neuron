# SPDX-License-Identifier: Apache-2.0
"""Rolling recurrent state back to the accepted prefix of a verified step.

This is the one part of speculative decoding that a hybrid model cannot
inherit from a paged one. When the target verifies ``K+1`` candidate tokens in
a single forward:

* **full attention** needs nothing. A rejected token's key and value sit in a
  slot the next step overwrites, and until it does the causal mask hides them;
* **the recurrence** has no mask. Every candidate the delta rule walked over
  has already folded itself into the state the next step resumes from, and the
  rule is not invertible, so the state cannot be walked back afterwards.

Accepting two of five candidates therefore leaves every GatedDeltaNet layer
three tokens ahead of the truth, and nothing downstream can tell: decoding
continues fluently from a state conditioned on tokens the model rejected.

So the assertion throughout this file is the same one, and it is the strongest
available: **verify-then-commit must equal ordinary decoding of the accepted
tokens alone.** That is the MTP-versus-no-MTP criterion at the level of a
single layer's state.
"""

import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).parent))

from test_qwen3_5_paged_state import _config, _layer, _metadata  # noqa: E402


def _decode_step(layer, tokens, slots, cached_seq_len):
    """One paged forward over ``tokens`` (``[B, T, hidden]``) as decode."""
    meta = _metadata(slots, cached_seq_len=cached_seq_len)
    flat = tokens.reshape(-1, tokens.shape[-1])
    with torch.no_grad():
        layer.forward_paged(flat, meta, is_decode=True)


def _state_of(layer, slot):
    return (
        layer.conv_state_cache[slot].clone(),
        layer.recurrent_state_cache[slot].clone(),
    )


def _fresh(config, num_slots=4, capture=False, max_batch=2, max_candidates=5):
    layer = _layer(config, num_slots=num_slots)
    if capture:
        # Enabled after the caches are bound, because the scratch follows
        # their device and dtype -- and because the compiled graph writes into
        # it in place rather than returning it, so it has to exist first.
        layer.enable_prefix_state_capture(
            True, max_batch=max_batch, max_candidates=max_candidates
        )
    return layer


# ---------------------------------------------------------------------------
# The core equivalence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("accepted", [1, 2, 3, 4, 5])
def test_committed_state_equals_decoding_only_the_accepted_tokens(accepted):
    """The whole point, at every acceptance count from none to all."""
    config = _config()
    torch.manual_seed(4)
    candidates = 5
    tokens = torch.randn(1, candidates, config.hidden_size)

    # Path A: verify all five candidates in one step, then commit to
    # `accepted`.
    verified = _fresh(config, capture=True, max_candidates=candidates)
    _decode_step(verified, tokens, slots=[1], cached_seq_len=0)
    assert verified.commit_verified_state(torch.tensor([accepted]))
    got = _state_of(verified, 1)

    # Path B: ordinary decoding of just the accepted tokens, one at a time --
    # the state the engine would have reached without speculating at all.
    plain = _fresh(config)
    for step in range(accepted):
        _decode_step(
            plain,
            tokens[:, step : step + 1],
            slots=[1],
            cached_seq_len=step,
        )
    expected = _state_of(plain, 1)

    torch.testing.assert_close(got[0], expected[0], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(got[1], expected[1], rtol=1e-5, atol=1e-5)


def test_without_the_commit_the_state_is_wrong_and_says_nothing():
    """Negative control: this is the bug the commit exists to prevent.

    The un-committed state is finite, plausible, and simply conditioned on two
    tokens the model rejected. If this assertion ever fails -- if verifying
    five and accepting three left the same state as decoding three -- then the
    commit is unnecessary and so is this file.
    """
    config = _config()
    torch.manual_seed(4)
    tokens = torch.randn(1, 5, config.hidden_size)

    uncommitted = _fresh(config, capture=True, max_candidates=5)
    _decode_step(uncommitted, tokens, slots=[1], cached_seq_len=0)
    without = _state_of(uncommitted, 1)  # no commit

    plain = _fresh(config)
    for step in range(3):
        _decode_step(plain, tokens[:, step : step + 1], slots=[1], cached_seq_len=step)
    expected = _state_of(plain, 1)

    assert torch.isfinite(without[1]).all()
    assert not torch.allclose(without[1], expected[1], rtol=1e-3, atol=1e-3)


def test_full_acceptance_needs_no_rollback():
    """Accepting every candidate must leave the optimistic state untouched."""
    config = _config()
    torch.manual_seed(9)
    tokens = torch.randn(1, 4, config.hidden_size)

    layer = _fresh(config, capture=True, max_candidates=4)
    _decode_step(layer, tokens, slots=[1], cached_seq_len=0)
    before = _state_of(layer, 1)
    layer.commit_verified_state(torch.tensor([4]))
    after = _state_of(layer, 1)

    torch.testing.assert_close(after[0], before[0], rtol=0, atol=0)
    torch.testing.assert_close(after[1], before[1], rtol=0, atol=0)


def test_the_commit_composes_across_steps():
    """Two verified steps, each partially accepted, must still track decoding.

    A single rollback could be right by accident; the state a rollback leaves
    behind has to be a valid starting point for the *next* verification.
    """
    config = _config()
    torch.manual_seed(21)
    first = torch.randn(1, 4, config.hidden_size)
    second = torch.randn(1, 4, config.hidden_size)

    layer = _fresh(config, capture=True, max_candidates=4)
    _decode_step(layer, first, slots=[1], cached_seq_len=0)
    layer.commit_verified_state(torch.tensor([2]))
    _decode_step(layer, second, slots=[1], cached_seq_len=2)
    layer.commit_verified_state(torch.tensor([3]))
    got = _state_of(layer, 1)

    accepted = torch.cat([first[:, :2], second[:, :3]], dim=1)
    plain = _fresh(config)
    for step in range(accepted.shape[1]):
        _decode_step(
            plain, accepted[:, step : step + 1], slots=[1], cached_seq_len=step
        )
    expected = _state_of(plain, 1)

    torch.testing.assert_close(got[0], expected[0], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(got[1], expected[1], rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# Several requests
# ---------------------------------------------------------------------------


def test_each_request_is_rolled_back_to_its_own_accepted_length():
    """Acceptance is per request; one verdict must not leak into another."""
    config = _config()
    torch.manual_seed(13)
    candidates = 4
    tokens = torch.randn(2, candidates, config.hidden_size)
    lengths = [1, 3]

    layer = _fresh(config, capture=True, max_candidates=candidates)
    _decode_step(layer, tokens, slots=[1, 2], cached_seq_len=0)
    layer.commit_verified_state(torch.tensor(lengths))

    for row, (slot, accepted) in enumerate(zip([1, 2], lengths)):
        plain = _fresh(config)
        for step in range(accepted):
            _decode_step(
                plain,
                tokens[row : row + 1, step : step + 1],
                slots=[slot],
                cached_seq_len=step,
            )
        expected = _state_of(plain, slot)
        got = _state_of(layer, slot)
        torch.testing.assert_close(got[0], expected[0], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(got[1], expected[1], rtol=1e-5, atol=1e-5)


def test_a_verdict_shorter_than_the_batch_pads_to_full_acceptance():
    """Batch-padding rows are not real requests and keep what they had.

    They address the allocator's reserved null page, so their state is never
    read; making every caller reconstruct the padded width would be a worse
    contract than padding here.
    """
    config = _config()
    torch.manual_seed(2)
    tokens = torch.randn(2, 3, config.hidden_size)

    layer = _fresh(config, capture=True, max_candidates=3)
    _decode_step(layer, tokens, slots=[1, 2], cached_seq_len=0)
    optimistic_row_two = _state_of(layer, 2)
    # Only one real request's verdict supplied.
    layer.commit_verified_state(torch.tensor([1]))
    after_row_two = _state_of(layer, 2)

    torch.testing.assert_close(after_row_two[1], optimistic_row_two[1], rtol=0, atol=0)


def test_a_verdict_longer_than_the_batch_is_refused():
    config = _config()
    tokens = torch.randn(1, 3, config.hidden_size)
    layer = _fresh(config, capture=True, max_candidates=3)
    _decode_step(layer, tokens, slots=[1], cached_seq_len=0)
    with pytest.raises(ValueError, match="same batch order"):
        layer.commit_verified_state(torch.tensor([1, 1, 1, 1, 1]))


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------


def test_capture_is_off_by_default_and_commit_is_then_a_no_op():
    """Ordinary decoding must not pay for this, or be changed by it."""
    config = _config()
    layer = _fresh(config)
    assert layer.capture_prefix_states is False
    tokens = torch.randn(1, 3, config.hidden_size)
    _decode_step(layer, tokens, slots=[1], cached_seq_len=0)
    before = _state_of(layer, 1)
    assert layer.commit_verified_state(torch.tensor([1])) is False
    after = _state_of(layer, 1)
    torch.testing.assert_close(after[1], before[1], rtol=0, atol=0)


def test_committing_the_same_verdict_twice_is_idempotent():
    """The scratch persists, so a repeat commit re-selects the same state.

    The earlier design consumed the capture so a second commit could not
    re-apply a rollback. A preallocated scratch cannot do that without a
    Python side effect from inside the traced forward -- which is what had to
    go -- so the contract moved to the caller instead: the runner commits once
    per verification step.

    What is worth pinning is that the weaker contract is still safe. Selecting
    the same accepted prefix again writes the same state, so a duplicate
    commit is a no-op rather than a compounding rollback.
    """
    config = _config()
    torch.manual_seed(6)
    tokens = torch.randn(1, 4, config.hidden_size)
    layer = _fresh(config, capture=True, max_candidates=4)
    _decode_step(layer, tokens, slots=[1], cached_seq_len=0)
    assert layer.commit_verified_state(torch.tensor([2])) is True
    once = _state_of(layer, 1)
    assert layer.commit_verified_state(torch.tensor([2])) is True
    twice = _state_of(layer, 1)
    torch.testing.assert_close(twice[0], once[0], rtol=0, atol=0)
    torch.testing.assert_close(twice[1], once[1], rtol=0, atol=0)


def test_a_single_token_step_captures_nothing():
    """Non-speculative decode has one candidate and nothing to choose."""
    config = _config()
    layer = _fresh(config, capture=True, max_candidates=3)
    tokens = torch.randn(1, 1, config.hidden_size)
    before = _state_of(layer, 1)
    _decode_step(layer, tokens, slots=[1], cached_seq_len=0)
    # The scratch is untouched, so a commit rolls the state to the state
    # after 1 token -- which is where the step already left it.
    layer.commit_verified_state(torch.tensor([1]))
    after = _state_of(layer, 1)
    assert not torch.allclose(after[1], before[1])


def test_disabling_capture_drops_a_pending_commit():
    """Otherwise a stale capture could be applied a step later."""
    config = _config()
    layer = _fresh(config, capture=True, max_candidates=3)
    _decode_step(layer, torch.randn(1, 3, config.hidden_size), [1], 0)
    assert layer._spec_recurrent_scratch is not None
    layer.enable_prefix_state_capture(False)
    assert layer._spec_recurrent_scratch is None
    assert layer.commit_verified_state(torch.tensor([1])) is False


def test_the_commit_writes_to_the_rows_the_forward_wrote():
    """Keyed by the state index the verification forward used.

    The batch can be reordered between the forward and the verdict, so the
    rows are captured alongside the states rather than re-derived from
    whatever the batch looks like at commit time.
    """
    config = _config()
    torch.manual_seed(31)
    tokens = torch.randn(1, 4, config.hidden_size)
    layer = _fresh(config, capture=True, max_candidates=4)
    _decode_step(layer, tokens, slots=[3], cached_seq_len=0)
    untouched = _state_of(layer, 1)
    layer.commit_verified_state(torch.tensor([2]))
    # Slot 3 moved; slot 1 did not.
    assert not torch.allclose(
        _state_of(layer, 3)[1], torch.zeros_like(_state_of(layer, 3)[1])
    )
    torch.testing.assert_close(_state_of(layer, 1)[1], untouched[1], rtol=0, atol=0)


# ---------------------------------------------------------------------------
# The captured tensors themselves
# ---------------------------------------------------------------------------


def test_prefix_states_are_one_per_candidate_and_no_more():
    """Bounded scratch: T states, not a growing history."""
    config = _config()
    candidates = 4
    layer = _fresh(config, capture=True, max_candidates=candidates)
    _decode_step(layer, torch.randn(1, candidates, config.hidden_size), [1], 0)
    scratch = layer._spec_recurrent_scratch
    assert scratch.shape[1] == candidates
    assert scratch.shape[0] == 2  # max_batch, fixed at allocation


def test_the_conv_candidates_are_slices_of_one_window():
    """No per-candidate copy of the convolution window.

    The conv state after n tokens is ``window[..., n : n + kernel-1]``, so the
    buffer is ``kernel-1 + T`` columns wide however many candidates there are.
    """
    config = _config()
    candidates = 4
    layer = _fresh(config, capture=True, max_candidates=candidates)
    _decode_step(layer, torch.randn(1, candidates, config.hidden_size), [1], 0)
    expected_width = (config.linear_conv_kernel_dim - 1) + candidates
    assert layer._spec_conv_scratch.shape[-1] == expected_width


def test_the_last_prefix_state_is_the_state_that_was_written():
    """Sanity: the optimistic write is the final candidate's state."""
    config = _config()
    torch.manual_seed(17)
    candidates = 4
    layer = _fresh(config, capture=True, max_candidates=candidates)
    _decode_step(layer, torch.randn(1, candidates, config.hidden_size), [1], 0)
    written = layer.recurrent_state_cache[1]
    torch.testing.assert_close(
        layer._spec_recurrent_scratch[0, -1].to(written.dtype),
        written,
        rtol=0,
        atol=0,
    )
