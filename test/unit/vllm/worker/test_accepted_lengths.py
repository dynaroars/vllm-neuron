# SPDX-License-Identifier: Apache-2.0
"""Reading the accepted-prefix length out of the sampler's output.

The recurrent state rollback is only as good as the verdict it is given, and
that verdict arrives in two different shapes: a list of lists from the
host-side rejection sampler, and a padded tensor with ``-1`` for rejected
entries from an on-device one. Both encode the same thing -- the length of the
accepted run -- and misreading either would roll the state back to the wrong
token while looking entirely reasonable.

``_accepted_lengths`` is a staticmethod so it can be tested without building a
runner, which needs a device, a process group and a compiled model.
"""

import torch

from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

lengths = NeuronModelRunner._accepted_lengths


# ---------------------------------------------------------------------------
# Nothing to do
# ---------------------------------------------------------------------------


def test_no_output_is_nothing_to_commit():
    assert lengths([]) is None
    assert lengths(torch.empty(0)) is None


def test_one_token_per_request_means_no_speculation_ran():
    """A non-speculative step verified a single candidate: no prefix to pick.

    Returning ``1`` here instead of ``None`` would be harmless but would make
    every ordinary decode step do a pointless rollback pass over 48 layers.
    """
    assert lengths([[5], [7], [9]]) is None
    assert lengths(torch.tensor([5, 7, 9])) is None


# ---------------------------------------------------------------------------
# The host-side sampler: rejected entries are dropped
# ---------------------------------------------------------------------------


def test_a_list_output_counts_the_surviving_tokens():
    got = lengths([[1, 2, 3], [4], [5, 6]])
    torch.testing.assert_close(got, torch.tensor([3, 1, 2]))


def test_partial_and_full_acceptance_in_one_batch():
    got = lengths([[1, 2, 3, 4, 5], [1]])
    torch.testing.assert_close(got, torch.tensor([5, 1]))


def test_an_empty_request_row_floors_at_one():
    """Rejection sampling always keeps the correction token.

    An empty row would index ``accepted - 1 == -1`` and silently select the
    *last* candidate -- the exact state the rollback exists to discard.
    """
    got = lengths([[1, 2], []])
    torch.testing.assert_close(got, torch.tensor([2, 1]))


# ---------------------------------------------------------------------------
# The device-side sampler: rejected entries are -1
# ---------------------------------------------------------------------------


def test_a_tensor_output_counts_non_negative_entries():
    output = torch.tensor([[10, 11, 12], [13, -1, -1], [14, 15, -1]])
    torch.testing.assert_close(lengths(output), torch.tensor([3, 1, 2]))


def test_an_all_rejected_row_floors_at_one():
    output = torch.tensor([[-1, -1], [7, 8]])
    torch.testing.assert_close(lengths(output), torch.tensor([1, 2]))


def test_token_id_zero_is_accepted_not_rejected():
    """``0`` is a legal token id; only ``-1`` marks a rejection.

    Two accepted tokens here, both of them zero. Counting truthiness rather
    than sign would score this row as *nothing* accepted, floor it to one, and
    roll the state back a token too far -- losing a token the model actually
    committed to, with no error.
    """
    output = torch.tensor([[0, 0, -1]])
    torch.testing.assert_close(lengths(output), torch.tensor([2]))


def test_the_result_is_on_the_host_and_integral():
    """It indexes a scratch buffer, so it has to be a long on CPU."""
    got = lengths(torch.tensor([[1, 2, -1], [3, -1, -1]]))
    assert got.dtype == torch.long
    assert got.device.type == "cpu"


def test_one_length_per_request_row():
    output = torch.tensor([[1, 2, -1], [3, -1, -1], [4, 5, 6]])
    assert lengths(output).shape == (3,)
