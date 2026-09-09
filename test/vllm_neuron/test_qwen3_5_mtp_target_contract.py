# SPDX-License-Identifier: Apache-2.0
"""What the target hands the MTP draft, and what it costs when nobody asks.

The predictor is conditioned on the target's **post-final-norm** hidden state
-- the same tensor ``lm_head`` consumes -- at *every* scheduled position, not
only the sampled ones. Two things therefore have to hold, and neither is
visible from the draft's own tests:

* with speculation off, the target's output is unchanged, so ordinary decoding
  pays nothing for a feature it is not using;
* with it on, the extra tensor is the right one: normalized, full width, and
  covering the whole batch rather than the sampled rows.

Returning the pre-norm activation, or the sampled rows only, would both
type-check. The first is a different function of the same shape; the second
fails only once the draft's first pass tries to populate its KV cache.
"""

import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).parent))

from test_qwen3_5_model_parity import (  # noqa: E402
    _build,
    _caches,
    _config,
    _metadata,
)


def _run(ours, config, tokens=10, sampling_positions=None):
    input_ids = torch.randint(0, config.vocab_size, (tokens,))
    positions = torch.arange(tokens, dtype=torch.int32)
    if sampling_positions is None:
        sampling_positions = torch.tensor([tokens - 1], dtype=torch.long)
    with torch.no_grad():
        return ours(
            input_ids=input_ids,
            positions=positions,
            attn_metadata=_metadata(config, tokens),
            sampling_positions=sampling_positions,
        ), input_ids, positions


# ---------------------------------------------------------------------------
# Off by default
# ---------------------------------------------------------------------------


def test_speculation_off_leaves_the_output_shape_alone():
    """A bare tensor of logits, exactly as before."""
    config, _, ours = _build()
    assert ours.return_target_hidden_states is False
    out, _, _ = _run(ours, config)
    assert torch.is_tensor(out)
    assert out.shape == (1, config.vocab_size)


def test_the_flag_is_not_inferred_from_anything():
    """It must be switched on deliberately.

    Deriving it from "a speculative config exists" would make EAGLE3 -- which
    wants a *different* tensor -- get this one as well.
    """
    config = _config()
    from vllm_neuron.model.qwen3_5.model import Qwen3_5TextForCausalLM

    assert Qwen3_5TextForCausalLM(config).return_target_hidden_states is False


# ---------------------------------------------------------------------------
# On request
# ---------------------------------------------------------------------------


def test_enabling_it_appends_the_hidden_states_to_the_output():
    config, _, ours = _build()
    ours.set_return_target_hidden_states(True)
    out, _, _ = _run(ours, config, tokens=10)
    assert isinstance(out, tuple) and len(out) == 2
    logits, hidden = out
    assert logits.shape == (1, config.vocab_size)
    assert hidden.shape == (10, config.hidden_size)


def test_the_hidden_states_cover_every_position_not_just_the_sampled_ones():
    """The draft's first pass populates its KV cache over the whole batch."""
    config, _, ours = _build()
    ours.set_return_target_hidden_states(True)
    tokens = 10
    (_, hidden), _, _ = _run(ours, config, tokens=tokens)
    assert hidden.shape[0] == tokens


def test_the_hidden_states_are_the_ones_the_head_consumes():
    """Post-final-norm, and the exact tensor logits are computed from.

    Handing the draft a pre-norm activation is the same shape and a different
    function; upstream's predictor normalizes it again with its own
    ``pre_fc_norm_hidden``, so the target's norm is not redundant.
    """
    config, _, ours = _build()
    ours.set_return_target_hidden_states(True)
    tokens = 10
    sampling_positions = torch.tensor([3, tokens - 1], dtype=torch.long)
    (logits, hidden), _, _ = _run(
        ours, config, tokens=tokens, sampling_positions=sampling_positions
    )
    # Re-deriving the logits from the returned rows must reproduce them
    # exactly: that is only true if these are the post-norm states.
    with torch.no_grad():
        recomputed = ours.lm_head(hidden[sampling_positions])
    torch.testing.assert_close(recomputed, logits, rtol=0, atol=0)


def test_the_returned_hidden_states_match_a_plain_forward():
    """Turning the flag on must not change what the model computes."""
    config, _, ours = _build()
    torch.manual_seed(5)
    tokens = 10
    input_ids = torch.randint(0, config.vocab_size, (tokens,))
    positions = torch.arange(tokens, dtype=torch.int32)

    with torch.no_grad():
        plain, _ = ours.model(
            input_ids, positions, attn_metadata=_metadata(config, tokens)
        )
        ours.bind_kv_cache(_caches(ours, config))
        ours.set_return_target_hidden_states(True)
        _, hidden = ours(
            input_ids=input_ids,
            positions=positions,
            attn_metadata=_metadata(config, tokens),
            sampling_positions=torch.tensor([tokens - 1], dtype=torch.long),
        )

    torch.testing.assert_close(hidden, plain, rtol=0, atol=0)


def test_the_flag_can_be_turned_back_off():
    config, _, ours = _build()
    ours.set_return_target_hidden_states(True)
    assert isinstance(_run(ours, config)[0], tuple)
    ours.set_return_target_hidden_states(False)
    assert torch.is_tensor(_run(ours, config)[0])


@pytest.mark.parametrize("tokens", [1, 4, 16])
def test_the_width_is_hidden_size_at_every_batch_shape(tokens):
    """H, not 3H: EAGLE3's concatenation has no counterpart here."""
    config, _, ours = _build()
    ours.set_return_target_hidden_states(True)
    (_, hidden), _, _ = _run(ours, config, tokens=tokens)
    assert hidden.shape == (tokens, config.hidden_size)
