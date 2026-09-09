# SPDX-License-Identifier: Apache-2.0
"""What each speculative method asks of the runner.

These questions used to be answered by one boolean, because one method existed
and all its answers coincided. The tests here exist to keep them *separate*:
the failure they guard against is a second method inheriting an answer that
happened to be right for the first.
"""

import pytest

from vllm_neuron.vllm.spec_decode.capabilities import (
    EAGLE3,
    MTP,
    ProposerCapabilities,
    capabilities_for,
    supported_methods,
)


def test_both_methods_are_reachable_by_name():
    assert supported_methods() == ["eagle3", "mtp"]
    assert capabilities_for("eagle3") is EAGLE3
    assert capabilities_for("mtp") is MTP


def test_an_unknown_method_is_refused_and_lists_what_exists():
    """Falling through to "no speculation" would serve, and serve wrongly.

    The operator asked for something; quietly ignoring it produces correct
    output at ordinary speed and no indication that the request was dropped.
    """
    with pytest.raises(ValueError, match="Unsupported speculative decoding"):
        capabilities_for("ngram")
    with pytest.raises(ValueError, match="eagle3"):
        capabilities_for("medusa")


def test_both_methods_draft_from_target_hidden_states():
    """The one answer the two genuinely share."""
    assert EAGLE3.needs_target_hidden_states
    assert MTP.needs_target_hidden_states


def test_only_eagle3_uses_the_auxiliary_layer_protocol():
    """MTP reads the target's own final hidden state.

    Keyed wrongly, MTP would go looking for ``set_aux_hidden_state_layers``
    on a model that has no reason to implement it.
    """
    assert EAGLE3.uses_aux_hidden_states
    assert not MTP.uses_aux_hidden_states


def test_the_hidden_state_widths_differ():
    """3H versus H -- a warmup bucket compiled at the wrong one is wasted."""
    assert EAGLE3.hidden_state_multiplier == 3
    assert MTP.hidden_state_multiplier == 1


def test_only_eagle3_targets_do_their_own_rejection_sampling():
    """This decides the arity of the target's output tuple."""
    assert EAGLE3.emits_on_device_rejection
    assert not MTP.emits_on_device_rejection


def test_async_scheduling_is_refused_for_mtp_and_allowed_for_eagle3():
    """Not a limitation to route around -- an ordering that is not implemented.

    Async scheduling advances ``num_computed_tokens`` before the rejection
    sampler has ruled. For a hybrid target, the recurrent snapshot committed by
    each forward has to be reselected to match the accepted prefix *before* the
    next forward reads it, and that ordering against a verdict which has not
    arrived is neither implemented nor tested.
    """
    assert EAGLE3.supports_async_scheduling
    assert not MTP.supports_async_scheduling


def test_capabilities_are_frozen():
    """Shared module-level singletons; mutating one would affect every reader."""
    with pytest.raises(Exception):
        MTP.supports_async_scheduling = True


def test_every_field_is_answered_by_every_method():
    """A new field must be filled in for both, not defaulted for one.

    ``ProposerCapabilities`` declares no defaults precisely so that adding a
    question forces an answer per method rather than silently giving the new
    method whatever suited the old one.
    """
    for field in ProposerCapabilities.__dataclass_fields__.values():
        assert field.default is __import__("dataclasses").MISSING, (
            f"{field.name} has a default; a new method would inherit it "
            "instead of being made to answer"
        )
