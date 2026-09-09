# SPDX-License-Identifier: Apache-2.0
"""What a speculative proposer needs from the runner, stated as data.

The runner used to ask ``method == "eagle3"`` in eight places, each answering a
different question: does a drafter exist, does the target have to return hidden
states, are those hidden states three concatenated auxiliary layers or one
final one, may async scheduling be used. For one method those all had the same
answer, so one flag served. For two they do not.

MTP wants the target's hidden states (like EAGLE3) but not its auxiliary layers
(unlike EAGLE3), and cannot use async scheduling yet (unlike EAGLE3). Adding a
second flag alongside the first would leave the reader to work out which of the
eight sites each governs. So each question is a named field, and each method
answers all of them in one place.

EAGLE3's row records the behavior it already had; it is not re-validated here.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ProposerCapabilities:
    """One speculative method's requirements on the target and the runner."""

    #: ``speculative_config.method`` this describes.
    method: str

    #: The target's forward must return hidden states alongside its logits,
    #: because the draft is conditioned on them. True for every method that
    #: drafts from the target's activations rather than from tokens alone.
    needs_target_hidden_states: bool

    #: Those hidden states are the concatenation of several *auxiliary* layer
    #: outputs, selected by ``supports_eagle3``'s aux-layer protocol, rather
    #: than the target's own final hidden state. EAGLE3 only.
    uses_aux_hidden_states: bool

    #: Width of the hidden states the target returns, as a multiple of
    #: ``hidden_size``. Three for EAGLE3's concatenated aux layers; one for a
    #: method that reads the final hidden state directly.
    hidden_state_multiplier: int

    #: Whether the *target*'s compiled graph performs rejection sampling and
    #: emits the accepted token itself. EAGLE3's target does, which is why its
    #: output is a four-tuple whenever drafts are present. A target without
    #: that path returns one element fewer and the runner's host-side
    #: ``RejectionSampler`` does the work instead -- so this decides how the
    #: model output is unpacked, and unpacking it wrongly is a shape error at
    #: the first speculative step rather than anything subtle.
    emits_on_device_rejection: bool

    #: Whether async scheduling is implemented for this method. When false the
    #: runner refuses the combination at startup rather than producing wrong
    #: state: async scheduling advances ``num_computed_tokens`` before the
    #: rejection sampler's verdict is known, so anything the method commits
    #: per step has to be ordered against that, and for a recurrent target
    #: that ordering is not yet implemented or tested.
    supports_async_scheduling: bool


#: EAGLE3: drafts from three concatenated auxiliary hidden states.
EAGLE3 = ProposerCapabilities(
    method="eagle3",
    needs_target_hidden_states=True,
    uses_aux_hidden_states=True,
    hidden_state_multiplier=3,
    emits_on_device_rejection=True,
    supports_async_scheduling=True,
)

#: MTP: drafts from the target's own final (post-norm) hidden state -- the same
#: tensor that feeds the target's ``lm_head``. One layer, one width, and no
#: auxiliary-layer protocol at all.
MTP = ProposerCapabilities(
    method="mtp",
    needs_target_hidden_states=True,
    uses_aux_hidden_states=False,
    hidden_state_multiplier=1,
    # The Qwen3.5 target has no on-device rejection sampler, so the runner's
    # host-side RejectionSampler rules on the drafts and the target's output
    # carries one element fewer.
    emits_on_device_rejection=False,
    # Deliberately refused for now. See the field's docstring: for a hybrid
    # target the recurrent state committed on each step has to be ordered
    # against the sampler's verdict, and async scheduling breaks that
    # ordering. Refusing is the honest state -- the alternative is silently
    # committing state for tokens that were rejected.
    supports_async_scheduling=False,
)

_BY_METHOD = {caps.method: caps for caps in (EAGLE3, MTP)}


def capabilities_for(method: str) -> ProposerCapabilities:
    """Look up a method, or say which ones exist.

    Raising here rather than returning ``None`` is deliberate: an unknown
    method must not fall through to "no speculation", which would serve
    correctly and quietly ignore what the operator asked for.
    """
    try:
        return _BY_METHOD[method]
    except KeyError:
        raise ValueError(
            f"Unsupported speculative decoding method: {method!r}. "
            f"Implemented on this backend: {sorted(_BY_METHOD)}."
        ) from None


def supported_methods() -> list[str]:
    return sorted(_BY_METHOD)
