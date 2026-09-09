# SPDX-License-Identifier: Apache-2.0
"""Which prefill path attention takes, and why it may not be inferred.

``forward_prefill`` has two implementations. The single-shot one attends over
the tokens it was handed; the cached one gathers the whole addressable context
and masks by absolute position. Handed prior context, the first is not slower
or approximate -- it is wrong, and wrong without any symptom, because attending
to a suffix of a prompt still produces fluent text.

Only chunked prefill reaches this today: prefix caching is refused at startup
for an unrelated reason (the recurrent state cannot be shared between
requests). The predicate still accounts for both, and the test below says why.

So the choice is tested as a *decision*, separately from
``test_qwen3_5_cached_prefill.py``, which tests that the cached kernel computes
the right numbers once chosen.
"""

from vllm_neuron.model.qwen3_5.config import Qwen3_5TextConfig


class _NeuronConfigStub:
    def __init__(self, kv_segment_size_buckets=None):
        self.kv_segment_size_buckets = kv_segment_size_buckets


def _config(*, prefix_caching=False, segment_buckets=None):
    config = Qwen3_5TextConfig(
        neuron_config=_NeuronConfigStub(kv_segment_size_buckets=segment_buckets)
    )
    config.prefix_caching = prefix_caching
    return config


# ---------------------------------------------------------------------------
# The predicate itself
# ---------------------------------------------------------------------------


def test_single_shot_when_neither_feature_is_on():
    assert _config().has_cached_prefill_context is False


def test_chunked_prefill_selects_the_cached_path():
    """Chunk n's context is chunks 0..n-1, which exist only in the cache."""
    assert _config(segment_buckets=[2048]).has_cached_prefill_context is True


def test_prefix_caching_would_select_the_cached_path_if_it_were_allowed():
    """An invariant kept deliberately past the point of being reachable.

    The factory now **refuses** prefix caching outright -- a prefix hit shares
    full-attention KV between requests but not the per-request GatedDeltaNet
    state, so the layer kinds would disagree about how much history exists
    (see ``test_factory.py::test_prefix_caching_is_refused_at_startup``).

    This property is kept answering "yes" anyway, because the refusal is a
    policy about a feature that is not yet safe while the property is a
    correctness statement about what attention must read. If the policy is
    lifted once aligned state pages exist, attention is already right rather
    than silently attending to a fraction of the prompt.
    """
    assert _config(prefix_caching=True).has_cached_prefill_context is True


def test_either_feature_is_sufficient_and_neither_is_necessary():
    """Holds for the property regardless of which features are *permitted*."""
    for prefix_caching in (False, True):
        for buckets in (None, [], [1024]):
            expected = prefix_caching or bool(buckets)
            config = _config(prefix_caching=prefix_caching, segment_buckets=buckets)
            assert config.has_cached_prefill_context is expected


def test_empty_bucket_list_is_single_shot_not_chunked():
    """``[]`` is how "no segmentation" arrives from some call sites."""
    assert _config(segment_buckets=[]).has_cached_prefill_context is False


def test_absent_neuron_config_is_single_shot():
    """CPU construction, tooling and oracle tests pass no neuron_config."""
    config = Qwen3_5TextConfig(neuron_config=None)
    assert config.has_cached_prefill_context is False


# ---------------------------------------------------------------------------
# The predicate is static
# ---------------------------------------------------------------------------


def test_predicate_is_a_plain_bool_not_a_tensor():
    """A tensor here would be a data-dependent branch, which Dynamo refuses.

    The cached path is correct with or without prior context -- it masks rather
    than slices -- which is exactly what lets one compile-time answer serve
    every request in the graph.
    """
    for config in (_config(), _config(prefix_caching=True)):
        assert isinstance(config.has_cached_prefill_context, bool)


def test_attention_resolves_the_predicate_once_at_construction():
    """Read at ``__init__``, not per forward, so warmup and runtime agree."""
    from vllm_neuron.model.qwen3_5.model import Qwen3_5Attention

    assert "reads_cache_on_prefill" in Qwen3_5Attention.__init__.__code__.co_names
