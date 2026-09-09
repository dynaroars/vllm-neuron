# SPDX-License-Identifier: Apache-2.0
"""The prefix-state capture has to survive tracing, not just run on CPU.

``test_qwen3_5_spec_state_commit.py`` proves the mechanism is *correct* by
calling it in eager Python. That says nothing about whether it works inside a
compiled graph, and the whole model is compiled with ``fullgraph=True`` on this
backend -- so a capture implemented as a Python side effect on a module
attribute could be right in eager mode and useless (or fatal) once traced,
because the attribute would hold trace-time proxies rather than runtime
tensors.

This file pins the property that actually matters for serving: after a
*compiled* forward, the pending capture holds real tensors, and committing
against it still produces the state that ordinary decoding would.

``aot_eager`` is the backend, not the Neuron one: it exercises Dynamo's
tracing and its side-effect replay, which is the part in question, without
needing a device or a compiler.
"""

import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).parent))

from test_qwen3_5_paged_state import _config, _layer, _metadata  # noqa: E402


def _decode(layer, tokens, slots, cached_seq_len, compiled=None):
    meta = _metadata(slots, cached_seq_len=cached_seq_len)
    flat = tokens.reshape(-1, tokens.shape[-1])
    runner = compiled if compiled is not None else layer.forward_paged
    with torch.no_grad():
        runner(flat, meta, True) if compiled is not None else runner(
            flat, meta, is_decode=True
        )


@pytest.fixture(autouse=True)
def _reset_dynamo():
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


def _compiled_layer(config):
    layer = _layer(config)
    layer.enable_prefix_state_capture(True)
    compiled = torch.compile(
        layer.forward_paged, backend="aot_eager", fullgraph=True
    )
    return layer, compiled


def test_a_compiled_verification_step_leaves_a_usable_capture():
    """The capture must exist and hold real tensors after a traced forward.

    If Dynamo baked trace-time proxies into the attribute instead of replaying
    the assignment with the graph's real outputs, this is where it shows: the
    attribute would be absent, or hold something that is not a tensor.
    """
    config = _config()
    torch.manual_seed(4)
    layer, compiled = _compiled_layer(config)
    tokens = torch.randn(1, 4, config.hidden_size)

    _decode(layer, tokens, [1], 0, compiled=compiled)

    pending = layer._pending_verification
    assert pending is not None, (
        "no capture after a compiled verification step -- the attribute "
        "assignment did not survive tracing"
    )
    index, prefix = pending
    assert torch.is_tensor(index)
    assert torch.is_tensor(prefix.recurrent_states)
    assert torch.is_tensor(prefix.conv_window)
    assert prefix.num_candidates == 4
    # Real tensors, not fake/meta proxies.
    assert not prefix.recurrent_states.is_meta
    assert torch.isfinite(prefix.recurrent_states).all()


def test_committing_after_a_compiled_step_matches_ordinary_decoding():
    """The end-to-end property, with the forward compiled.

    Same assertion as the eager test -- verify-then-commit equals decoding the
    accepted tokens alone -- but the verification forward goes through Dynamo.
    """
    config = _config()
    torch.manual_seed(4)
    accepted = 2
    tokens = torch.randn(1, 5, config.hidden_size)

    layer, compiled = _compiled_layer(config)
    _decode(layer, tokens, [1], 0, compiled=compiled)
    assert layer.commit_verified_state(torch.tensor([accepted])) is True
    got = (
        layer.conv_state_cache[1].clone(),
        layer.recurrent_state_cache[1].clone(),
    )

    plain = _layer(config)
    for step in range(accepted):
        _decode(plain, tokens[:, step : step + 1], [1], step)
    expected = (
        plain.conv_state_cache[1].clone(),
        plain.recurrent_state_cache[1].clone(),
    )

    torch.testing.assert_close(got[0], expected[0], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(got[1], expected[1], rtol=1e-5, atol=1e-5)


def test_a_compiled_single_token_step_captures_nothing():
    """Ordinary decode must not pay for the capture, compiled or not."""
    config = _config()
    layer, compiled = _compiled_layer(config)
    _decode(layer, torch.randn(1, 1, config.hidden_size), [1], 0, compiled=compiled)
    assert layer._pending_verification is None


def test_capture_off_traces_without_the_extra_outputs():
    """The no-speculation graph must be unchanged.

    Compiling with capture off has to keep working and leave no capture, or
    ordinary serving inherits a graph shaped by a feature it is not using.
    """
    config = _config()
    layer = _layer(config)
    assert layer.capture_prefix_states is False
    compiled = torch.compile(
        layer.forward_paged, backend="aot_eager", fullgraph=True
    )
    _decode(layer, torch.randn(1, 3, config.hidden_size), [1], 0, compiled=compiled)
    assert layer._pending_verification is None
