# SPDX-License-Identifier: Apache-2.0
"""The unwarmed-shape check has to name the gap, not merely detect it.

Detecting it is what torch.compile already does, and its message -- a
torch-internal filename and a line number -- is the reason this exists.
"""

import re

import pytest
import torch

from vllm_neuron.vllm.spec_decode.shape_coverage import (
    ShapeCoverage,
    UnwarmedShapeError,
    flatten_shapes,
    signature_of,
)


def _call(tokens: int, columns: int, slots: int | None = None) -> dict:
    """The shape of an MTP draft call, reduced to what varies."""
    return dict(
        input_ids=torch.zeros(tokens, dtype=torch.int32),
        raw_sampled_token_ids=torch.zeros(4, columns, dtype=torch.int32),
        attn_metadata={
            "layers.0.self_attn": {
                "slot_mapping": torch.zeros(slots if slots is not None else tokens),
            }
        },
    )


def test_nested_metadata_is_covered():
    """A shape one dict down counts. ``slot_mapping`` lives there."""
    names = dict(flatten_shapes(_call(tokens=8, columns=3)))
    assert names["input_ids"][0] == (8,)
    assert names["attn_metadata.layers.0.self_attn.slot_mapping"][0] == (8,)


def test_signature_ignores_values():
    """Only shapes. Two calls differing in content are one warmed shape."""
    a = _call(tokens=8, columns=3)
    b = _call(tokens=8, columns=3)
    b["input_ids"].fill_(7)
    assert signature_of(a) == signature_of(b)


def test_warmed_shape_passes():
    coverage = ShapeCoverage("draft")
    coverage.record(_call(tokens=8, columns=3))
    coverage.check(_call(tokens=8, columns=3))


def test_no_warmup_recorded_stays_quiet():
    """An empty set means warmup did not run, not that every shape is wrong."""
    ShapeCoverage("draft").check(_call(tokens=8, columns=3))


def test_unwarmed_column_count_is_named():
    """The real failure: ``[bs, K+1]`` warmed, ``[bs, 1]`` at the first decode."""
    coverage = ShapeCoverage("MTP draft graph")
    coverage.record(_call(tokens=12, columns=3))

    with pytest.raises(UnwarmedShapeError) as excinfo:
        coverage.check(_call(tokens=4, columns=1))

    message = str(excinfo.value)
    assert "MTP draft graph" in message
    # Names the tensor and both shapes, so the fix does not need a bisect.
    assert re.search(r"raw_sampled_token_ids.*\[4, 3\].*\[4, 1\]", message)
    assert "input_ids" in message


def test_dtype_change_alone_is_caught():
    """Dynamo guards on dtype too, and warmup hardcodes its dtypes.

    Every extent can match while the precision does not -- a target that
    hands back float32 hidden states against a bfloat16 warmup retraces just
    as fatally, and a shape-only signature would call it covered.
    """
    coverage = ShapeCoverage("draft")
    warmed = _call(tokens=8, columns=3)
    warmed["hidden"] = torch.zeros(8, 16, dtype=torch.bfloat16)
    coverage.record(warmed)

    runtime = _call(tokens=8, columns=3)
    runtime["hidden"] = torch.zeros(8, 16, dtype=torch.float32)
    with pytest.raises(UnwarmedShapeError, match="bfloat16.*float32"):
        coverage.check(runtime)


def test_closest_warmed_shape_is_the_nearest_neighbour():
    """With several warmed shapes, the diff shown is the smallest one.

    Reporting against a distant shape would list every entry as differing and
    bury the one that matters.
    """
    coverage = ShapeCoverage("draft")
    coverage.record(_call(tokens=2048, columns=1))
    coverage.record(_call(tokens=12, columns=3))

    with pytest.raises(UnwarmedShapeError) as excinfo:
        coverage.check(_call(tokens=12, columns=3, slots=99))

    message = str(excinfo.value)
    assert "slot_mapping" in message
    # The 12/3 shape is one entry away; the 2048 shape is three.
    assert "2048" not in message
    assert message.count("differs in") == 1


def test_message_says_how_to_fix_it():
    """Relaxing the static marking is the wrong fix and the message says so."""
    coverage = ShapeCoverage("draft")
    coverage.record(_call(tokens=12, columns=3))
    with pytest.raises(UnwarmedShapeError, match="cannot be lowered to HLO"):
        coverage.check(_call(tokens=4, columns=1))
