# SPDX-License-Identifier: Apache-2.0
"""Compact KV allocation must yield when speculative decoding is on.

The two are individually correct and wrong together: on device, with
everything greedy, the target under compact reproduces the non-speculative
baseline exactly and MTP without compact reproduces it exactly, but the two
combined diverge at the first sampled token. The served text stays fluent, so
nothing looks broken -- which is why this needs a test rather than a comment.

The gate is a few lines inside a long `initialize_kv_cache`, easy to drop in a
future merge from the branch that introduced compact allocation. What is
pinned here is the decision, not the implementation: compact off when a
drafter is present, on when there is not.
"""

import ast
import inspect
from pathlib import Path

import pytest

RUNNER = (
    Path(__file__).resolve().parents[4]
    / "vllm_neuron"
    / "vllm"
    / "worker"
    / "neuron_model_runner.py"
)


def _compact_gate_source() -> str:
    """The region of `initialize_kv_cache` that decides `compact_tensors`."""
    tree = ast.parse(RUNNER.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "initialize_kv_cache":
            return ast.get_source_segment(RUNNER.read_text(), node) or ""
    raise AssertionError("initialize_kv_cache not found")


@pytest.fixture(scope="module")
def gate() -> str:
    return _compact_gate_source()


def test_drafter_disables_compact(gate: str):
    """The interlock exists and keys off the drafter, not off a config flag.

    A config flag could be absent while a drafter is still installed; the
    drafter is the thing whose presence actually means draft graphs will run.
    """
    assert "compact_tensors and self.drafter is not None" in gate
    # It disables rather than raises: speculative decoding must stay usable.
    assert "compact_tensors = False" in gate


def test_the_interlock_precedes_the_allocation(gate: str):
    """Order matters -- disabling after the pool is sized would do nothing."""
    disable = gate.index("compact_tensors and self.drafter is not None")
    allocate = gate.index("layer_compact_bytes = {")
    assert disable < allocate


def test_non_speculative_serving_still_gets_compact(gate: str):
    """The optimization is not simply removed.

    Guards against a future "fix" that drops compact allocation altogether,
    which would silently cost every non-speculative deployment the win it was
    merged for (31.20 ms/token against 33.58 on Qwen3.5-0.8B at TP=4).
    """
    assert 'getattr(self.model, "requires_compact_kv_cache_tensors", False)' in gate
    assert "_CompactKVBlockMapper" in gate


def test_the_warning_says_what_and_why():
    """A silent downgrade is its own trap; the log has to name the cause."""
    text = RUNNER.read_text()
    assert "Compact KV cache disabled" in text
    index = text.index("Compact KV cache disabled")
    message = text[index : index + 400]
    assert "speculative" in message
    # Naming the consequence, since "disabled" alone reads as merely slower.
    assert "silently changes the sampled tokens" in message


def test_runner_still_imports():
    """The edit is inside a 9000-line file; make sure it still parses."""
    from vllm_neuron.vllm.worker import neuron_model_runner

    assert inspect.isclass(neuron_model_runner.NeuronModelRunner)
