# SPDX-License-Identifier: Apache-2.0
import importlib.util
import json
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "query_under_test", Path(__file__).parents[3] / "tools/qwen3_5/query_27b_fp8.py"
)
query = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(query)


class Stream:
    def __init__(self, choices):
        self.events = [json.dumps({"choices": [c]}) for c in choices]
    def __enter__(self):
        return iter([(f"data: {e}\n").encode() for e in self.events])
    def __exit__(self, *args):
        pass


def measure(monkeypatch, choices):
    monkeypatch.setattr(query.urllib.request, "urlopen", lambda *a, **kw: Stream(choices))
    times = iter([0.0, 1.0, 1.25])
    monkeypatch.setattr(query.time, "perf_counter", lambda: next(times))
    return query.measure_stream(8500, "model", "prompt", 2)


@pytest.mark.parametrize("choices", [
    [{"text": "a"}, {"text": "b"}],
    [{"text": "ab", "token_ids": [1, 2]}, {"text": "c"}],
    [{"text": "a", "token_ids": [True]}],
    [{"text": "a", "token_ids": [1]}],
])
def test_missing_batched_or_insufficient_ids_refuse_timing(monkeypatch, choices):
    with pytest.raises(ValueError):
        measure(monkeypatch, choices)


def test_token_without_text_still_counts_and_timestamps(monkeypatch):
    result = measure(monkeypatch, [
        {"text": "", "token_ids": [1]},
        {"text": "a", "token_ids": [2]},
        {"text": "", "finish_reason": "length"},
    ])
    assert result == ("a", 1.0, 0.25, 2, 2)
