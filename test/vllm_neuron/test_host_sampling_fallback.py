# SPDX-License-Identifier: Apache-2.0
"""Requests on-device sampling cannot serve are sampled by vLLM's host sampler.

The on-device sampler receives temperature, top-k and top-p and nothing else.
Penalties, min-p, logit bias, allowed/bad tokens, min-tokens, seeds and the
logprobs of the emitted token used to be dropped without a word. These tests
pin the rule that routes such requests to the host, the routing in
``NeuronModelRunner._sample``, and the decode lookahead declining to run ahead
of them.
"""

import dataclasses
import logging
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from vllm import SamplingParams  # noqa: E402
from vllm.v1.sample.metadata import SamplingMetadata  # noqa: E402
from vllm.v1.sample.sampler import Sampler  # noqa: E402

from vllm_neuron.vllm.worker.host_sampling import host_sampling_reasons  # noqa: E402
from vllm_neuron.vllm.worker.neuron_model_runner import (  # noqa: E402
    NeuronModelRunner,
    _pin_sampler_to_host,
)

DEFAULT = dict(temperature=1.0, top_k=20, top_p=0.95)


# -- the rule ------------------------------------------------------------------


@pytest.mark.parametrize(
    "params",
    [
        SamplingParams(**DEFAULT),
        SamplingParams(temperature=0.0),
        SamplingParams(temperature=0.0, top_k=-1),  # greedy: top-k is irrelevant
        SamplingParams(temperature=0.7, top_k=256, top_p=0.8),
        SamplingParams(**DEFAULT, presence_penalty=0.0, frequency_penalty=0.0),
        SamplingParams(**DEFAULT, stop=["\n\n"], max_tokens=7, ignore_eos=True),
    ],
)
def test_what_the_device_samples_exactly_stays_on_the_device(params):
    assert host_sampling_reasons(params, max_top_k=256) == ()


@pytest.mark.parametrize(
    "overrides, reason",
    [
        (dict(repetition_penalty=1.1), "repetition_penalty"),
        (dict(presence_penalty=0.5), "presence_penalty"),
        (dict(frequency_penalty=-0.5), "frequency_penalty"),
        (dict(min_p=0.05), "min_p"),
        (dict(logit_bias={11: -100.0}), "logit_bias"),
        (dict(allowed_token_ids=[1, 2, 3]), "allowed_token_ids"),
        (dict(bad_words=["foo"]), "bad_words"),
        (dict(min_tokens=4), "min_tokens"),
        (dict(seed=1234), "seed"),
        (dict(logprobs=0), "logprobs"),
        (dict(logprobs=5), "logprobs"),
        (dict(top_k=-1), "top_k beyond the on-device candidate cap (256)"),
        (dict(top_k=0), "top_k beyond the on-device candidate cap (256)"),
        (dict(top_k=257), "top_k beyond the on-device candidate cap (256)"),
    ],
)
def test_each_feature_the_device_lacks_sends_the_request_to_the_host(overrides, reason):
    params = SamplingParams(**{**DEFAULT, **overrides})
    assert reason in host_sampling_reasons(params, max_top_k=256)


def test_penalties_apply_to_greedy_requests_too():
    params = SamplingParams(temperature=0.0, repetition_penalty=1.3)
    assert host_sampling_reasons(params, max_top_k=256) == ("repetition_penalty",)


def test_a_greedy_only_device_sampler_cannot_serve_a_temperature():
    params = SamplingParams(**DEFAULT)
    assert host_sampling_reasons(params, 256, device_greedy_only=True)
    greedy = SamplingParams(temperature=0.0)
    assert host_sampling_reasons(greedy, 256, device_greedy_only=True) == ()


def test_custom_logits_processors_send_every_request_to_the_host():
    reasons = host_sampling_reasons(SamplingParams(**DEFAULT), 256, custom_logits_processors=True)
    assert reasons == ("custom logits processors",)


def test_no_params_means_nothing_to_apply():
    assert host_sampling_reasons(None, 256) == ()


# -- routing in _sample ----------------------------------------------------------


class _Runner:
    """Duck-typed ``self`` for ``NeuronModelRunner._sample`` with on-device sampling."""

    _sample = NeuronModelRunner._sample
    _host_sampling_rows = NeuronModelRunner._host_sampling_rows
    host_sampling_reasons = NeuronModelRunner.host_sampling_reasons
    _logits_for_host_sampler = NeuronModelRunner._logits_for_host_sampler
    _sampling_metadata_on = NeuronModelRunner._sampling_metadata_on
    _generators_on = NeuronModelRunner._generators_on

    def __init__(self, params_by_req, metadata, logits, sampler=None):
        req_ids = list(params_by_req)
        self.input_batch = types.SimpleNamespace(
            req_ids=req_ids, num_reqs=len(req_ids), sampling_metadata=metadata
        )
        self.requests = {
            r: types.SimpleNamespace(sampling_params=p) for r, p in params_by_req.items()
        }
        self.on_device_sampling = True
        self.use_async_scheduling = False
        self.neuron_config = types.SimpleNamespace(
            on_device_sampling_config=types.SimpleNamespace(max_top_k=256, all_greedy=False)
        )
        self._custom_logitsprocs = ()
        self._host_sampling_noted = {}
        self._sampling_generators = {}
        self._on_device_logits = logits
        self.sampler = sampler or _pin_sampler_to_host(Sampler())


class _NoSampler:
    def __call__(self, **_):
        raise AssertionError("the host sampler ran for a batch the device serves exactly")


def _greedy_metadata(rows, max_num_logprobs=None):
    from vllm.v1.sample.logits_processor import LogitsProcessors

    fields = dict(
        temperature=None,
        all_greedy=True,
        all_random=False,
        top_p=None,
        top_k=None,
        generators={},
        max_num_logprobs=max_num_logprobs,
        no_penalties=True,
        prompt_token_ids=None,
        frequency_penalties=torch.zeros(rows),
        presence_penalties=torch.zeros(rows),
        repetition_penalties=torch.ones(rows),
        output_token_ids=[[] for _ in range(rows)],
        allowed_token_ids_mask=None,
        bad_words_token_ids={},
        logitsprocs=LogitsProcessors(),
    )
    names = {f.name for f in dataclasses.fields(SamplingMetadata)}
    return SamplingMetadata(**{k: v for k, v in fields.items() if k in names})


def _logits(argmaxes, vocab=64):
    logits = torch.zeros(len(argmaxes), vocab)
    for row, token in enumerate(argmaxes):
        logits[row, token] = 10.0
    return logits.to(torch.bfloat16)


def test_device_tokens_pass_through_when_every_request_is_plain():
    runner = _Runner(
        {"a": SamplingParams(temperature=0.0), "b": SamplingParams(**DEFAULT)},
        _greedy_metadata(2),
        _logits([3, 5]),
        sampler=_NoSampler(),
    )
    out = runner._sample(torch.tensor([7, 9]))
    assert out.sampled_token_ids == [[7], [9]]
    assert out.logprobs_tensors is None


def test_only_the_rows_that_need_the_host_take_the_host_token():
    runner = _Runner(
        {"plain": SamplingParams(temperature=0.0), "seeded": SamplingParams(temperature=0.0, seed=3)},
        _greedy_metadata(2),
        _logits([3, 5]),
    )
    out = runner._sample(torch.tensor([7, 9]))
    assert out.sampled_token_ids == [[7], [5]]


def test_padding_rows_beyond_the_batch_are_kept_as_they_were():
    runner = _Runner(
        {"seeded": SamplingParams(temperature=0.0, seed=3)},
        _greedy_metadata(1),
        _logits([5, 0]),  # decode bucket padded to two rows
    )
    out = runner._sample(torch.tensor([9, 0]))
    assert out.sampled_token_ids == [[5], [0]]


def test_logprobs_describe_the_token_that_was_emitted():
    runner = _Runner(
        {"lp": SamplingParams(temperature=0.0, logprobs=2)},
        _greedy_metadata(1, max_num_logprobs=2),
        _logits([5]),
    )
    out = runner._sample(torch.tensor([9]))  # the device disagrees with the host
    assert out.sampled_token_ids == [[5]]
    # Column 0 of the logprobs is the sampled token.
    assert int(out.logprobs_tensors.logprob_token_ids[0, 0]) == 5


def test_without_gathered_logits_the_device_token_stays_and_it_is_said(caplog):
    runner = _Runner(
        {"seeded": SamplingParams(temperature=0.0, seed=3)}, _greedy_metadata(1), None
    )
    with caplog.at_level(logging.WARNING):
        out = runner._sample(torch.tensor([9]))
        runner._sample(torch.tensor([9]))
    assert out.sampled_token_ids == [[9]]
    warnings = [r for r in caplog.records if "cannot apply seed" in r.getMessage()]
    assert len(warnings) == 1  # once per request, not per step


def test_without_on_device_sampling_no_request_is_singled_out():
    runner = _Runner({"seeded": SamplingParams(temperature=0.0, seed=3)}, _greedy_metadata(1), None)
    runner.on_device_sampling = False
    assert runner._host_sampling_rows() == []


# -- the decode lookahead --------------------------------------------------------


def test_the_lookahead_does_not_queue_ahead_of_a_host_sampled_request():
    from vllm_neuron.vllm.worker.direct_decode import DirectDecodeDispatch

    dispatch = DirectDecodeDispatch()
    runner = types.SimpleNamespace(
        input_batch=None,
        requests={"r": types.SimpleNamespace(sampling_params=SamplingParams(**DEFAULT, seed=1),
                                             output_token_ids=[1, 2])},
        host_sampling_reasons=lambda req_id: ("seed",),
    )
    dispatch.runner = runner
    assert dispatch._queue_next(args=[], sampled=None, request="r", position=10) is None
    assert dispatch.stats["host_sampled"] == 1
    assert dispatch.stats["launched"] == 0
