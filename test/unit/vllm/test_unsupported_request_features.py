# SPDX-License-Identifier: Apache-2.0
"""Request features the Neuron runner never produces are refused at admission.

``prompt_logprobs`` (also what ``echo`` with ``logprobs`` asks for) and
``thinking_token_budget`` used to be accepted and then answered without them:
the runner always reports an empty prompt-logprobs dict and builds its
InputBatch without a reasoning config. A request error says so instead.
"""

from types import SimpleNamespace

import pytest

pytest.importorskip("vllm")

from vllm import SamplingParams  # noqa: E402

from vllm_neuron.vllm.platform import (  # noqa: E402
    PROMPT_LOGPROBS_UNSUPPORTED_MESSAGE,
    SO_DISABLED_MESSAGE,
    THINKING_BUDGET_UNSUPPORTED_MESSAGE,
    NeuronPlatform,
)

INPUTS = {"prompt_token_ids": [1, 2, 3]}


@pytest.mark.parametrize("value", [0, 1, 5])
def test_prompt_logprobs_are_refused(value):
    with pytest.raises(ValueError) as e:
        NeuronPlatform.validate_request(INPUTS, SamplingParams(prompt_logprobs=value))
    assert str(e.value) == PROMPT_LOGPROBS_UNSUPPORTED_MESSAGE


def test_thinking_token_budget_is_refused():
    params = SimpleNamespace(structured_outputs=None, prompt_logprobs=None, thinking_token_budget=128,
                             max_tokens=16)
    with pytest.raises(ValueError) as e:
        NeuronPlatform.validate_request(INPUTS, params)
    assert str(e.value) == THINKING_BUDGET_UNSUPPORTED_MESSAGE


@pytest.mark.parametrize(
    "params",
    [
        SamplingParams(),
        SamplingParams(logprobs=5),
        SamplingParams(temperature=0.0, seed=1, repetition_penalty=1.2),
    ],
)
def test_ordinary_requests_are_admitted(params):
    NeuronPlatform.validate_request(INPUTS, params)


def test_pooling_params_without_these_fields_are_admitted():
    NeuronPlatform.validate_request(INPUTS, SimpleNamespace(max_tokens=None))


def test_rejections_are_client_errors_so_vllm_answers_400_with_the_message():
    """A plain ValueError from add_request becomes HTTP 500 with an empty body in vLLM 0.29."""
    exceptions = pytest.importorskip("vllm.exceptions")
    with pytest.raises(exceptions.VLLMClientError) as e:
        NeuronPlatform.validate_request(INPUTS, SamplingParams(prompt_logprobs=1))
    assert isinstance(e.value, ValueError)


def test_structured_outputs_on_an_so_off_server_are_a_client_error_too():
    exceptions = pytest.importorskip("vllm.exceptions")
    params = SimpleNamespace(structured_outputs=object(), max_tokens=4)
    NeuronPlatform._enable_structured_outputs = False
    with pytest.raises(exceptions.VLLMClientError) as e:
        NeuronPlatform.validate_request(INPUTS, params)
    assert str(e.value) == SO_DISABLED_MESSAGE
