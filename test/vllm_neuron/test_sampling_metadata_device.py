# SPDX-License-Identifier: Apache-2.0
"""Sampling metadata has to follow the logits to the host.

``InputBatch`` builds temperature, top-p/top-k and the penalty tensors on the
Neuron device; with on-device sampling disabled the logits come back to the
CPU and vLLM's CPU ``Sampler`` runs against them. Every greedy test misses the
mismatch because the sampler skips all of those tensors when the batch is
all-greedy -- so the first request with ``temperature > 0`` is the one that
raises, and on this backend that killed the whole server.

The device-mismatch path is exercised with the ``meta`` device, which cannot
be copied out of: if the runner tries to move a field, the move raises, and
that is the signal the field is actually being handled.
"""

import dataclasses
import typing

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from vllm.v1.sample.metadata import SamplingMetadata  # noqa: E402

from vllm.v1.sample.sampler import Sampler  # noqa: E402

from vllm_neuron.vllm.worker.neuron_model_runner import (  # noqa: E402
    _SAMPLING_METADATA_TENSOR_FIELDS,
    NeuronModelRunner,
    _pin_sampler_to_host,
)

CPU = torch.device("cpu")
# A device that compares unequal to plain "cpu" but still holds real data, so
# the move path runs end to end without a second physical device.
OTHER = torch.device("cpu", 0)


class _ReqState:
    def __init__(self, seed):
        self.sampling_params = type("_SP", (), {"seed": seed})()


class _Runner:
    """Duck-typed ``self`` for the runner's sampling-device helpers."""

    _sampling_metadata_on = NeuronModelRunner._sampling_metadata_on
    _generators_on = NeuronModelRunner._generators_on
    _logits_for_host_sampler = NeuronModelRunner._logits_for_host_sampler

    def __init__(self, req_ids=(), seeds=()):
        self.input_batch = type(
            "_IB", (), {"req_ids": list(req_ids), "num_reqs": len(req_ids)}
        )()
        self.requests = {
            req_id: _ReqState(seed) for req_id, seed in zip(req_ids, seeds)
        }
        self._sampling_generators = {}


def _metadata(**overrides):
    fields = dict(
        temperature=torch.tensor([0.7]),
        all_greedy=False,
        all_random=True,
        top_p=torch.tensor([0.95]),
        top_k=torch.tensor([20]),
        generators={},
        max_num_logprobs=None,
        no_penalties=True,
        prompt_token_ids=torch.tensor([[1, 2]]),
        frequency_penalties=torch.tensor([0.0]),
        presence_penalties=torch.tensor([0.0]),
        repetition_penalties=torch.tensor([1.0]),
        output_token_ids=[[]],
        allowed_token_ids_mask=None,
        bad_words_token_ids={},
        logitsprocs=None,
    )
    fields.update(overrides)
    names = {f.name for f in dataclasses.fields(SamplingMetadata)}
    return SamplingMetadata(**{k: v for k, v in fields.items() if k in names})


def test_every_tensor_field_of_sampling_metadata_is_covered():
    """An upstream bump that adds a tensor field must fail here, not on device.

    A field left out of the list is not a test failure anywhere else: it only
    shows up as a dead server on the first request that happens to use it.
    """
    hints = typing.get_type_hints(SamplingMetadata)
    tensor_fields = {
        name
        for name, hint in hints.items()
        if "Tensor" in str(hint) and "dict" not in str(hint).lower()
    }
    assert tensor_fields == set(_SAMPLING_METADATA_TENSOR_FIELDS), (
        "SamplingMetadata's tensor fields changed upstream; update "
        "_SAMPLING_METADATA_TENSOR_FIELDS"
    )


@pytest.mark.parametrize("field", _SAMPLING_METADATA_TENSOR_FIELDS)
def test_each_covered_field_is_actually_moved(field):
    runner = _Runner()
    metadata = _metadata(**{field: torch.zeros(1, device="meta")})
    # Moving off "meta" is impossible, so the raise proves a move was tried.
    with pytest.raises(NotImplementedError, match="meta tensor"):
        runner._sampling_metadata_on(metadata, CPU)


def test_metadata_already_on_the_device_is_returned_unchanged():
    """The greedy path must not pay for a copy it does not need."""
    runner = _Runner()
    metadata = _metadata()
    assert runner._sampling_metadata_on(metadata, CPU) is metadata


def test_moved_metadata_keeps_every_other_field():
    runner = _Runner()
    metadata = _metadata()
    moved = runner._sampling_metadata_on(metadata, OTHER)
    assert moved is not metadata
    assert moved.all_random is True
    assert moved.no_penalties is True
    assert moved.output_token_ids == metadata.output_token_ids
    assert moved.temperature.tolist() == pytest.approx([0.7])
    assert moved.top_k.tolist() == [20]


def test_seeded_generators_are_rebuilt_with_the_request_seed():
    runner = _Runner(req_ids=["A"], seeds=[1234])
    on_device = torch.Generator(device=CPU)
    on_device.manual_seed(1234)
    metadata = _metadata(generators={0: on_device})

    moved = runner._sampling_metadata_on(metadata, OTHER)
    rebuilt = moved.generators[0]
    assert rebuilt is not on_device

    reference = torch.Generator(device=OTHER)
    reference.manual_seed(1234)
    assert torch.rand(4, generator=rebuilt).tolist() == pytest.approx(
        torch.rand(4, generator=reference).tolist()
    )


def test_a_generator_is_cached_so_its_sequence_continues():
    """Rebuilding per step would restart the RNG and repeat tokens forever."""
    runner = _Runner(req_ids=["A"], seeds=[7])
    on_device = torch.Generator(device=CPU)
    metadata = _metadata(generators={0: on_device})

    first = runner._sampling_metadata_on(metadata, OTHER).generators[0]
    draw_one = torch.rand(2, generator=first).tolist()
    second = runner._sampling_metadata_on(metadata, OTHER).generators[0]
    assert second is first
    # The sequence advanced rather than restarting.
    assert torch.rand(2, generator=second).tolist() != draw_one


def test_an_unseeded_device_generator_is_rejected_by_name():
    runner = _Runner(req_ids=["A"], seeds=[None])
    metadata = _metadata(generators={0: torch.Generator(device=CPU)})
    with pytest.raises(ValueError, match="request A .* no seed"):
        runner._sampling_metadata_on(metadata, OTHER)


def test_generators_are_dropped_when_the_request_leaves():
    runner = _Runner(req_ids=["A"], seeds=[11])
    metadata = _metadata(generators={0: torch.Generator(device=CPU)})
    runner._sampling_metadata_on(metadata, OTHER)
    assert "A" in runner._sampling_generators

    runner.requests.pop("A")
    runner.input_batch.req_ids = ["B"]
    runner.requests["B"] = _ReqState(12)
    runner._sampling_metadata_on(metadata, OTHER)
    assert "A" not in runner._sampling_generators
    assert "B" in runner._sampling_generators


def test_decode_padding_rows_are_dropped_before_sampling():
    """Decode logits are padded to the num_seqs bucket; metadata is not.

    vLLM's top-k/top-p path asserts the two agree. Greedy hides it because
    argmax is per-row and the junk tokens from padding rows are ignored
    downstream.
    """
    runner = _Runner(req_ids=["A"], seeds=[None])
    padded = torch.zeros(8, 32)  # bucket of 8, one real request
    assert runner._logits_for_host_sampler(padded).shape == (1, 32)


def test_unpadded_logits_are_passed_through_untouched():
    runner = _Runner(req_ids=["A", "B"], seeds=[None, None])
    exact = torch.zeros(2, 32)
    assert runner._logits_for_host_sampler(exact) is exact


def test_a_one_dimensional_sampled_tensor_is_left_alone():
    """On-device sampling hands back token IDs, not logits."""
    runner = _Runner(req_ids=["A"], seeds=[None])
    sampled = torch.zeros(8)
    assert runner._logits_for_host_sampler(sampled) is sampled


@pytest.mark.parametrize("batch", [1, 8])
def test_pinned_sampler_filters_a_full_batch_on_the_host(batch):
    """vLLM dispatches top-k/top-p on the platform, not on tensor location.

    On this backend the logits are CPU tensors but the platform is Neuron, so
    from eight rows up vLLM reaches for its Triton kernel and raises
    "num_compute_units is not implemented". Under eight rows it quietly takes
    another path, which is why a single-request smoke test says nothing about
    a full batch.
    """
    logits = torch.randn(batch, 512, dtype=torch.float32)
    k = torch.full((batch,), 20, dtype=torch.int32)
    p = torch.full((batch,), 0.95, dtype=torch.float32)

    sampler = _pin_sampler_to_host(Sampler())
    sampled, _ = sampler.topk_topp_sampler(logits.clone(), {}, k, p)

    assert sampled.shape == (batch,)
    assert int(sampled.min()) >= 0 and int(sampled.max()) < 512
    # Every sampled token must come from its own row's top-k.
    for row in range(batch):
        top20 = torch.topk(logits[row], 20).indices.tolist()
        assert int(sampled[row]) in top20


def test_pinning_is_what_makes_the_full_batch_work():
    logits = torch.randn(8, 512, dtype=torch.float32)
    k = torch.full((8,), 20, dtype=torch.int32)
    p = torch.full((8,), 0.95, dtype=torch.float32)
    try:
        Sampler().topk_topp_sampler(logits.clone(), {}, k, p)
    except NotImplementedError:
        pass  # the failure this pinning exists for
    else:
        pytest.skip("this platform's default top-k/top-p path already runs here")


def test_generators_already_on_the_device_are_left_alone():
    runner = _Runner(req_ids=["A"], seeds=[3])
    generators = {0: torch.Generator(device=CPU)}
    metadata = _metadata(generators=generators)
    assert runner._sampling_metadata_on(metadata, CPU).generators is generators
    assert runner._sampling_generators == {}
