# SPDX-License-Identifier: Apache-2.0
"""Prefill in chunks must equal prefill in one shot, through the whole stack.

``test_qwen3_5_cached_prefill.py`` checks the attention kernel in isolation and
``test_qwen3_5_paged_state.py`` checks the recurrent state in isolation. Neither
would catch the integration failure this file exists for: a prefill that reads
prior context for its *attention* layers but not its *recurrent* ones, or the
reverse, or one that reads neither because the path selection never fired.

The full hybrid stack is the only place those interact, because the two kinds of
layer carry context by completely different mechanisms -- a paged KV cache read
back through a block table, and a per-request recurrent snapshot -- and a chunk
boundary has to be invisible to both at once.

Everything runs at float32 on CPU through the real modules, real weight loaders
and real bound caches; only the dimensions are small.
"""

import pathlib
import sys

import pytest
import torch

# Reuse the parity harness: its config, weight transfer, cache allocation and
# metadata builders are exactly what an integration test of this needs, and
# duplicating them would let the two drift. This directory is not a package,
# and pytest only puts it on ``sys.path`` under rootdir-relative collection, so
# the import is made to work from any invocation.
sys.path.insert(0, str(pathlib.Path(__file__).parent))

from test_qwen3_5_model_parity import (  # noqa: E402
    BLOCK_SIZE,
    _caches,
    _config,
    _metadata,
)


def _cached_config(**overrides):
    """A config whose attention reads the KV cache on prefill.

    Selected the way production selects it: a non-empty
    ``kv_segment_size_buckets``, which the engine fills in whenever
    ``max_num_batched_tokens < max_model_len``. That is the *only* supported
    route now -- prefix caching also satisfies
    ``has_cached_prefill_context`` but is refused at startup, because a prefix
    hit cannot share the per-request GatedDeltaNet state.
    """
    from vllm_neuron.model.neuron_config import NeuronConfig

    config = _config()
    # on_device_sampling_config must be None: building a Sampler needs a
    # live TP process group, which a CPU unit test does not have.
    config.neuron_config = NeuronConfig(
        kv_segment_size_buckets=[2048], on_device_sampling_config=None
    )
    for name, value in overrides.items():
        setattr(config, name, value)
    return config


def _build_cached():
    """``_build()``, but with the cached prefill path selected."""
    from vllm_neuron.model.qwen3_5.model import Qwen3_5TextForCausalLM

    config = _cached_config()
    torch.manual_seed(0)
    hf_module = sys.modules["test_qwen3_5_model_parity"]
    hf_model = (
        hf_module.hf_modeling.Qwen3_5TextModel(hf_module._hf_config(config))
        .eval()
        .float()
    )
    ours = Qwen3_5TextForCausalLM(config).eval().float()
    hf_module._transfer_weights(ours, hf_model, config)
    ours.bind_kv_cache(_caches(ours, config))
    return config, hf_model, ours


def _run_in_chunks(ours, config, input_ids, boundaries):
    """Prefill ``input_ids`` as consecutive chunks, returning every output.

    ``boundaries`` are the chunk sizes. Each chunk is handed absolute positions
    and an absolute ``slot_mapping``, and is told how many tokens precede it --
    the three quantities a chunk needs to place itself in the sequence.
    """
    outputs = []
    computed = 0
    for size in boundaries:
        chunk = input_ids[computed : computed + size]
        positions = torch.arange(computed, computed + size, dtype=torch.int32)
        meta = _metadata(
            config,
            num_tokens=size,
            cached_seq_len=computed,
            start=computed,
        )
        with torch.no_grad():
            out, _ = ours.model(chunk, positions, attn_metadata=meta)
        outputs.append(out)
        computed += size
    return torch.cat(outputs, dim=0)


# ---------------------------------------------------------------------------
# Chunk invariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "boundaries",
    [
        [12],  # single shot, as the control
        [6, 6],  # even split
        [1, 11],  # a one-token first chunk
        [11, 1],  # a one-token last chunk
        [4, 4, 4],  # three chunks
        [5, 3, 4],  # uneven
        [BLOCK_SIZE, 12 - BLOCK_SIZE] if BLOCK_SIZE < 12 else [7, 5],
    ],
)
def test_chunked_prefill_matches_hf_full_prefill(boundaries):
    """Every chunking of one prompt must land on the same hidden states.

    Compared against HuggingFace rather than against our own single-shot run,
    so a chunking scheme that is self-consistently wrong still fails.
    """
    config, hf_model, ours = _build_cached()
    tokens = sum(boundaries)
    input_ids = torch.randint(0, config.vocab_size, (tokens,))
    positions = torch.arange(tokens, dtype=torch.int32)

    with torch.no_grad():
        expected = hf_model(
            input_ids=input_ids.unsqueeze(0),
            position_ids=positions[None, None, :].expand(3, 1, -1).contiguous(),
        ).last_hidden_state.squeeze(0)

    actual = _run_in_chunks(ours, config, input_ids, boundaries)

    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-4)


def test_a_chunk_boundary_is_invisible_to_both_layer_kinds():
    """Negative control for the test above.

    A test that only ever compares equal numbers cannot distinguish "the
    boundary is handled" from "the boundary does not matter here". Drop the
    context a continuation chunk is given -- tell it nothing precedes it -- and
    the result must move. If it does not, the prompt or the fixture is too
    small for this file to be measuring anything.
    """
    config, _, ours = _build_cached()
    tokens = 12
    input_ids = torch.randint(0, config.vocab_size, (tokens,))

    correct = _run_in_chunks(ours, config, input_ids, [6, 6])

    # Same two chunks, but the second is told it starts a fresh sequence:
    # cached_seq_len=0 zeroes the recurrent snapshot and positions from 0
    # re-address the KV cache from the start.
    ours.bind_kv_cache(_caches(ours, config))
    first = _metadata(config, num_tokens=6, cached_seq_len=0, start=0)
    with torch.no_grad():
        head, _ = ours.model(
            input_ids[:6], torch.arange(6, dtype=torch.int32), attn_metadata=first
        )
        second = _metadata(config, num_tokens=6, cached_seq_len=0, start=0)
        tail, _ = ours.model(
            input_ids[6:], torch.arange(6, dtype=torch.int32), attn_metadata=second
        )
    amnesiac = torch.cat([head, tail], dim=0)

    assert not torch.allclose(correct, amnesiac, rtol=1e-3, atol=1e-3)


# ---------------------------------------------------------------------------
# Prefix reuse, which is chunking with the first chunk charged to someone else
# ---------------------------------------------------------------------------


def test_a_prefix_hit_continues_where_the_prefix_left_off():
    """The prefix-caching shape: the shared tokens are never presented again.

    A cache hit hands the model *only* the divergent suffix, with
    ``cached_seq_len`` covering the shared prefix. That is the case a
    ``kv_segment_size``-only path selection got wrong: with chunking off,
    nothing in the metadata said the cache mattered, so attention ran over the
    suffix alone -- coherent, confident and wrong.
    """
    config, hf_model, ours = _build_cached()
    shared, suffix = 8, 5
    tokens = shared + suffix
    input_ids = torch.randint(0, config.vocab_size, (tokens,))
    positions = torch.arange(tokens, dtype=torch.int32)

    with torch.no_grad():
        expected = hf_model(
            input_ids=input_ids.unsqueeze(0),
            position_ids=positions[None, None, :].expand(3, 1, -1).contiguous(),
        ).last_hidden_state.squeeze(0)

    # Populate the caches with the prefix, as an earlier request would have.
    prefix_meta = _metadata(config, num_tokens=shared, cached_seq_len=0, start=0)
    with torch.no_grad():
        ours.model(
            input_ids[:shared],
            torch.arange(shared, dtype=torch.int32),
            attn_metadata=prefix_meta,
        )

    # The hit: only the suffix is presented.
    hit_meta = _metadata(
        config, num_tokens=suffix, cached_seq_len=shared, start=shared
    )
    with torch.no_grad():
        actual, _ = ours.model(
            input_ids[shared:],
            torch.arange(shared, tokens, dtype=torch.int32),
            attn_metadata=hit_meta,
        )

    torch.testing.assert_close(actual, expected[shared:], rtol=2e-4, atol=2e-4)


def test_two_continuations_of_one_prefix_agree_with_their_own_full_prompts():
    """Divergent continuations sharing a prefix.

    The state a prefix leaves behind must be usable *twice*. Run the prefix
    once, branch two different suffixes off it, and require each to match the
    full prompt it belongs to. A continuation that mutated shared state in
    place would pass for the first branch and fail for the second.
    """
    config, hf_model, ours = _build_cached()
    shared = 7
    prefix = torch.randint(0, config.vocab_size, (shared,))
    suffixes = [
        torch.randint(0, config.vocab_size, (4,)),
        torch.randint(0, config.vocab_size, (6,)),
    ]

    for suffix in suffixes:
        full = torch.cat([prefix, suffix])
        positions = torch.arange(full.shape[0], dtype=torch.int32)
        with torch.no_grad():
            expected = hf_model(
                input_ids=full.unsqueeze(0),
                position_ids=positions[None, None, :].expand(3, 1, -1).contiguous(),
            ).last_hidden_state.squeeze(0)

        # A real engine copies the shared snapshot into the continuing
        # request's own state before it runs. Nothing here can share pages
        # yet -- that is the aligned-state work -- so the prefix is replayed
        # to reproduce the same starting state, and what is under test is
        # that the continuation reads it rather than ignoring it.
        ours.bind_kv_cache(_caches(ours, config))
        with torch.no_grad():
            ours.model(
                prefix,
                torch.arange(shared, dtype=torch.int32),
                attn_metadata=_metadata(config, shared, cached_seq_len=0, start=0),
            )
            actual, _ = ours.model(
                suffix,
                torch.arange(shared, full.shape[0], dtype=torch.int32),
                attn_metadata=_metadata(
                    config,
                    suffix.shape[0],
                    cached_seq_len=shared,
                    start=shared,
                ),
            )

        torch.testing.assert_close(actual, expected[shared:], rtol=2e-4, atol=2e-4)


# ---------------------------------------------------------------------------
# Decode after a chunked prefill
# ---------------------------------------------------------------------------


def test_decode_after_a_chunked_prefill_matches_decode_after_one_shot():
    """The state a chunked prefill leaves behind has to be the same state.

    Prefill correctness is not enough: what decode resumes from is the conv
    window and recurrent accumulator that the *last* chunk wrote, and those are
    carried across boundaries rather than recomputed.
    """
    config = _cached_config()
    tokens = 12

    def prefill_then_decode(boundaries):
        _, _, ours = _build_cached()
        torch.manual_seed(3)
        input_ids = torch.randint(0, config.vocab_size, (tokens,))
        next_id = torch.randint(0, config.vocab_size, (1,))
        _run_in_chunks(ours, config, input_ids, boundaries)
        meta = _metadata(
            config,
            num_tokens=1,
            cached_seq_len=tokens,
            is_decode=True,
            start=tokens,
        )
        with torch.no_grad():
            out, _ = ours.model(
                next_id, torch.tensor([tokens], dtype=torch.int32), attn_metadata=meta
            )
        return out

    torch.testing.assert_close(
        prefill_then_decode([4, 4, 4]),
        prefill_then_decode([12]),
        rtol=2e-4,
        atol=2e-4,
    )
