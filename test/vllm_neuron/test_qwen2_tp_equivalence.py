# SPDX-License-Identifier: Apache-2.0
"""TP=1 vs TP>1 forward equivalence for the Qwen2 decoder layer.

Qwen2's new sharded tensor is the fused QKV **bias**. Its loader has to place
the same rows on the same rank as the fused QKV *weight* loader does -- query
biases by TP rank, KV biases replicated or sharded exactly like the KV weights.
A mismatch there compiles cleanly and produces plausible-but-wrong logits,
which is precisely the failure mode a shape-only test misses.

So this suite runs **one thread per rank** with a TP group whose collectives
really rendezvous, shards every parameter through its **own production
loader**, and compares the reassembled result against the TP=1 forward.

Scope limit, stated rather than hidden
--------------------------------------
``VocabDimShardedEmbedding`` and ``ColumnParallelLinear`` size themselves from
global ``torch.distributed`` state rather than from the group object handed to
them, so a fake group cannot drive them: they behave as TP=1 whatever the group
says. The embedding scatter and the LM head are therefore out of scope here and
stay covered on device. Everything inside the decoder layer -- the sharded QKV
projection and its bias, GQA head replication, attention, the output projection
and the MLP, with their all-gather / reduce-scatter / all-reduce -- is in scope,
which is where the partitioned arithmetic lives.
"""

import contextlib
import os
import threading

import pytest

torch = pytest.importorskip("torch")

from vllm_neuron.model.qwen2 import model as model_mod  # noqa: E402
from vllm_neuron.model.qwen2.config import Qwen2Config  # noqa: E402
from vllm_neuron.model.qwen2.model import Qwen2DecoderLayer  # noqa: E402

from .test_qwen2_model_parity import (  # noqa: E402
    BLOCK_SIZE,
    NUM_BLOCKS,
    FakeSlice,
    _ensure_neuron_platform_resolved,
    _metadata,
)

TOKENS = 8

# Splitting a reduction across N ranks changes the summation order, so the
# TP>1 answer differs from TP=1 by float32 accumulation noise -- here at most
# ~2e-4 absolute on a handful of elements, growing mildly with the world size.
# That is looser than the 1e-4/1e-5 used against Transformers, which compares
# two *identically ordered* fp32 computations. ``test_a_broken_reduction_fails``
# holds this same tolerance against a deliberately wrong reduction, so the
# slack cannot hide a partitioning error.
TP_RTOL, TP_ATOL = 2e-3, 5e-4

# 8 Q heads / 2 KV heads, so the degrees are not interchangeable:
#   tp=2  splits both head counts evenly -- the ordinary case;
#   tp=4  exhausts the KV heads, so each KV head is *replicated* onto two ranks
#         (num_kv_replicas=2) -- the case where a bias loader that used the
#         query rank for KV would silently pick the wrong head;
#   tp=8  replicates each KV head onto four ranks, one Q head per rank.
WORLDS = (2, 4, 8)

_local = threading.local()


@pytest.fixture(scope="module", autouse=True)
def _distributed():
    """A one-rank gloo world. The *fake* group supplies the TP degree; this
    only exists because module construction touches global distributed state.
    """
    import torch.distributed as dist

    from vllm_neuron.parallel.neuron_parallel_state import (
        initialize_neuron_parallel_state,
    )

    _ensure_neuron_platform_resolved()

    if not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29582")
        dist.init_process_group("gloo", rank=0, world_size=1)
        initialize_neuron_parallel_state(tp_global_ranks=[0], local_rank=0)
    yield


# ---------------------------------------------------------------------------
# A tensor-parallel group that actually synchronizes
# ---------------------------------------------------------------------------


class _FakeTPGroup:
    """One thread per rank, exchanging through a reusable barrier.

    Every collective is a real rendezvous: a rank that reaches one alone blocks,
    so a partition that fires collectives on unequal paths deadlocks rather than
    quietly producing a plausible number.
    """

    def __init__(self, world_size):
        self.world_size = world_size
        self.device_group = None
        self._barrier = threading.Barrier(world_size)
        self._slots = [None] * world_size
        self._lock = threading.Lock()
        self.calls = {"all_gather": 0, "reduce_scatter": 0, "all_reduce": 0}

    @property
    def rank_in_group(self):
        return _local.rank

    def abort(self):
        self._barrier.abort()

    def _exchange(self, tensor):
        self._slots[_local.rank] = tensor.detach().clone()
        self._barrier.wait()
        gathered = list(self._slots)
        self._barrier.wait()
        return gathered

    def _count(self, name):
        with self._lock:
            self.calls[name] += 1

    def all_gather(self, tensor, dim=0):
        self._count("all_gather")
        return torch.cat(self._exchange(tensor), dim=dim)

    def all_reduce(self, tensor):
        self._count("all_reduce")
        # In-place, and also returns the tensor -- deliberately, because that is
        # what the production path does. ``GroupCoordinator.all_reduce``'s
        # docstring says collectives are out-of-place, but that describes the
        # ``use_custom_op_call`` branch. Neuron does not override
        # ``use_custom_op_collectives`` (it defaults to False), so the call lands
        # in ``DeviceCommunicatorBase.all_reduce``, which is
        # ``dist.all_reduce(input_)`` -- a mutation returning the same tensor.
        # ``forward_decode`` therefore drops the return value and reads
        # ``output``, which is correct *on this backend*. Do not "fix" this fake
        # to be out-of-place: it would diverge from what actually runs.
        total = torch.stack(self._exchange(tensor), dim=0).sum(dim=0)
        tensor.copy_(total)
        return tensor

    def reduce_scatter(self, tensor, dim=0):
        self._count("reduce_scatter")
        total = torch.stack(self._exchange(tensor), dim=0).sum(dim=0)
        width = total.shape[dim] // self.world_size
        return total.narrow(dim, _local.rank * width, width).contiguous()


class _RankZeroOnlyGroup(_FakeTPGroup):
    """Anti-vacuity: a reduction that keeps only rank 0's partial.

    Shaped exactly like the real thing and arithmetically wrong. A test that
    still passes with this substituted was not testing the reduction.
    """

    def all_reduce(self, tensor):
        self._count("all_reduce")
        tensor.copy_(self._exchange(tensor)[0] * self.world_size)
        return tensor

    def reduce_scatter(self, tensor, dim=0):
        self._count("reduce_scatter")
        total = self._exchange(tensor)[0] * self.world_size
        width = total.shape[dim] // self.world_size
        return total.narrow(dim, _local.rank * width, width).contiguous()


@contextlib.contextmanager
def _tp_group_patch(group):
    """Make the production ``get_tp_group()`` report this thread's rank.

    Nothing in a test body assigns a rank onto a module: every ``self.rank`` and
    ``self.world_size`` in the model comes from here, so a module that reads the
    rank from the wrong place is caught rather than accommodated.
    """
    saved = model_mod.get_tp_group
    model_mod.get_tp_group = lambda: group
    try:
        yield
    finally:
        model_mod.get_tp_group = saved


def _run_ranks(group, body):
    """Run ``body(rank)`` on one thread per rank; return results in rank order."""
    world = group.world_size
    results = [None] * world
    errors = [None] * world

    def target(rank):
        _local.rank = rank
        try:
            results[rank] = body(rank)
        except BaseException as exc:  # noqa: BLE001 - re-raised below
            errors[rank] = exc
            group.abort()

    threads = [threading.Thread(target=target, args=(r,)) for r in range(world)]
    with _tp_group_patch(group):
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=300)

    for thread in threads:
        assert not thread.is_alive(), "a rank deadlocked on a collective"
    for error in errors:
        if error is not None:
            raise error
    return results


# ---------------------------------------------------------------------------
# A checkpoint in HuggingFace layout, and the production loaders that read it
# ---------------------------------------------------------------------------


def _config():
    num_attention_heads, head_dim = 8, 64
    return Qwen2Config(
        vocab_size=64,
        hidden_size=num_attention_heads * head_dim,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=2,
        head_dim=None,
        max_position_embeddings=512,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        torch_dtype=torch.float32,
    )


def _checkpoint(config, seed=7):
    """Random tensors under the HF key names, in HF (transposed) layout."""
    generator = torch.Generator().manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, generator=generator) * 0.1

    q_out = config.num_attention_heads * config.head_dim
    kv_out = config.num_key_value_heads * config.head_dim
    prefix = "model.layers.0"
    return {
        f"{prefix}.self_attn.q_proj.weight": randn(q_out, config.hidden_size),
        f"{prefix}.self_attn.k_proj.weight": randn(kv_out, config.hidden_size),
        f"{prefix}.self_attn.v_proj.weight": randn(kv_out, config.hidden_size),
        # Biases with per-head structure: head h of Q gets values near h, so a
        # shard that lands on the wrong head is visible, not just non-zero.
        f"{prefix}.self_attn.q_proj.bias": _structured_bias(
            config.num_attention_heads, config.head_dim, 1.0
        ),
        f"{prefix}.self_attn.k_proj.bias": _structured_bias(
            config.num_key_value_heads, config.head_dim, 10.0
        ),
        f"{prefix}.self_attn.v_proj.bias": _structured_bias(
            config.num_key_value_heads, config.head_dim, 100.0
        ),
        f"{prefix}.self_attn.o_proj.weight": randn(config.hidden_size, q_out),
        f"{prefix}.mlp.gate_proj.weight": randn(
            config.intermediate_size, config.hidden_size
        ),
        f"{prefix}.mlp.up_proj.weight": randn(
            config.intermediate_size, config.hidden_size
        ),
        f"{prefix}.mlp.down_proj.weight": randn(
            config.hidden_size, config.intermediate_size
        ),
        f"{prefix}.input_layernorm.weight": 1.0 + randn(config.hidden_size),
        f"{prefix}.post_attention_layernorm.weight": 1.0 + randn(config.hidden_size),
    }


def _structured_bias(num_heads, head_dim, base):
    """``[num_heads * head_dim]`` where head h is filled with ``base * (h + 1)``."""
    heads = torch.arange(1, num_heads + 1, dtype=torch.float32) * base
    return heads.repeat_interleave(head_dim)


_LAYER_MAPPINGS = {
    "self_attn.qkv_proj_weight": [
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
    ],
    "self_attn.qkv_proj_bias": [
        "self_attn.q_proj.bias",
        "self_attn.k_proj.bias",
        "self_attn.v_proj.bias",
    ],
    "self_attn.o_proj_weight": "self_attn.o_proj.weight",
    "mlp.gate_proj_weight": "mlp.gate_proj.weight",
    "mlp.up_proj_weight": "mlp.up_proj.weight",
    "mlp.down_proj_weight": "mlp.down_proj.weight",
    "input_layernorm.weight": "input_layernorm.weight",
    "post_attention_layernorm.weight": "post_attention_layernorm.weight",
}


def _load_layer(layer, checkpoint, rank):
    """Fill ``layer`` from ``checkpoint`` using each parameter's own loader."""
    from vllm_neuron.utils.weight_loader import get_weight_loader

    params = dict(layer.named_parameters())
    for name, keys in _LAYER_MAPPINGS.items():
        keys = [keys] if isinstance(keys, str) else keys
        slices = [FakeSlice(checkpoint[f"model.layers.0.{k}"]) for k in keys]
        loaded = get_weight_loader(params[name]).load(slices, rank)
        with torch.no_grad():
            params[name].copy_(loaded)


def _build_layer(config, checkpoint, rank):
    layer = Qwen2DecoderLayer(config, layer_idx=0).eval().float()
    _load_layer(layer, checkpoint, rank)
    shape = (
        NUM_BLOCKS,
        layer.self_attn.num_key_value_heads_per_rank,
        BLOCK_SIZE,
        config.head_dim,
    )
    layer.self_attn.k_cache = torch.zeros(shape)
    layer.self_attn.v_cache = torch.zeros(shape)
    return layer


def _position_embeddings(config, positions):
    from vllm_neuron.model.qwen2.model import Qwen2RotaryEmbedding

    return Qwen2RotaryEmbedding(config)(
        positions, device=torch.device("cpu"), dtype=torch.float32
    )


def _reference(config, checkpoint, hidden, positions, metadata):
    """The TP=1 answer, built with a one-rank group of the same fake type."""
    group = _FakeTPGroup(1)

    def body(rank):
        layer = _build_layer(config, checkpoint, rank)
        with torch.no_grad():
            return layer(
                hidden,
                positions=positions,
                position_embeddings=_position_embeddings(config, positions),
                attn_metadata=metadata,
            )

    return _run_ranks(group, body)[0]


def _sharded(config, checkpoint, hidden, positions, metadata, group, is_decode):
    """Run every rank and reassemble the SP-partitioned output."""
    world = group.world_size

    def body(rank):
        layer = _build_layer(config, checkpoint, rank)
        # Prefill consumes and produces the SP chunk for this rank; decode runs
        # on the whole (single-token) batch and all-reduces.
        local = hidden
        if not is_decode:
            width = hidden.shape[0] // world
            local = hidden[rank * width : (rank + 1) * width].contiguous()
        with torch.no_grad():
            return layer(
                local,
                positions=positions,
                position_embeddings=_position_embeddings(config, positions),
                attn_metadata=metadata,
            )

    outputs = _run_ranks(group, body)
    if is_decode:
        # Every rank holds the same all-reduced answer.
        for other in outputs[1:]:
            torch.testing.assert_close(other, outputs[0], rtol=1e-5, atol=1e-6)
        return outputs[0]
    return torch.cat(outputs, dim=0)


def _inputs(config, tokens=TOKENS, seed=3):
    generator = torch.Generator().manual_seed(seed)
    hidden = torch.randn(tokens, config.hidden_size, generator=generator)
    positions = torch.arange(tokens, dtype=torch.int32)
    return hidden, positions


# ---------------------------------------------------------------------------


@pytest.mark.parametrize("world", WORLDS)
def test_prefill_matches_tp1(world):
    config = _config()
    checkpoint = _checkpoint(config)
    hidden, positions = _inputs(config)
    metadata = _metadata(config, TOKENS)

    expected = _reference(config, checkpoint, hidden, positions, metadata)

    group = _FakeTPGroup(world)
    actual = _sharded(
        config, checkpoint, hidden, positions, metadata, group, is_decode=False
    )

    # The collectives must actually have fired -- once per rank, per site.
    assert group.calls["all_gather"] == 2 * world
    assert group.calls["reduce_scatter"] == 2 * world

    torch.testing.assert_close(actual, expected, rtol=TP_RTOL, atol=TP_ATOL)


@pytest.mark.parametrize("world", WORLDS)
def test_decode_matches_tp1(world):
    config = _config()
    checkpoint = _checkpoint(config)
    hidden, positions = _inputs(config, tokens=1)
    metadata = _metadata(config, 1, is_decode=True)

    expected = _reference(config, checkpoint, hidden, positions, metadata)

    group = _FakeTPGroup(world)
    actual = _sharded(
        config, checkpoint, hidden, positions, metadata, group, is_decode=True
    )

    assert group.calls["all_reduce"] == 2 * world

    torch.testing.assert_close(actual, expected, rtol=TP_RTOL, atol=TP_ATOL)


def test_a_broken_reduction_fails_the_comparison():
    """Anti-vacuity: the equivalence test must be able to fail."""
    config = _config()
    checkpoint = _checkpoint(config)
    hidden, positions = _inputs(config)
    metadata = _metadata(config, TOKENS)

    expected = _reference(config, checkpoint, hidden, positions, metadata)
    actual = _sharded(
        config,
        checkpoint,
        hidden,
        positions,
        metadata,
        _RankZeroOnlyGroup(2),
        is_decode=False,
    )

    assert not torch.allclose(actual, expected, rtol=TP_RTOL, atol=TP_ATOL)


@pytest.mark.parametrize("world", WORLDS)
def test_qkv_bias_shards_track_the_weight_shards(world):
    """The bias rows on a rank must belong to that rank's heads.

    ``_structured_bias`` gives head ``h`` the constant ``base * (h + 1)``, so
    this reads the head indices straight out of the loaded bias and compares
    them against the head indices the *weight* loader put on the same rank.
    """
    config = _config()
    checkpoint = _checkpoint(config)
    group = _FakeTPGroup(world)

    def body(rank):
        layer = _build_layer(config, checkpoint, rank)
        attn = layer.self_attn
        return rank, attn.qkv_proj_bias.detach().clone(), attn.qkv_proj_weight.detach()

    head_dim = config.head_dim
    q_full = checkpoint["model.layers.0.self_attn.q_proj.weight"]
    k_full = checkpoint["model.layers.0.self_attn.k_proj.weight"]
    v_full = checkpoint["model.layers.0.self_attn.v_proj.weight"]

    q_per_rank = config.num_attention_heads // world
    kv_per_rank = max(config.num_key_value_heads // world, 1)
    kv_replicas = max(world // config.num_key_value_heads, 1)

    for rank, bias, weight in _run_ranks(group, body):
        q_bias = bias[: q_per_rank * head_dim]
        k_bias = bias[
            q_per_rank * head_dim : (q_per_rank + kv_per_rank) * head_dim
        ]
        v_bias = bias[(q_per_rank + kv_per_rank) * head_dim :]

        # Head identities recovered from the structured fill.
        q_heads = [int(round(x.item() / 1.0)) - 1 for x in q_bias[::head_dim]]
        k_heads = [int(round(x.item() / 10.0)) - 1 for x in k_bias[::head_dim]]
        v_heads = [int(round(x.item() / 100.0)) - 1 for x in v_bias[::head_dim]]

        assert q_heads == list(range(rank * q_per_rank, (rank + 1) * q_per_rank))
        kv_rank = rank // kv_replicas
        expected_kv = list(range(kv_rank * kv_per_rank, (kv_rank + 1) * kv_per_rank))
        assert k_heads == expected_kv
        assert v_heads == expected_kv

        # And the weight columns on this rank are the same heads' rows.
        q_cols = weight[:, : q_per_rank * head_dim]
        torch.testing.assert_close(
            q_cols,
            q_full[
                rank * q_per_rank * head_dim : (rank + 1) * q_per_rank * head_dim
            ].t(),
        )
        kv_start = kv_rank * kv_per_rank * head_dim
        kv_end = kv_start + kv_per_rank * head_dim
        torch.testing.assert_close(
            weight[:, q_per_rank * head_dim : (q_per_rank + kv_per_rank) * head_dim],
            k_full[kv_start:kv_end].t(),
        )
        torch.testing.assert_close(
            weight[:, (q_per_rank + kv_per_rank) * head_dim :],
            v_full[kv_start:kv_end].t(),
        )


# ---------------------------------------------------------------------------
# KV heads SHARDED across ranks (not replicated)
#
# The configs above have 2 KV heads, so every world size >= 2 gives each rank
# exactly one KV head. Qwen2.5-7B at TP=2 does not: 4 KV heads over 2 ranks
# leaves *two* local KV heads per rank, which also routes decode to the PyTorch
# fallback. A device run of 7B at TP=2 showed decode diverging badly from
# HuggingFace (logit error ratio 7.7x, clean at generation token 0 and wrong
# from token 1 on) while TP=4 was fine -- so this geometry gets its own case.
# ---------------------------------------------------------------------------


def _kv_sharded_config():
    """8 Q / 4 KV heads: at world=2 each rank holds two KV heads."""
    num_attention_heads, head_dim = 8, 64
    return Qwen2Config(
        vocab_size=64,
        hidden_size=num_attention_heads * head_dim,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=4,
        head_dim=None,
        max_position_embeddings=512,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        torch_dtype=torch.float32,
    )


def test_kv_sharded_geometry_is_what_we_think_it_is():
    """Pin the geometry, so the tests below cannot silently stop covering it."""
    config = _kv_sharded_config()
    checkpoint = _checkpoint(config)
    group = _FakeTPGroup(2)

    def body(rank):
        attn = _build_layer(config, checkpoint, rank).self_attn
        return attn.num_key_value_heads_per_rank, attn.num_kv_replicas

    for nkh, replicas in _run_ranks(group, body):
        assert nkh == 2, "world=2 over 4 KV heads must leave two local KV heads"
        assert replicas == 1, "KV heads are sharded here, not replicated"


def test_kv_sharded_prefill_matches_tp1():
    config = _kv_sharded_config()
    checkpoint = _checkpoint(config)
    hidden, positions = _inputs(config)
    metadata = _metadata(config, TOKENS)

    expected = _reference(config, checkpoint, hidden, positions, metadata)
    actual = _sharded(
        config, checkpoint, hidden, positions, metadata, _FakeTPGroup(2),
        is_decode=False,
    )
    torch.testing.assert_close(actual, expected, rtol=TP_RTOL, atol=TP_ATOL)


def test_kv_sharded_decode_matches_tp1():
    """The device failure, reduced: decode with two local KV heads at TP>1."""
    config = _kv_sharded_config()
    checkpoint = _checkpoint(config)
    hidden, positions = _inputs(config, tokens=1)
    metadata = _metadata(config, 1, is_decode=True)

    expected = _reference(config, checkpoint, hidden, positions, metadata)
    actual = _sharded(
        config, checkpoint, hidden, positions, metadata, _FakeTPGroup(2),
        is_decode=True,
    )
    torch.testing.assert_close(actual, expected, rtol=TP_RTOL, atol=TP_ATOL)


def _prefill_then_decode(config, checkpoint, group, prompt_tokens, steps):
    """Prefill, then ``steps`` decode steps, on layers that persist per rank.

    The single-step decode tests above start from a zero cache. The device
    failure did not: generation token 0 (from prefill) was clean and the error
    appeared from token 1, i.e. in decode steps reading a cache that prefill had
    written. That continuity -- across ranks -- is what this exercises.
    """
    world = group.world_size
    hidden, positions = _inputs(config, tokens=prompt_tokens)
    decode_hidden, _ = _inputs(config, tokens=steps, seed=9)

    def body(rank):
        layer = _build_layer(config, checkpoint, rank)
        outputs = []

        local = hidden
        if world > 1:
            width = prompt_tokens // world
            local = hidden[rank * width : (rank + 1) * width].contiguous()
        with torch.no_grad():
            outputs.append(
                layer(
                    local,
                    positions=positions,
                    position_embeddings=_position_embeddings(config, positions),
                    attn_metadata=_metadata(config, prompt_tokens),
                )
            )

            for step in range(steps):
                index = prompt_tokens + step
                pos = torch.tensor([index], dtype=torch.int32)
                outputs.append(
                    layer(
                        decode_hidden[step : step + 1],
                        positions=pos,
                        position_embeddings=_position_embeddings(config, pos),
                        attn_metadata=_metadata(
                            config, 1, is_decode=True, start=index,
                            cached_seq_len=index,
                        ),
                    )
                )
        return outputs

    results = _run_ranks(group, body)
    # Prefill output is SP-partitioned; decode outputs are all-reduced copies.
    prefill = torch.cat([r[0] for r in results], dim=0) if world > 1 else results[0][0]
    decodes = [results[0][i] for i in range(1, steps + 1)]
    return prefill, decodes


def test_kv_sharded_prefill_then_decode_matches_tp1():
    """Decode steps reading a prefill-written cache, with KV heads sharded."""
    config = _kv_sharded_config()
    checkpoint = _checkpoint(config)
    steps = 4

    expected_prefill, expected_decodes = _prefill_then_decode(
        config, checkpoint, _FakeTPGroup(1), TOKENS, steps
    )
    actual_prefill, actual_decodes = _prefill_then_decode(
        config, checkpoint, _FakeTPGroup(2), TOKENS, steps
    )

    torch.testing.assert_close(
        actual_prefill, expected_prefill, rtol=TP_RTOL, atol=TP_ATOL
    )
    for step, (actual, expected) in enumerate(zip(actual_decodes, expected_decodes)):
        torch.testing.assert_close(
            actual, expected, rtol=TP_RTOL, atol=TP_ATOL,
            msg=lambda m, s=step: f"decode step {s} diverged\n{m}",
        )
