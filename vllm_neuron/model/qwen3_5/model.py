# SPDX-License-Identifier: Apache-2.0
"""
Qwen3.5 text decoder for the Neuron backend.

A 3:1 hybrid stack: three Gated DeltaNet layers carrying a recurrent state for
every one full-attention layer carrying a paged KV cache. Two cache groups are
declared, and every layer index belongs to exactly one of them.

  # >>> PARALLELISM: ... <<<   reusable parallelism code
  # <-- MODEL-SPECIFIC: ...    Qwen3.5-specific

Deliberate departures from ``vllm_neuron/model/qwen3``:

*The fused decode megakernel is not used.* ``NF.attention_decode`` fuses the QKV
projection, RoPE and ``o_proj`` into one call. Qwen3.5 needs partial RoPE
(rotating 64 of 256 channels, pairing i with i+32) which the kernel's
``head_dim // 2``-wide cos/sin cannot express, and an output gate applied
between attention and ``o_proj``, which the fused ``W_out`` leaves nowhere to
insert. Correctness first; fusing is a later, measured change.

*The segmented-attention kernel is unavailable, but chunked prefill is not.*
``attention_segmented_cte`` raises above head_dim 128 -- a head must fit in one
SBUF partition -- and Qwen3.5's is 256. So prefill-with-context does not go
through that kernel; it goes through ``cached_prefill_attention``, which
gathers the whole addressable context, masks by absolute position, and bounds
the score matrix by tiling the *query* axis rather than the key axis. Selected
by ``Qwen3_5Attention.reads_cache_on_prefill`` whenever the engine may hand
this graph prior context -- chunked prefill or a prefix-cache hit.

*Every cache read is a fixed-size gather plus a mask.* No Python ``int`` derived
from ``cached_seq_len`` may size a slice: nine consecutive DeepSeek-V4 device
runs were spent removing exactly that
(docs/model-dev/deepseek-v4-024-device-validation.md).
"""

import logging
import math

import torch
from torch import nn
from transformers import PretrainedConfig

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from vllm_neuron.model.kv_cache import CacheKind, KVSpec, LayerSpec
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.parallel.pipeline import PipelineStage, pipeline_stage_or_none
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import set_weight_loader, sharding_weight_loader

from .attention import (
    Qwen3_5RMSNorm,
    Qwen3_5RotaryEmbedding,
    apply_output_gate,
    apply_partial_rotary_pos_emb,
    cached_prefill_attention,
    double_freqs,
    split_query_and_gate,
)
from .config import FULL_ATTENTION, LINEAR_ATTENTION, Qwen3_5TextConfig
from .gated_deltanet import Qwen3_5GatedDeltaNet
from .parallel import resolve_sharding, resolve_tp_context
from .quantization import WeightFormat
from .weight_loaders import (
    gated_o_proj_weight_loader,
    gated_qkv_weight_loader,
    needs_plus_one_fold,
    norm_plus_one_loader,
    plain_loader,
    text_weight_mappings,
)
from .weight_loaders_fp8_checkpoint import adapt_for_block_fp8_checkpoint

logger = logging.getLogger(__name__)


#: Widest QKV output width this model hands ``NF.qkv_proj`` in one call.
#:
#: Deliberately well inside the verified region rather than at the edge of it.
#: Measured on device at H=5120, T=256, FP8 ROW, against a scale-aware CPU
#: reference -- note that these are *numerical* results, not compile results:
#:
#:   512 / 1024 / 1536 / 2048 / 2560 / 2688 / 2816   0.23% -- correct
#:   2944                                            RuntimeError
#:   3072                                            122%  -- COMPILES, WRONG
#:   3584                                            SBUF budget exceeded
#:
#: So above 2816 the kernel either fails loudly or, at 3072, silently returns
#: wrong numbers. 3072 is exactly this model's ``q_gate_size`` at TP=4, so a
#: split on the q/gate-versus-KV seam lands the large half precisely on the
#: broken width -- which is how it was found. 2048 keeps TP=8's fused width
#: (2048) in a single call while splitting TP=4's 3584 into two 1792-wide
#: calls, both verified.
_MAX_FUSED_QKV_WIDTH = 2048

#: QKV chunk boundaries are kept 128-aligned. Every width measured correct
#: above is a multiple of 128, and the partition dimension is 128, so an
#: unaligned chunk would be testing an untested shape class.
_QKV_CHUNK_ALIGN = 128


def _qkv_chunks(width: int) -> list[tuple[int, int]]:
    """Split ``width`` into as few 128-aligned chunks as the width cap allows.

    Balanced rather than greedy: 3584 becomes 1792 + 1792, not 2048 + 1536.
    Both are inside the verified region either way, but keeping the chunks
    even means a width that needs splitting cannot leave one chunk sitting
    just under the cap, where the measured region is thinnest.
    """
    if width <= _MAX_FUSED_QKV_WIDTH:
        return [(0, width)]
    num_chunks = math.ceil(width / _MAX_FUSED_QKV_WIDTH)
    per_chunk = (
        math.ceil(width / num_chunks / _QKV_CHUNK_ALIGN) * _QKV_CHUNK_ALIGN
    )
    bounds = []
    lo = 0
    while lo < width:
        hi = min(width, lo + per_chunk)
        bounds.append((lo, hi))
        lo = hi
    return bounds


def attention_layer_name(index: int) -> str:
    return f"layers.{index}.self_attn"


def linear_layer_name(index: int) -> str:
    return f"layers.{index}.linear_attn"


# ===========================================================================
# Dense MLP
# ===========================================================================


class Qwen3_5MLP(nn.Module):
    """SwiGLU MLP, present on every layer of both kinds.

    >>> PARALLELISM: intermediate dim sharded across TP; SP collectives. <<<
    """

    #: Whether this module applies the post-attention RMSNorm itself. False
    #: here: the decoder layer normalizes and hands over the result. The FP8
    #: subclass sets it True, because on prefill its norm is fused with the
    #: activation quantization that the CTE kernel requires.
    owns_post_attention_norm = False

    def __init__(self, config: Qwen3_5TextConfig, policy):
        super().__init__()
        tp = resolve_tp_context()
        self.tp_group = tp.group
        self.world_size = tp.world_size
        self.hidden_size = config.hidden_size
        self.intermediate_per_rank = policy.intermediate_per_rank

        dtype = config.torch_dtype
        self.gate_proj_weight = nn.Parameter(
            torch.empty(config.hidden_size, self.intermediate_per_rank, dtype=dtype)
        )
        self.up_proj_weight = nn.Parameter(
            torch.empty(config.hidden_size, self.intermediate_per_rank, dtype=dtype)
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(self.intermediate_per_rank, config.hidden_size, dtype=dtype)
        )

        gate_up_loader = sharding_weight_loader(
            shard_dim=1,
            shard_size=self.intermediate_per_rank,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )
        down_loader = sharding_weight_loader(
            shard_dim=0,
            shard_size=self.intermediate_per_rank,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )
        set_weight_loader(self.gate_proj_weight, gate_up_loader)
        set_weight_loader(self.up_proj_weight, gate_up_loader)
        set_weight_loader(self.down_proj_weight, down_loader)

    def _mlp(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """The projection itself, isolated so a quantized subclass can swap it.

        Everything around it -- the sequence-parallel all_gather on the way in
        and the reduce_scatter/all_reduce on the way out -- is precision
        independent, so ``model_fp8.Qwen3_5MLPFP8`` overrides only this.
        """
        return NF.mlp(
            hidden_states,
            self.gate_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
        )

    def forward(self, hidden_states: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        output = self._mlp(hidden_states)

        if self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                # Assign: vLLM documents all_reduce as out-of-place ("we always
                # make the all-reduce operation out-of-place",
                # parallel_state.py:632). It happens to mutate in place today
                # only because Neuron leaves use_custom_op_call False and the
                # base communicator does dist.all_reduce(input_); the
                # custom-op path returns a new tensor and would silently leave
                # this rank's un-reduced partial behind.
                output = self.tp_group.all_reduce(output)
        return output


# ===========================================================================
# Full attention
# ===========================================================================


class Qwen3_5Attention(nn.Module):
    """Gated GQA with per-head QK-norm and partial mRoPE.

    <-- MODEL-SPECIFIC: 24 Q / 4 KV heads at head_dim 256, an output gate
    interleaved per head in q_proj, and RoPE over only the leading 64 channels.
    """

    def __init__(self, config: Qwen3_5TextConfig, policy, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.config = config
        self.dtype = config.torch_dtype
        self.head_dim = config.head_dim
        self.rotary_dim = config.rotary_dim
        self.hidden_size = config.hidden_size
        self.scaling = config.head_dim**-0.5

        tp = resolve_tp_context()
        self.tp_group = tp.group
        self.world_size = tp.world_size

        self.q_heads_per_rank = policy.q_heads_per_rank
        self.kv_heads_per_rank = policy.kv_heads_per_rank
        self.num_kv_replicas = policy.num_kv_replicas
        self.num_kv_groups = self.q_heads_per_rank // self.kv_heads_per_rank

        # <-- MODEL-SPECIFIC: the query block is twice as wide as usual because
        # each head carries its gate alongside its query.
        self.q_gate_size = self.q_heads_per_rank * 2 * self.head_dim
        self.kv_size = self.kv_heads_per_rank * self.head_dim

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(
                config.hidden_size,
                self.q_gate_size + 2 * self.kv_size,
                dtype=self.dtype,
            )
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(
                self.q_heads_per_rank * self.head_dim,
                config.hidden_size,
                dtype=self.dtype,
            )
        )

        # Resolved once, at construction: whether a prefill forward may be
        # handed prior context in the cache, and must therefore read it. See
        # ``Qwen3_5TextConfig.has_cached_prefill_context`` for why this is a
        # static property and not a per-request test.
        self.reads_cache_on_prefill = config.has_cached_prefill_context

        self.q_norm = Qwen3_5RMSNorm(self.head_dim, config.rms_norm_eps, self.dtype)
        self.k_norm = Qwen3_5RMSNorm(self.head_dim, config.rms_norm_eps, self.dtype)

        self.k_cache = None
        self.v_cache = None

        set_weight_loader(
            self.qkv_proj_weight, gated_qkv_weight_loader(config, policy)
        )
        set_weight_loader(
            self.o_proj_weight, gated_o_proj_weight_loader(config, policy)
        )

    # -- the two matmul seams, isolated so a quantized subclass can swap them.
    # Everything between them -- QK-norm, RoPE, the attention kernel, the
    # output gate -- is precision independent and stays in one place.

    def _qkv_proj(self, hidden_states):
        return self._qkv_projection(hidden_states, self.qkv_proj_weight)

    def _qkv_projection(self, hidden_states, weights, scale=None, **kernel_kwargs):
        """The QKV projection, chunked along the output dim when it must be.

        The 27B at TP=4 has a fused width of 3584 -- ``q_gate_size`` 3072 plus
        two 256-wide KV blocks -- and ``NF.qkv_proj`` cannot run that on Trn2::

            [NCC_INKI016] SBUF budget exceeded even after reducing weight
            buffers: sbuf_tile_space_non_buffered=229380, available=212984

        Facts about *that* failure, each ruling out an otherwise plausible fix:

        * **Identical in BF16 and FP8**, byte for byte. Not a quantization
          problem; FP8 neither causes nor worsens it.
        * **Independent of the prefill bucket** -- the same at T=128 and
          T=2048. A smaller bucket does not help.
        * No SBUF knob lifts it: ``use_auto_allocation``,
          ``sbm_use_auto_alloc`` and ``sbm_default_stack_alloc`` all leave
          ``available`` at 212984, and ``sbm_*_bound`` only lowers it.
        * Pipeline parallelism does not help: PP keeps TP=4 *per stage*, so
          every stage's shard is still 3584. So this is not a topology the
          plan's TP=4 x PP=4 could have avoided.

        Narrowing the call is what works, and the *width matters more than the
        seam*. The obvious split -- at ``q_gate_size``, separating q+gate from
        KV -- is wrong, because ``q_gate_size`` is 3072 at TP=4 and FP8 ROW at
        width 3072 compiles cleanly and returns numbers that are 122% off.
        See ``_MAX_FUSED_QKV_WIDTH`` for the measured width table. So the
        output is chunked into pieces that are all inside the verified region
        instead: 3584 becomes two 1792-wide calls.

        The chunking is exactly equivalent, and BF16 confirms that
        independently -- a split BF16 call is bitwise identical to the fused
        one (0.0000%). Chunks are disjoint output columns of one matmul; this
        model uses ``NF.qkv_proj`` as a pure projection, applying QK-norm and
        RoPE afterwards in ``_project`` rather than in the kernel; and a ROW
        scale is per output channel, so it slices with its columns.
        Concatenating in order reproduces the layout ``_project`` then slices,
        which is why the seam need not be semantically meaningful.

        Only taken when needed -- TP=8's 2048 stays a single call.
        """
        fused_width = weights.shape[1]
        if fused_width <= _MAX_FUSED_QKV_WIDTH:
            return NF.qkv_proj(
                hidden=hidden_states.unsqueeze(0),
                qkv_weights=weights,
                bias=None,
                **({"qkv_w_scale": scale} if scale is not None else {}),
                **kernel_kwargs,
            ).squeeze(0)

        outputs = []
        for lo, hi in _qkv_chunks(fused_width):
            part_scale = None if scale is None else scale[:, lo:hi]
            outputs.append(
                NF.qkv_proj(
                    hidden=hidden_states.unsqueeze(0),
                    qkv_weights=weights[:, lo:hi],
                    bias=None,
                    **({"qkv_w_scale": part_scale} if part_scale is not None else {}),
                    **kernel_kwargs,
                ).squeeze(0)
            )
        return torch.cat(outputs, dim=-1)

    def _out_proj(self, attn_output):
        return NF.o_proj(
            attn_output.unsqueeze(0), self.o_proj_weight, None
        ).squeeze(0)

    # -- projection + norm + rope, shared by both paths --------------------

    def _project(self, hidden_states, cos, sin):
        tokens = hidden_states.shape[0]

        qkv = self._qkv_proj(hidden_states)

        # Explicit slices: Tensor.split with a list of sizes is divergence #1.
        qg = qkv[..., : self.q_gate_size]
        k = qkv[..., self.q_gate_size : self.q_gate_size + self.kv_size]
        v = qkv[..., self.q_gate_size + self.kv_size :]

        query, gate = split_query_and_gate(qg, self.q_heads_per_rank, self.head_dim)
        gate = gate.reshape(tokens, -1)

        query = self.q_norm(query).transpose(0, 1)  # [Nq, T, D]
        key = self.k_norm(
            k.view(tokens, self.kv_heads_per_rank, self.head_dim)
        ).transpose(0, 1)
        value = v.view(tokens, self.kv_heads_per_rank, self.head_dim).transpose(0, 1)

        query = apply_partial_rotary_pos_emb(query, cos, sin, self.rotary_dim)
        key = apply_partial_rotary_pos_emb(key, cos, sin, self.rotary_dim)
        return query, key, value, gate

    def _write_cache(self, key, value, slot_mapping, block_size):
        block_indices = slot_mapping // block_size
        position_indices = slot_mapping % block_size
        heads = self.kv_heads_per_rank

        k_flat = key.reshape(-1, self.head_dim).to(self.k_cache.dtype)
        v_flat = value.reshape(-1, self.head_dim).to(self.v_cache.dtype)

        head_idx = torch.arange(
            heads, dtype=torch.long, device=key.device
        ).repeat_interleave(slot_mapping.shape[0])
        block_idx = block_indices.repeat(heads)
        pos_idx = position_indices.repeat(heads)

        self.k_cache.index_put_((block_idx, head_idx, pos_idx), k_flat)
        self.v_cache.index_put_((block_idx, head_idx, pos_idx), v_flat)

    def _gather_cache(self, block_table):
        """Fixed-size gather of the whole addressable context, then mask.

        Deliberately reads every block the table can address rather than
        ``cached_seq_len`` blocks: a Python-int length would be a data-dependent
        shape and Dynamo would refuse to trace it. Validity is applied as a mask
        downstream, never as a slice.
        """
        # k_cache: [num_blocks, heads, block_size, head_dim]
        gathered_k = self.k_cache[block_table]  # [B, NB, H, BS, D]
        gathered_v = self.v_cache[block_table]
        b, nb, h, bs, d = gathered_k.shape
        gathered_k = gathered_k.permute(0, 2, 1, 3, 4).reshape(b, h, nb * bs, d)
        gathered_v = gathered_v.permute(0, 2, 1, 3, 4).reshape(b, h, nb * bs, d)
        return gathered_k, gathered_v

    def forward(self, hidden_states, positions, position_embeddings, attn_metadata):
        meta = attn_metadata[attention_layer_name(self.layer_idx)]
        is_decode = meta["max_query_len"] <= meta["decode_token_threshold"]

        cos, sin = position_embeddings
        cos, sin = double_freqs(cos, sin)

        if is_decode:
            return self.forward_decode(hidden_states, positions, cos, sin, meta)

        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return self.forward_prefill(hidden_states, cos, sin, meta, positions)

    def forward_prefill(self, hidden_states, cos, sin, meta, positions=None):
        hidden_states = hidden_states.to(self.dtype)
        query, key, value, gate = self._project(hidden_states, cos, sin)

        self._write_cache(key, value, meta["slot_mapping"], meta["block_size"])

        # Either the engine told this graph it may see prior context, or this
        # particular metadata carries a segment size. The first is the durable
        # signal and the second is kept because callers that build metadata by
        # hand -- the oracle and paged-state tests, `run_cached_prefill_device`
        # -- set it without going through the factory that resolves the first.
        if self.reads_cache_on_prefill or meta.get("kv_segment_size", 0) > 0:
            if positions is None:
                raise ValueError("cached prefill requires absolute positions")
            if meta["block_table_tensor"].shape[0] != 1:
                # The scheduler contract: one prefill request per batch, with
                # decode batches scheduled separately. Prefill is never padded
                # up to a `num_seqs` bucket -- `get_decode_padded_batch_size`
                # returns `num_reqs` unchanged once the query length exceeds
                # the decode threshold -- so more than one row here means the
                # contract changed, not that a row is padding.
                raise ValueError(
                    "cached prefill requires one request per batch; got "
                    f"{meta['block_table_tensor'].shape[0]} block-table rows"
                )
            cached_k, cached_v = self._gather_cache(meta["block_table_tensor"])
            key_rep = cached_k[0].repeat_interleave(self.num_kv_groups, dim=0)
            value_rep = cached_v[0].repeat_interleave(self.num_kv_groups, dim=0)
            attn_output = cached_prefill_attention(
                query, key_rep, value_rep, positions, self.scaling
            ).transpose(1, 2)
        else:
            key_rep = key.repeat_interleave(self.num_kv_groups, dim=0)
            value_rep = value.repeat_interleave(self.num_kv_groups, dim=0)
            attn_output = NF.flash_attention(
                query.transpose(1, 2),
                key_rep.transpose(1, 2),
                value_rep,
                scale=self.scaling,
                tp_q=False,
                tp_out=True,
            )

        # <-- MODEL-SPECIFIC: with tp_out=True the kernel returns head-major
        # [Nh, D, T]. qwen3 hands that straight to NF.o_proj, which accepts it
        # as the [B, N, D, S] form -- but the output gate has to be applied
        # *before* o_proj and is token-major [T, Nh * D], so the layout has to
        # be converted here rather than deferred. A plain reshape would
        # silently interleave heads with positions.
        attn_output = attn_output.permute(2, 0, 1).reshape(
            hidden_states.shape[0], -1
        )
        attn_output = apply_output_gate(attn_output, gate)
        attn_output = self._out_proj(attn_output)

        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)
        return attn_output.contiguous()

    def forward_decode(self, hidden_states, positions, cos, sin, meta):
        hidden_states = hidden_states.to(self.dtype)
        block_table = meta["block_table_tensor"]
        batch = block_table.shape[0]
        tokens = hidden_states.shape[0]
        steps = tokens // batch

        query, key, value, gate = self._project(hidden_states, cos, sin)
        self._write_cache(key, value, meta["slot_mapping"], meta["block_size"])

        gathered_k, gathered_v = self._gather_cache(block_table)
        context = gathered_k.shape[2]

        # [Nq, T, D] -> [B, Nq, steps, D]
        q = query.transpose(0, 1).reshape(batch, steps, self.q_heads_per_rank, -1)
        q = q.transpose(1, 2)

        k = gathered_k.repeat_interleave(self.num_kv_groups, dim=1)
        v = gathered_v.repeat_interleave(self.num_kv_groups, dim=1)

        scores = torch.matmul(q.float(), k.transpose(-1, -2).float()) * self.scaling

        # Mask by absolute position: a key slot is visible only at or before the
        # query's position. Built from tensors, never from a Python length.
        key_pos = torch.arange(context, device=scores.device).view(1, 1, 1, context)
        query_pos = positions.view(batch, 1, steps, 1)
        scores = scores.masked_fill(key_pos > query_pos, float("-inf"))

        probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(v.dtype)
        attn_output = torch.matmul(probs, v)  # [B, Nq, steps, D]

        attn_output = attn_output.transpose(1, 2).reshape(tokens, -1)
        attn_output = apply_output_gate(attn_output, gate)
        attn_output = self._out_proj(attn_output)

        if self.world_size > 1:
            # Assign -- see the note in Qwen3_5MLP.forward.
            attn_output = self.tp_group.all_reduce(attn_output)
        return attn_output


# ===========================================================================
# Decoder layer
# ===========================================================================


class Qwen3_5DecoderLayer(nn.Module):
    """One layer of either kind. The MLP and the norms are identical for both."""

    def __init__(self, config: Qwen3_5TextConfig, policy, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]

        self.input_layernorm = Qwen3_5RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = Qwen3_5RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )

        # Imported here, not at module scope: model_fp8 subclasses the two
        # classes defined above, so a top-level import would be circular.
        from .model_fp8 import resolve_module_classes

        neuron_config = config.neuron_config
        attention_cls, mlp_cls = resolve_module_classes(
            getattr(neuron_config, "quantization", None) if neuron_config else None,
            getattr(neuron_config, "modules_to_not_convert", None)
            if neuron_config
            else None,
        )

        if self.layer_type == FULL_ATTENTION:
            self.self_attn = attention_cls(config, policy, layer_idx)
        else:
            # The GatedDeltaNet projections are plain nn.Linear with no kernel
            # quantization path, so linear-attention layers stay BF16
            # regardless of the requested precision.
            self.linear_attn = Qwen3_5GatedDeltaNet(config, layer_idx, policy)

        self.mlp = mlp_cls(config, policy)
        if self.mlp.owns_post_attention_norm:
            # Hand over the module, not a copy of its tensor: the checkpoint
            # mapping and the HF ``+1`` fold stay in one place.
            self.mlp.bind_post_attention_norm(self.post_attention_layernorm)

    @property
    def is_linear(self) -> bool:
        return self.layer_type == LINEAR_ATTENTION

    def _is_decode(self, attn_metadata) -> bool:
        # Both kinds read the schedule from the full-attention group, which is
        # the one that always exists.
        for key, meta in attn_metadata.items():
            if key.endswith("self_attn"):
                return meta["max_query_len"] <= meta["decode_token_threshold"]
        raise KeyError("no full-attention metadata group present")

    def forward(self, hidden_states, positions, position_embeddings, attn_metadata):
        is_decode = self._is_decode(attn_metadata)

        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        if self.is_linear:
            # The state tensors are bound onto the module by bind_kv_cache.
            hidden_states = self.linear_attn.forward_paged(
                hidden_states, attn_metadata, is_decode=is_decode
            )
        else:
            hidden_states = self.self_attn(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        hidden_states = residual + hidden_states

        residual = hidden_states
        if not self.mlp.owns_post_attention_norm:
            hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states, is_prefill=not is_decode)
        return residual + hidden_states


# ===========================================================================
# Backbone
# ===========================================================================


class Qwen3_5TextModel(nn.Module):
    def __init__(self, config: Qwen3_5TextConfig, policy):
        super().__init__()
        self.config = config
        tp = resolve_tp_context()
        self.tp_group = tp.group
        self.world_size = tp.world_size
        self.rank = tp.rank

        # >>> PARALLELISM: PP -- which decoder layers does this process own? <<<
        # Resolved once and never recomputed: module names, the KV spec, the
        # checkpoint mapping and the compiled graph are all built against this
        # one answer. Absent a descriptor (CPU construction, tooling, unit
        # tests) the model is whole, which is exactly PP=1.
        stage = pipeline_stage_or_none()
        if stage is None or not stage.enabled:
            stage = PipelineStage.single(
                config.num_hidden_layers,
                tensor_parallel_size=(
                    stage.tensor_parallel_size if stage is not None else 1
                ),
            )
        elif stage.num_layers != config.num_hidden_layers:
            # A partition that does not match the model about to be built is
            # unrecoverable: the layer IDs this stage would instantiate, and
            # the caches vLLM already sized, came from the other number.
            raise ValueError(
                f"pipeline stage was partitioned over {stage.num_layers} "
                f"decoder layers but this model has {config.num_hidden_layers}"
            )
        self.stage = stage

        # >>> PARALLELISM: PP -- token embedding on the first stage only <<<
        # Tokens enter the pipeline once; later stages receive hidden states,
        # so building the table there would only reserve HBM for something
        # nothing reads. For this model that is 248320 x 5120.
        self.embed_tokens = (
            VocabDimShardedEmbedding(
                vocab_size=config.vocab_size,
                embed_dim=config.hidden_size,
                dtype=config.torch_dtype,
                tp_group=tp.device_group,
            )
            if self.stage.is_first
            else None
        )
        if self.embed_tokens is not None:
            set_weight_loader(
                self.embed_tokens.weight,
                sharding_weight_loader(
                    shard_dim=0,
                    shard_size=self.embed_tokens.vocab_size_per_rank,
                    num_shards=self.world_size,
                    is_storage_transposed=False,
                    pad_shard=True,
                ),
            )

        # >>> PARALLELISM: PP -- only this stage's contiguous layer run <<<
        # A ModuleDict keyed by the *global* layer ID, not a ModuleList. The
        # names it produces ("layers.12.self_attn") stay global, so checkpoint
        # mappings, KV-cache layer names and the compiled graph's parameter
        # names mean the same thing on every stage. That matters more here
        # than for a uniform model: ``config.layer_types[i]`` decides whether
        # layer i is full-attention or GatedDeltaNet, so a stage that
        # renumbered its layers would build the wrong *kind* of layer.
        # At PP=1 the keys are "0".."N-1" and the parameter names are
        # identical to the ModuleList this replaces.
        self.layers = nn.ModuleDict(
            {
                str(i): Qwen3_5DecoderLayer(config, policy, i)
                for i in self.stage.layer_ids
            }
        )

        # >>> PARALLELISM: PP -- final norm on the last stage only <<<
        self.norm = (
            Qwen3_5RMSNorm(
                config.hidden_size, config.rms_norm_eps, config.torch_dtype
            )
            if self.stage.is_last
            else None
        )
        self.rotary_emb = Qwen3_5RotaryEmbedding(config)
        self._require_schedulable_stage()

    # -- stage-local layer access ------------------------------------------
    # Everything that used to enumerate ``layers`` goes through these, so no
    # caller has to know whether it holds the whole model or one stage of it.

    def owned_layers(self):
        """Yield ``(global_layer_id, layer_module)`` for this stage, in order."""
        for global_id in self.stage.layer_ids:
            yield global_id, self.layers[str(global_id)]

    @property
    def first_layer_name(self) -> str:
        """Attention-metadata key for this stage's first owned layer.

        The runner keys attention metadata by the KV-cache layer names it got
        from ``get_kv_spec``, which are global. This model has two kinds of
        layer, so the key depends on which kind the stage's first layer is --
        a stage starting on a GatedDeltaNet layer has no ``self_attn`` entry
        for it at all.
        """
        first = self.stage.first_layer
        if self.config.layer_types[first] == FULL_ATTENTION:
            return attention_layer_name(first)
        return linear_layer_name(first)

    def _schedule_metadata(self, attn_metadata):
        """The metadata entry this stage reads the prefill/decode split from.

        Only a **full-attention** entry carries ``max_query_len`` and
        ``decode_token_threshold``; the GatedDeltaNet groups declare a
        per-request state cache and carry just a block table and cached
        length. So a stage must own at least one full-attention layer to know
        whether it is prefilling -- which ``_require_schedulable_stage``
        checks at construction, rather than letting it fail here with a
        ``KeyError`` on the first forward.
        """
        for global_id, _ in self.owned_layers():
            if self.config.layer_types[global_id] == FULL_ATTENTION:
                key = attention_layer_name(global_id)
                if key in attn_metadata:
                    return attn_metadata[key]
        raise KeyError(
            "no full-attention metadata for any layer owned by "
            f"{self.stage.describe()} (layers {list(self.stage.layer_ids)}); "
            "the prefill/decode split cannot be read from a GatedDeltaNet "
            "entry, which carries no max_query_len"
        )

    def _require_schedulable_stage(self) -> None:
        """Every stage must own at least one full-attention layer.

        Not an arbitrary restriction: the prefill/decode split is only present
        in a full-attention metadata entry, and under pipeline parallelism a
        stage receives metadata for the layers it declared and no others. A
        stage of only GatedDeltaNet layers therefore has no way to learn
        whether it is prefilling.

        In practice this constrains nothing real. ``full_attention_interval``
        is 4, so any stage of 4 or more consecutive layers contains one; the
        27B's [16,16,16,16] gives each stage four. It bites only on tiny
        fixtures, and it is much better to say so here than to fail on the
        first forward with a missing metadata key.
        """
        if not self.stage.enabled:
            return
        owned_kinds = [self.config.layer_types[i] for i in self.stage.layer_ids]
        if FULL_ATTENTION not in owned_kinds:
            raise ValueError(
                f"{self.stage.describe()} owns layers "
                f"{list(self.stage.layer_ids)}, none of which is a "
                "full-attention layer. The prefill/decode split is carried "
                "only in full-attention metadata, so such a stage cannot "
                "schedule. Partition into stages of at least "
                f"full_attention_interval "
                f"({getattr(self.config, 'full_attention_interval', 4)}) "
                "layers, or set neuron_config.pipeline_layer_counts so that "
                "every stage spans one."
            )

    def forward(
        self,
        input_ids,
        positions,
        attn_metadata=None,
        rank=None,
        inputs_embeds=None,
        is_token_ids=None,
        rotary_position_ids=None,
        hidden_states_in=None,
    ):
        meta = self._schedule_metadata(attn_metadata)
        is_prefill = meta["max_query_len"] > meta["decode_token_threshold"]

        if self.stage.is_first:
            hidden_states = self.embed_tokens(
                input_ids, scatter_tokens=is_prefill, rank=rank
            )

            if (
                is_prefill
                and self.world_size > 1
                and inputs_embeds is not None
                and is_token_ids is not None
            ):
                local_len = hidden_states.shape[0]
                start = self.rank * local_len
                inputs_embeds = inputs_embeds[start : start + local_len]
                is_token_ids = is_token_ids[start : start + local_len]

            hidden_states = NF.merge_prompt_embeds(
                hidden_states, inputs_embeds, is_token_ids
            )
        else:
            # >>> PARALLELISM: PP -- the pipeline supplies this stage's input <<<
            # The transport preserved the sending stage's layout exactly, so
            # this tensor is already what the first owned decoder layer expects
            # and needs no re-scatter. Note the sending stage has *not*
            # all-gathered: the gather below is the last stage's business, so
            # under SP what crosses the boundary is this rank's shard.
            if hidden_states_in is None:
                raise ValueError(
                    f"{self.stage.describe()} requires incoming hidden states "
                    "from the previous stage, but none were provided."
                )
            hidden_states = hidden_states_in
            # Prompt embeddings were merged into the token embedding on stage
            # 0; by here they are already part of the activations.
            inputs_embeds = None
            is_token_ids = None

        # <-- MODEL-SPECIFIC: mRoPE. Text-only inputs carry the same value on
        # all three axes, so 1-D positions are a valid degenerate case.
        rope_positions = (
            rotary_position_ids if rotary_position_ids is not None else positions
        )
        position_embeddings = self.rotary_emb(
            rope_positions, device=hidden_states.device, dtype=hidden_states.dtype
        )

        for _, layer in self.owned_layers():
            hidden_states = layer(
                hidden_states, positions, position_embeddings, attn_metadata
            )

        # >>> PARALLELISM: PP -- an intermediate stage stops after its layers <<<
        # No final norm and no all-gather: whatever this stage computed is the
        # next stage's input, in the same layout, and normalizing early would
        # apply the final norm once per stage instead of once per token.
        if not self.stage.is_last:
            return hidden_states, []

        hidden_states = self.norm(hidden_states)

        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states, []


# ===========================================================================
# LM head, cache declaration, weight loading
# ===========================================================================


class Qwen3_5TextForCausalLM(nn.Module):
    """Qwen3.5-family text decoder with an LM head.

    ``requires_independent_kv_cache_tensors`` is set because the linear layers
    write their state functionally: Neuron's alias-output rewrite lets a later
    whole-view output clobber preceding state when raw byte pools are shared
    between cache groups
    (docs/model-dev/deepseek-v4-tiny-tp1-neuron-investigation.md).

    The independent tensors use compact per-group backing. The runner remaps
    scheduler block IDs to those physical pages before the graph sees block
    tables or slot mappings; otherwise every layer would expose the complete
    allocator pool in the compiled signature.
    """

    requires_independent_kv_cache_tensors = True
    requires_compact_kv_cache_tensors = True

    def __init__(self, config: Qwen3_5TextConfig):
        super().__init__()
        self.config = config
        tp = resolve_tp_context()
        self.tp_group = tp.group
        self.world_size = tp.world_size
        self.rank = tp.rank

        # Both layer kinds consume this: full attention pads its 24 query
        # heads up to a multiple of the degree, and the Gated DeltaNet shards
        # its 16 key / 48 value heads, falling back to splitting each value
        # head's dimension once the degree exceeds 16.
        self.policy = resolve_sharding(config, self.world_size)

        self.model = Qwen3_5TextModel(config, self.policy)

        self.on_device_sampling_config = (
            config.neuron_config.on_device_sampling_config
            if config.neuron_config
            else None
        )
        self._gather_logits = (
            config.neuron_config is not None and config.neuron_config.max_logprobs != 0
        )

        # >>> PARALLELISM: PP -- LM head and sampler on the last stage only <<<
        # 248320 x 5120 of output projection that only the stage producing
        # logits can use. Building it everywhere would reserve that HBM on
        # three stages that never read it.
        self.lm_head = (
            neuron_nn.ColumnParallelLinear(
                config.hidden_size,
                config.vocab_size,
                bias=False,
                dtype=config.torch_dtype,
                gather_output=not self.on_device_sampling_config,
                tp_group=tp.device_group,
            )
            if self.model.stage.is_last
            else None
        )
        if self.lm_head is not None:
            set_weight_loader(
                self.lm_head.weight,
                sharding_weight_loader(
                    shard_dim=0,
                    shard_size=config.vocab_size // self.world_size,
                    num_shards=self.world_size,
                    is_storage_transposed=False,
                ),
            )

        if self.on_device_sampling_config is not None and self.model.stage.is_last:
            self.sampler = Sampler(
                self.on_device_sampling_config,
                process_group=self.tp_group.device_group,
            )

        # Set by the runner when a speculative method drafts from the target's
        # activations. Off by default, and deliberately not inferred from the
        # presence of a speculative config: ordinary decoding must not pay for
        # an extra graph output, and a *different* method (EAGLE3's auxiliary
        # layers) wants a different tensor entirely.
        self.return_target_hidden_states = False

        self._install_norm_loaders()

    def set_return_target_hidden_states(self, enabled: bool = True) -> None:
        """Ask the forward to emit the tensor an MTP draft is conditioned on.

        That tensor is the **post-final-norm** hidden state -- the same one
        ``lm_head`` consumes, at ``hidden_size`` width. Not a pre-norm
        activation and not a concatenation of intermediate layers: upstream's
        predictor fuses it with an embedding of the same width, so both the
        normalization and the width are part of the contract.

        Returned for *every* scheduled position, not only the sampled ones. The
        draft's first pass runs over the whole batch to populate its own KV
        cache, and it needs the target's hidden state at each of those
        positions to do it; ``sampling_positions`` selects the rows to propose
        from afterwards.
        """
        self.return_target_hidden_states = enabled

    # -- speculative state -------------------------------------------------

    def enable_speculative_state_capture(
        self, enabled: bool = True, max_batch: int = 1, max_candidates: int = 2
    ) -> None:
        """Ask every recurrent layer to retain per-prefix state.

        Switched on only for a speculative method, because the scratch costs
        ``max_batch x (K+1) x H x Dk x Dv`` per GatedDeltaNet layer and
        ordinary decode has one candidate token and nothing to choose between.

        Must be called **after** ``bind_kv_cache``: the scratch is allocated
        on the state caches' device and dtype, and is written in place by the
        compiled graph rather than returned from it, so it has to exist before
        the graph is traced.
        """
        for _, layer in self.model.owned_layers():
            if layer.is_linear:
                layer.linear_attn.enable_prefix_state_capture(
                    enabled,
                    max_batch=max_batch,
                    max_candidates=max_candidates,
                )

    def commit_speculative_state(self, accepted_lengths) -> bool:
        """Roll every recurrent layer back to the accepted prefix.

        Must run after the rejection sampler and *before* the next forward or
        any prefix-cache publication: until it does, every GatedDeltaNet layer
        holds the state for the full candidate window, including the tokens
        that were rejected.

        Unlike the paged KV cache -- where a rejected token's slot is simply
        overwritten and hidden by the causal mask until then -- a recurrence
        has already folded each candidate into the state the next step resumes
        from. Skipping this produces no error and no visible corruption: it
        continues decoding from a state conditioned on rejected tokens.
        """
        committed = False
        for _, layer in self.model.owned_layers():
            if layer.is_linear:
                committed |= layer.linear_attn.commit_verified_state(
                    accepted_lengths
                )
        return committed

    def _install_norm_loaders(self):
        """Attach the ``+1`` fold to exactly the HF ``Qwen3_5RMSNorm`` weights."""
        for name, param in self.named_parameters():
            if name.endswith("linear_attn.norm.weight"):
                # Owned by Qwen3_5GatedDeltaNet, which installs a loader that
                # slices the weight to this rank's value width. Overwriting it
                # with plain_loader() here would hand every rank the full
                # 128-wide tensor and fail to load at tp=32.
                continue
            if name.endswith("norm.weight") or name.endswith("layernorm.weight"):
                loader = (
                    norm_plus_one_loader() if needs_plus_one_fold(name) else plain_loader()
                )
                set_weight_loader(param, loader)

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig | Qwen3_5TextConfig, neuron_config: NeuronConfig
    ):
        config = (
            hf_config
            if isinstance(hf_config, Qwen3_5TextConfig)
            else Qwen3_5TextConfig.from_configs(hf_config, neuron_config)
        )
        return cls(config)

    # -- forward -----------------------------------------------------------

    @torch.no_grad()
    def forward(
        self,
        input_ids,
        positions,
        inputs_embeds=None,
        is_token_ids=None,
        attn_metadata=None,
        sampling_positions=None,
        sampling_params=None,
        spec_decode_metadata=None,
        logit_mask=None,
        rank=None,
        rotary_position_ids=None,
        hidden_states_in=None,
        **kwargs,
    ):
        positions = positions.to(torch.int32)

        hidden_states, _ = self.model(
            input_ids,
            positions,
            attn_metadata=attn_metadata,
            rank=rank,
            inputs_embeds=inputs_embeds,
            is_token_ids=is_token_ids,
            rotary_position_ids=rotary_position_ids,
            hidden_states_in=hidden_states_in,
        )

        # >>> PARALLELISM: PP -- an intermediate stage returns activations <<<
        # No logits, no sampling: whatever this stage computed is the next
        # stage's input and nothing else. The runner ships it over the
        # pipeline transport, which is deliberately *outside* the compiled
        # forward, so each stage's graph stays a plain tensor-in/tensor-out
        # function with no collective at its edge.
        if not self.model.stage.is_last:
            return hidden_states

        # Captured before the index_select: the MTP draft needs every
        # scheduled position, not only the ones logits are taken at.
        draft_hidden_states = (
            hidden_states if self.return_target_hidden_states else None
        )

        hidden_states = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )
        logits = self.lm_head(hidden_states)

        if self.on_device_sampling_config is None:
            if draft_hidden_states is not None:
                return logits, draft_hidden_states
            return logits

        sampled = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )
        gathered = None
        if self._gather_logits and self.tp_group is not None:
            gathered = self.tp_group.all_gather(logits, dim=1)
        if draft_hidden_states is not None:
            # The arity the runner unpacks for a hidden-state-drafting method
            # whose target does *not* do its own rejection sampling:
            # (sampled, hidden_states, gathered_logits).
            return sampled, draft_hidden_states, gathered
        return sampled, gathered

    # -- mRoPE -------------------------------------------------------------

    def get_mrope_input_positions(self, input_tokens, mm_features):
        """Text-only mRoPE: all three axes carry the same position.

        vLLM decides ``uses_mrope`` from the presence of ``mrope_section`` in the
        config, which is true for every shipped Qwen3.5-family checkpoint even
        without a vision tower, so this must exist or ``_init_mrope_positions``
        raises.
        """
        length = len(input_tokens)
        positions = torch.arange(length, dtype=torch.int64)
        return positions[None, :].expand(3, length).contiguous(), 0

    # -- cache -------------------------------------------------------------

    def get_kv_spec(self) -> KVSpec:
        """Two groups: paged KV for full attention, per-request state for GDN.

        >>> PARALLELISM: PP -- only this stage's layers appear here. <<<
        vLLM merges the per-worker specs in the engine core, groups them over
        the whole model and sizes every worker's pool to the most constrained
        stage, so declaring only what this stage owns is both correct and what
        caps the block count at the tightest stage. The names stay global,
        which is what lets that merge line the stages up.

        Both cache groups are filtered, not just the paged one: a stage owns
        whichever kinds its layer run happens to contain, and with only every
        fourth layer full-attention a 16-layer stage typically owns 4 paged
        caches and 12 GatedDeltaNet states.
        """
        config = self.config
        policy = self.policy
        layers = []

        for i, _ in self.model.owned_layers():
            layer_type = config.layer_types[i]
            if layer_type == FULL_ATTENTION:
                layers.append(
                    LayerSpec(
                        name=attention_layer_name(i),
                        num_kv_heads=policy.kv_heads_per_rank,
                        head_size=config.head_dim,
                        dtype=config.torch_dtype,
                    )
                )
            else:
                # policy.conv_dim_per_rank, never config.conv_dim // tp: the
                # query and key halves are replicated when the value dim is
                # split, so the naive form undersizes this cache at tp=32 and
                # is correct at every smaller degree.
                conv_shape = (
                    policy.conv_dim_per_rank,
                    config.linear_conv_kernel_dim - 1,
                )
                recurrent_shape = (
                    policy.v_heads_per_rank,
                    config.linear_key_head_dim,
                    policy.v_dim_per_rank,
                )
                layers.append(
                    LayerSpec(
                        name=linear_layer_name(i),
                        num_kv_heads=1,
                        head_size=1,
                        dtype=config.state_dtype,
                        cache_kind=CacheKind.MAMBA,
                        state_shapes=(conv_shape, recurrent_shape),
                        # One dtype for both states, never a mixed pair. The
                        # runner carves the conv window and the recurrent state
                        # from a single raw page as two strided views over one
                        # storage (neuron_model_runner.py:8546, mirroring
                        # vLLM's gpu_model_runner.py:7160), and the model
                        # mutates both in place to persist them. Two views over
                        # one storage with *different* dtypes, each mutated, is
                        # rejected while tracing: "aot_autograd() does not yet
                        # handle input mutations on views with different
                        # dtypes". Note this is a tracer limitation, not a
                        # layout one -- vLLM's own MambaSpec takes a per-state
                        # dtype tuple and kda_state_dtype ships a genuinely
                        # mixed pair, because its state writes happen inside
                        # custom kernels the tracer never enters.
                        #
                        # Casting cannot dodge it: the write must still land
                        # back in the view, so the condition survives any cast
                        # of the value. Either both states move up to fp32 or
                        # both move down to bf16; config.mamba_state_dtype
                        # picks which, and every consumer upcasts to fp32
                        # internally either way. Giving each state its own
                        # allocation would lift the restriction entirely, but
                        # that changes cache accounting and is left open.
                        state_dtypes=(config.state_dtype, config.state_dtype),
                    )
                )
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        expected = {spec.name for spec in self.get_kv_spec().layers}
        missing = expected - set(kv_caches)
        if missing:
            raise KeyError(f"KV cache not initialized for: {sorted(missing)}")

        # Keyed by *global* layer ID, so a stage looks up exactly the caches
        # vLLM allocated for the layers it declared in ``get_kv_spec``. Using
        # a local index here would silently bind stage 1's layer 16 to the
        # caches belonging to layer 0 -- and since layer kind follows the
        # global index, it would often be the wrong *kind* of cache too.
        for i, layer in self.model.owned_layers():
            if layer.is_linear:
                conv_state, recurrent_state = kv_caches[linear_layer_name(i)]
                layer.linear_attn.conv_state_cache = conv_state
                layer.linear_attn.recurrent_state_cache = recurrent_state
            else:
                k_cache, v_cache = kv_caches[attention_layer_name(i)]
                layer.self_attn.k_cache = k_cache
                layer.self_attn.v_cache = v_cache

    # -- weights -----------------------------------------------------------

    def _stage_owns_parameter(self, name: str) -> bool:
        """Whether this stage holds the parameter ``name`` refers to.

        Decided by matching the name against what was actually built, rather
        than by re-deriving ownership rules: ``named_parameters()`` is the
        authority on which tensors exist here, and a second set of rules could
        disagree with it.
        """
        if not hasattr(self, "_owned_parameter_names"):
            self._owned_parameter_names = {n for n, _ in self.named_parameters()}
        return name in self._owned_parameter_names

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        mappings = text_weight_mappings(self.config)

        # >>> PARALLELISM: PP -- map only what this stage actually holds. <<<
        # ``load_sharded_pipelined`` walks ``model.named_parameters()``, so an
        # unowned entry would never be *loaded*; restricting anyway keeps the
        # unexpected/missing-key bookkeeping meaningful, which is the only
        # signal that a stage failed to fill something it does own.
        mappings = {
            name: keys
            for name, keys in mappings.items()
            if self._stage_owns_parameter(name)
        }
        mappings.update(self._fp8_scale_mappings(mappings))

        # A checkpoint that is *already* FP8 stores one scale per 128x128 tile
        # in a separate ``weight_scale_inv`` tensor, which nothing above reads:
        # the mappings name only ``.weight`` keys. Left alone, every scale
        # lands in ``unexpected_keys`` and the FP8 bytes get cast to bf16 as if
        # they were magnitudes. This adds the scale keys and wraps each
        # affected loader so its slices arrive dequantized, leaving what the
        # loader then does -- sharding, fusion, ROW requantization -- untouched.
        # Applied after the scale mappings above so the derived ROW-scale
        # parameters are rewritten too.
        spec = getattr(self.config, "quant_spec", None)
        if spec is not None and spec.weight_format is WeightFormat.FP8_BLOCK128:
            mappings = adapt_for_block_fp8_checkpoint(self, mappings)

        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device
        ).state_dict

        # Cast towards each *destination parameter's* dtype rather than a
        # single model dtype. For the BF16 path the two are the same, but an
        # FP8 weight and its fp32 row scale are both "not bfloat16" and a
        # blanket cast would quietly undo the quantization -- turning the FP8
        # bytes back into bf16 and discarding the scale's precision.
        destinations = {name: p.dtype for name, p in self.named_parameters()}
        target_dtype = self.config.torch_dtype
        for name, tensor in rank_sharded.items():
            # The GDN gates and state stay fp32; everything else takes the
            # dtype its parameter was declared with.
            if name.endswith(("A_log", "dt_bias")):
                continue
            want = destinations.get(name, target_dtype)
            if tensor.dtype != want:
                rank_sharded[name] = tensor.to(want)

        self.load_state_dict(rank_sharded, strict=False, assign=True)

    def _fp8_scale_mappings(self, mappings: dict) -> dict:
        """Point every FP8 row-scale parameter at its weight's checkpoint key.

        The scales are *derived* from the weights rather than read from the
        checkpoint, so a scale reads the same key (or, for fused QKV, the same
        list of keys) as the weight it belongs to; only the transform differs.
        Returning a dict rather than mutating keeps the BF16 path, where this
        is empty, provably untouched.
        """
        from .model_fp8 import SCALE_SUFFIX

        extra = {}
        for name, _ in self.named_parameters():
            if not name.endswith(SCALE_SUFFIX):
                continue
            weight_name = name[: -len(SCALE_SUFFIX)]
            if weight_name in mappings:
                extra[name] = mappings[weight_name]
        return extra
