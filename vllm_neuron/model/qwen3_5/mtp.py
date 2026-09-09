# SPDX-License-Identifier: Apache-2.0
"""Qwen3.5 multi-token prediction: the checkpoint's own lightweight predictor.

Both released checkpoints ship 15 ``mtp.*`` tensors and declare
``mtp_num_hidden_layers=1``. Those tensors are exactly one full-attention
decoder layer plus a fusion projection and three norms -- shape-identical to a
target layer, which is why this module reuses ``Qwen3_5DecoderLayer`` rather
than restating it.

The behavioral reference is the installed vLLM 0.24
``vllm/model_executor/models/qwen3_5_mtp.py``. Its predictor is::

    inputs_embeds = pre_fc_norm_embedding(embed_tokens(input_ids))
    hidden_states = pre_fc_norm_hidden(hidden_states)
    hidden_states = fc(cat([inputs_embeds, hidden_states], dim=-1))
    hidden_states, residual = layer(positions, hidden_states, residual=None)
    hidden_states = norm(hidden_states, residual)

Four details in that are load bearing and are each easy to get subtly wrong:

* the **two norms are separate modules** with separate weights, applied before
  the concatenation and not after;
* the concatenation is ``[embedding, hidden]`` in that order -- ``fc`` is
  ``[H, 2H]`` and reversing the halves is a silent, plausible-looking error;
* the decoder layer is entered with **no incoming residual**, so its residual
  stream starts at ``fc``'s output. ``Qwen3_5DecoderLayer`` takes exactly that
  form: it sets ``residual = hidden_states`` itself before
  ``input_layernorm``, which is what upstream's ``residual=None`` branch does;
* ``hidden_states`` is the target's **post-final-norm** activation -- the same
  tensor that feeds the target's ``lm_head``, not a pre-norm or intermediate
  one.

What this is *not*: EAGLE3. There is no auxiliary-hidden-state concatenation,
no ``combine_hidden_states`` over three layers, no separate draft vocabulary,
and no second set of embeddings -- ``mtp_use_dedicated_embeddings`` is false in
both checkpoints, so the embedding and the head are the target's own.
"""

import copy
import logging

import torch
from torch import nn

import vllm_neuron.nn as neuron_nn
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import set_weight_loader, sharding_weight_loader

from .attention import Qwen3_5RMSNorm, Qwen3_5RotaryEmbedding
from .config import FULL_ATTENTION, Qwen3_5TextConfig
from .model import Qwen3_5DecoderLayer, attention_layer_name
from .parallel import resolve_sharding, resolve_tp_context
from .weight_loaders import (
    gated_o_proj_weight_loader,
    gated_qkv_weight_loader,
    needs_plus_one_fold,
    norm_plus_one_loader,
    plain_loader,
)
from .weight_loaders_fp8_checkpoint import (
    adapt_for_block_fp8_checkpoint,
    is_block_quantized_key,
    scale_key_for,
)

logger = logging.getLogger(__name__)

#: Checkpoint prefix for the target decoder. The released checkpoints are
#: multimodal wrappers, so the text decoder is nested.
TEXT_PREFIX = "model.language_model"

#: Checkpoint prefix for the predictor's own weights.
MTP_PREFIX = "mtp"


def extract_accepted_tokens(
    input_ids: torch.Tensor,
    sampling_positions: torch.Tensor,
    raw_sampled_token_ids: torch.Tensor,
    vocab_size: int,
    num_speculative_tokens: int,
    rows: int,
    columns: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Resolve the bonus token and the rejection correction, at static shapes.

    Mirrors the EAGLE helper this replaces, with one difference that is the
    entire reason it exists: the shape is **re-established as static** before
    anything touches the tensor.

    The sampler's raw output is ``[bs, 1]`` after a prefill and ``[bs, K+1]``
    in steady state. Having seen both, Dynamo's automatic dynamic shapes mark
    that dimension symbolic, and the very first comparison below then emits

        mhlo.dynamic_broadcast_in_dim ... -> tensor<1x?xi32>

    which HLO cannot represent -- so neuronx-cc rejects the entire module with
    ``[NCC_EMOD023] Not all StableHLO ops are supported in HLO``, naming no op
    and no location.

    Neither passing the extents as ints nor reshaping inside the graph fixes
    that, and both were tried. The symbolic dimension lives on the compiled
    function's **input signature** -- the diagnostic reads
    ``mhlo.dynamic_reshape (tensor<1x?xi32>, ...) -> tensor<1x?xi32>``, so the
    reshape had nothing static to produce. It has to be specialized *before*
    the compiled call, which ``MTPProposer.propose`` now does with
    ``torch._dynamo.mark_static``; this function only needs the extents for
    the compile-time branch below.

    Args:
        input_ids: the draft's shifted token ids ``[T]``.
        sampling_positions: each request's last-token index ``[bs]``.
        raw_sampled_token_ids: the sampler's output, ``[bs, columns]``.
        vocab_size: used to reject out-of-range ids, as the sampler's
            placeholder for a rejected token is ``-1``.
        num_speculative_tokens: ``K``, for the rejection correction.
        rows: the batch size, as a Python int. Unused, and kept so a caller
            that has both extents cannot pass them in the wrong order.
        columns: the sampler's column count, as a Python int. One after a
            prefill (nothing was speculated), ``K+1`` in steady state. Only
            the compile-time branch below reads it.

    Returns ``(patched_input_ids, adjusted_sampling_positions, bonus_tokens)``.
    """
    raw = raw_sampled_token_ids
    valid_mask = (raw != -1) & (raw < vocab_size)
    valid_count = valid_mask.sum(dim=1)  # [bs]
    last_valid_idx = torch.clamp(valid_count - 1, min=0)  # [bs]
    bonus_token_ids = (
        raw.gather(1, last_valid_idx.unsqueeze(1).to(torch.long))
        .squeeze(1)
        .to(torch.int32)
    )
    # A row with nothing valid would otherwise gather garbage.
    bonus_token_ids = torch.where(
        valid_count > 0, bonus_token_ids, torch.zeros_like(bonus_token_ids)
    )

    # Only a steady-state step has drafts to have rejected. `columns` decides
    # that, and it is a constant, so this is an ordinary compile-time branch
    # rather than a question about a tensor.
    if columns > 1:
        num_rejected = torch.clamp(
            num_speculative_tokens + 1 - valid_count, min=0
        )
        sampling_positions = torch.clamp(
            sampling_positions - num_rejected.to(sampling_positions.dtype), min=0
        )

    input_ids = input_ids.scatter(
        0, sampling_positions.to(torch.long), bonus_token_ids
    )
    return input_ids, sampling_positions, bonus_token_ids


def compute_slot_mapping(
    positions: torch.Tensor,
    block_table_tensor: torch.Tensor,
    block_size: int,
) -> torch.Tensor:
    """Cache slot per position: ``block_id * block_size + position % block_size``.

    Restated here rather than imported from the EAGLE model, so this module
    has no dependency on that path. The inactive-block sentinel matters: a
    gathered block id of ``-1`` is the allocator's "no block", and it must
    propagate as ``PAD_SLOT_ID`` (-1) rather than index backwards from the end
    of the cache.
    """
    block_numbers = positions // block_size
    block_ids = block_table_tensor.gather(
        dim=1, index=block_numbers.view(-1, 1)
    ).view(-1)
    slot = block_ids * block_size + (positions % block_size)
    return torch.where(block_ids < 0, torch.full_like(slot, -1), slot)


def mtp_layer_index(config: Qwen3_5TextConfig) -> int:
    """Global layer id for the predictor's single decoder layer.

    Numbered immediately after the target's layers, which is what makes its
    KV-cache layer name (``layers.{N}.self_attn``) distinct from every target
    layer's. The runner already registers a drafter's cache under whatever
    names ``get_kv_spec`` returns, so this is all that separating the draft KV
    cache from the target's requires.
    """
    return config.num_hidden_layers


def mtp_layer_config(config: Qwen3_5TextConfig) -> Qwen3_5TextConfig:
    """A copy of ``config`` that knows the predictor's layer is full attention.

    ``Qwen3_5DecoderLayer`` decides which *kind* of layer to build from
    ``config.layer_types[layer_idx]``, and the predictor's layer sits one past
    the end of that list. Rather than special-case the layer, extend the
    schedule by the one entry the checkpoint implies -- ``mtp.layers.0`` has
    ``self_attn.{q,k,v,o}_proj`` and ``q_norm``/``k_norm``, so it is a
    full-attention layer and nothing else.

    ``num_hidden_layers`` is bumped in step because the config validates the
    two against each other. Nothing that reads *this* copy builds a target
    stack from it -- it exists solely to construct one decoder layer -- so the
    bumped count never reaches the target model, the KV spec, or the weight
    mappings, all of which are derived from the original config.
    """
    extended = copy.copy(config)
    extended.layer_types = list(config.layer_types) + [FULL_ATTENTION]
    extended.num_hidden_layers = config.num_hidden_layers + 1
    return extended


# ===========================================================================
# The predictor subtree
# ===========================================================================


class Qwen3_5MultiTokenPredictor(nn.Module):
    """``mtp.*``: fusion projection, one decoder layer, three norms.

    Mirrors ``Qwen3_5TextModel``'s conventions rather than inventing new ones,
    because the draft's residual stream has to obey the same rules as the
    target's for the reused decoder layer to be correct:

    * on **prefill** the stream is *token*-sharded (sequence parallelism):
      ``Qwen3_5Attention.forward_prefill`` all-gathers along tokens on entry
      and reduce-scatters on exit, so its input must already be this rank's
      token slice. The embedding scatters, and the target hidden states are
      sliced to the matching range;
    * on **decode** the stream is whole on every rank and the collectives are
      all-reduces.

    Getting that wrong does not fail loudly at TP>1 -- it silently attends over
    the wrong token range.
    """

    def __init__(self, config: Qwen3_5TextConfig, policy):
        super().__init__()
        self.config = config
        tp = resolve_tp_context()
        self.tp_group = tp.group
        self.world_size = tp.world_size
        self.rank = tp.rank

        self.layer_idx = mtp_layer_index(config)

        # The target's embedding table, loaded (not aliased) from the target's
        # checkpoint key: `mtp_use_dedicated_embeddings` is false in every
        # released checkpoint, so there is no `mtp.embed_tokens.*` to read.
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=tp.device_group,
        )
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

        # Two separate norms, two separate weights, both applied *before* the
        # concatenation. A single shared norm would be a different function.
        self.pre_fc_norm_embedding = Qwen3_5RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.pre_fc_norm_hidden = Qwen3_5RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )

        # `[2H] -> [H]`, sharded on the output dimension and gathered, which is
        # what upstream's `ColumnParallelLinear(..., gather_output=True)` is.
        # Sharding the *output* means each rank consumes the whole 2H input,
        # so the concatenated stream must be whole along the hidden dimension
        # -- it is; only the token axis is ever sharded here.
        self.fc = neuron_nn.ColumnParallelLinear(
            2 * config.hidden_size,
            config.hidden_size,
            bias=False,
            gather_output=True,
            dtype=config.torch_dtype,
            tp_group=tp.device_group,
        )
        set_weight_loader(
            self.fc.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=config.hidden_size // self.world_size,
                num_shards=self.world_size,
                is_storage_transposed=False,
            ),
        )

        # Keyed by global layer id, exactly as the target's ModuleDict is, so
        # parameter names and the KV-cache layer name agree.
        self.layers = nn.ModuleDict(
            {
                str(self.layer_idx): Qwen3_5DecoderLayer(
                    mtp_layer_config(config), policy, self.layer_idx
                )
            }
        )

        self.norm = Qwen3_5RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = Qwen3_5RotaryEmbedding(config)

    @property
    def layer(self) -> Qwen3_5DecoderLayer:
        return self.layers[str(self.layer_idx)]

    def _local_token_slice(self, tensor: torch.Tensor, local_len: int) -> torch.Tensor:
        """This rank's contiguous token range of a whole-sequence tensor.

        The same arithmetic ``Qwen3_5TextModel.forward`` uses to align supplied
        prompt embeddings with a scattered embedding output.
        """
        start = self.rank * local_len
        return tensor[start : start + local_len]

    def fuse(
        self,
        input_ids: torch.Tensor,
        target_hidden_states: torch.Tensor,
        is_prefill: bool,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``fc(cat[norm_e(embed(ids)), norm_h(target_h)])``.

        Isolated from ``forward`` so a parity test can check the fusion on its
        own: it is the one piece with no counterpart anywhere else in this
        model, and the piece whose two halves can be silently transposed.
        """
        embeds = self.embed_tokens(input_ids, scatter_tokens=is_prefill, rank=rank)

        if is_prefill and self.world_size > 1:
            # The embedding scattered; the target handed us whole-sequence
            # hidden states (it all-gathers after its final norm), so bring
            # the two onto the same token range.
            target_hidden_states = self._local_token_slice(
                target_hidden_states, embeds.shape[0]
            )

        embeds = self.pre_fc_norm_embedding(embeds)
        hidden = self.pre_fc_norm_hidden(target_hidden_states.to(embeds.dtype))
        return self.fc(torch.cat([embeds, hidden], dim=-1))

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        target_hidden_states: torch.Tensor,
        attn_metadata: dict,
        rank: torch.Tensor | None = None,
        rotary_position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        meta = attn_metadata[attention_layer_name(self.layer_idx)]
        is_prefill = meta["max_query_len"] > meta["decode_token_threshold"]

        hidden_states = self.fuse(
            input_ids, target_hidden_states, is_prefill=is_prefill, rank=rank
        )

        rope_positions = (
            rotary_position_ids if rotary_position_ids is not None else positions
        )
        position_embeddings = self.rotary_emb(
            rope_positions, device=hidden_states.device, dtype=hidden_states.dtype
        )

        hidden_states = self.layer(
            hidden_states, positions, position_embeddings, attn_metadata
        )
        hidden_states = self.norm(hidden_states)

        if is_prefill and self.world_size > 1:
            # Mirror the target: whole-sequence output, so the proposer can
            # index it by absolute token position.
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return hidden_states


# ===========================================================================
# Checkpoint mapping
# ===========================================================================


def mtp_weight_mappings(config: Qwen3_5TextConfig) -> dict:
    """Parameter name -> checkpoint key(s) for the predictor.

    Two sources, deliberately visible as two:

    * ``mtp.*`` for the predictor's own 15 tensors;
    * the **target's** keys for the embedding and the head, because the
      predictor has neither of its own.

    ``lm_head`` follows the same tied/untied rule as the target's: 0.8B is tied
    (no ``lm_head.weight`` in the checkpoint) and 27B is not. Reading the
    embedding key into ``lm_head`` copies the values rather than aliasing the
    parameter, which is what the Neuron alias-output rewrite needs.
    """
    layer = mtp_layer_index(config)
    param = f"model.layers.{layer}"
    ckpt = f"{MTP_PREFIX}.layers.0"

    lm_head_key = (
        f"{TEXT_PREFIX}.embed_tokens.weight"
        if config.tie_word_embeddings
        else "lm_head.weight"
    )

    mappings = {
        # From the target.
        "model.embed_tokens.weight": f"{TEXT_PREFIX}.embed_tokens.weight",
        "lm_head.weight": lm_head_key,
        # The predictor's own.
        "model.fc.weight": f"{MTP_PREFIX}.fc.weight",
        "model.norm.weight": f"{MTP_PREFIX}.norm.weight",
        "model.pre_fc_norm_embedding.weight": (
            f"{MTP_PREFIX}.pre_fc_norm_embedding.weight"
        ),
        "model.pre_fc_norm_hidden.weight": f"{MTP_PREFIX}.pre_fc_norm_hidden.weight",
        # The predictor's decoder layer, which is an ordinary full-attention
        # layer and takes the ordinary loaders -- including the fused,
        # gate-interleaved QKV.
        f"{param}.input_layernorm.weight": f"{ckpt}.input_layernorm.weight",
        f"{param}.post_attention_layernorm.weight": (
            f"{ckpt}.post_attention_layernorm.weight"
        ),
        f"{param}.mlp.gate_proj_weight": f"{ckpt}.mlp.gate_proj.weight",
        f"{param}.mlp.up_proj_weight": f"{ckpt}.mlp.up_proj.weight",
        f"{param}.mlp.down_proj_weight": f"{ckpt}.mlp.down_proj.weight",
        f"{param}.self_attn.qkv_proj_weight": [
            f"{ckpt}.self_attn.q_proj.weight",
            f"{ckpt}.self_attn.k_proj.weight",
            f"{ckpt}.self_attn.v_proj.weight",
        ],
        f"{param}.self_attn.o_proj_weight": f"{ckpt}.self_attn.o_proj.weight",
        f"{param}.self_attn.q_norm.weight": f"{ckpt}.self_attn.q_norm.weight",
        f"{param}.self_attn.k_norm.weight": f"{ckpt}.self_attn.k_norm.weight",
    }
    return mappings


#: The 15 checkpoint tensors a Qwen3.5 MTP predictor cannot be built without.
#: Listed explicitly rather than derived, so a checkpoint missing one fails by
#: name instead of loading a randomly initialized layer and drafting noise --
#: which would look like a poor acceptance rate, not like a bug.
REQUIRED_MTP_KEYS = (
    f"{MTP_PREFIX}.fc.weight",
    f"{MTP_PREFIX}.norm.weight",
    f"{MTP_PREFIX}.pre_fc_norm_embedding.weight",
    f"{MTP_PREFIX}.pre_fc_norm_hidden.weight",
    f"{MTP_PREFIX}.layers.0.input_layernorm.weight",
    f"{MTP_PREFIX}.layers.0.post_attention_layernorm.weight",
    f"{MTP_PREFIX}.layers.0.mlp.gate_proj.weight",
    f"{MTP_PREFIX}.layers.0.mlp.up_proj.weight",
    f"{MTP_PREFIX}.layers.0.mlp.down_proj.weight",
    f"{MTP_PREFIX}.layers.0.self_attn.q_proj.weight",
    f"{MTP_PREFIX}.layers.0.self_attn.k_proj.weight",
    f"{MTP_PREFIX}.layers.0.self_attn.v_proj.weight",
    f"{MTP_PREFIX}.layers.0.self_attn.o_proj.weight",
    f"{MTP_PREFIX}.layers.0.self_attn.q_norm.weight",
    f"{MTP_PREFIX}.layers.0.self_attn.k_norm.weight",
)


def missing_mtp_keys(available: set[str]) -> list[str]:
    """Which required ``mtp.*`` tensors a checkpoint does not carry."""
    return [key for key in REQUIRED_MTP_KEYS if key not in available]


# ===========================================================================
# The draft model
# ===========================================================================


class Qwen3_5MTPForCausalLM(nn.Module):
    """The predictor plus a head, exposing the proposer's forward contract.

    One forward call proposes all ``K`` tokens. The recurrence is a Python
    ``for`` loop over a compile-time constant, so ``torch.compile`` unrolls it
    into a single graph -- there is no host round trip between draft steps, and
    no second full target model is loaded at any point.

    The chaining is upstream's, and it is not EAGLE's::

        step 0:  ids = shifted target ids       hidden = target's final norm
        step i:  ids = token drafted at i-1     hidden = *this module's* own
                                                         output at i-1

    That second line is the whole of MTP: the predictor consumes its own
    previous output as the "target" hidden state, which is why one layer can
    propose more than one token. ``num_speculative_tokens > 1`` therefore runs
    the same layer repeatedly -- upstream warns that acceptance drops as K
    grows, and it drops because of this, not because of a defect.
    """

    def __init__(self, config: Qwen3_5TextConfig, num_speculative_tokens: int = 1):
        super().__init__()
        self.config = config
        tp = resolve_tp_context()
        self.tp_group = tp.group
        self.world_size = tp.world_size
        self.rank = tp.rank
        self.num_speculative_tokens = num_speculative_tokens

        self.policy = resolve_sharding(config, self.world_size)
        self.model = Qwen3_5MultiTokenPredictor(config, self.policy)
        self.layer_idx = self.model.layer_idx

        # The head **gathers**, and the greedy pick is a plain local argmax.
        #
        # The alternative -- shard the vocabulary and let `Sampler` do a
        # distributed argmax -- is what a draft normally does, and it does not
        # trace here. `sample(all_greedy=True)` calls `distributed_argmax`,
        # whose gather is `all_gather_tensor(local_value, gather_dim=-1)`, and
        # with one request the tensor being gathered is `[1, 1]`; Dynamo then
        # fails fake-tensor propagation inside torch's own
        # `_maybe_view_chunk_cat`:
        #
        #   RuntimeError: shape '[1, 4, 4, 1]' is invalid for input of size 4
        #
        # `nn/cpl.py` already carries an `allow_in_graph` workaround for that
        # helper being dynamo-skipped, so this is a known-fragile spot rather
        # than a surprise; the batch-of-one shape is simply past what the
        # workaround covers.
        #
        # Gathering the logits instead removes the collective from the draft
        # altogether and costs almost nothing at these shapes: one all-gather
        # of `[bs, vocab]` (about 1 MB at bs=1) against the two collectives
        # the distributed argmax would run. `torch.argmax` on the result is
        # fine -- `distributed_argmax` finishes with `torch.argmax` itself, so
        # the op lowers; an earlier revision of this comment blamed
        # `@AwsNeuronArgMax` for an `NCC_EMOD023`, which was wrong.
        self.lm_head = neuron_nn.ColumnParallelLinear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
            dtype=config.torch_dtype,
            gather_output=True,
            tp_group=tp.device_group,
        )
        set_weight_loader(
            self.lm_head.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=config.vocab_size // self.world_size,
                num_shards=self.world_size,
                is_storage_transposed=False,
            ),
        )

        self._install_norm_loaders()

    def _install_norm_loaders(self):
        """Fold HF's ``+1`` into every ``Qwen3_5RMSNorm`` weight on load.

        The predictor's three norms are that class upstream, so all three take
        the fold -- including ``pre_fc_norm_embedding`` and
        ``pre_fc_norm_hidden``, whose names had to be added to the shared
        suffix list. Omitting the fold does not fail: it evaluates
        ``x_norm * w`` where HF evaluates ``x_norm * (1 + w)``, and since the
        released weights are small perturbations around zero, the output is
        wrong by roughly the norm's whole contribution while staying finite
        and plausible.
        """
        # Keyed off ``needs_plus_one_fold`` rather than off a name pattern.
        # The target's version of this filters on ``*norm.weight`` first, which
        # is correct there and quietly wrong here: the predictor's two fusion
        # norms are named ``pre_fc_norm_embedding`` and ``pre_fc_norm_hidden``,
        # so they end in ``embedding.weight`` and ``hidden.weight`` and no
        # ``*norm.weight`` filter reaches them. They then loaded unfolded --
        # off by the whole ``+1``, silently, with finite plausible output.
        for name, param in self.named_parameters():
            if needs_plus_one_fold(name):
                set_weight_loader(param, norm_plus_one_loader())
            elif name.endswith("norm.weight") or name.endswith("layernorm.weight"):
                set_weight_loader(param, plain_loader())

    @classmethod
    def from_configs(
        cls,
        config,
        start_layer_idx: int | None = None,
        neuron_config: NeuronConfig | None = None,
    ) -> "Qwen3_5MTPForCausalLM":
        """Built from the *target's* config -- MTP has no config of its own.

        ``speculative_config.model`` is the target checkpoint for
        ``method="mtp"``, so the draft config that reaches the proposer is the
        target's. ``start_layer_idx`` is accepted for signature compatibility
        with the proposer's loader and checked rather than used: the
        predictor's layer id is derived from the target's layer count, and a
        disagreement between the two would put the draft KV cache under a
        layer name the runner did not allocate.
        """
        resolved = (
            config
            if isinstance(config, Qwen3_5TextConfig)
            else Qwen3_5TextConfig.from_configs(config, neuron_config)
        )
        expected = mtp_layer_index(resolved)
        if start_layer_idx is not None and start_layer_idx != expected:
            raise ValueError(
                f"Qwen3.5 MTP expects its layer at index {expected} "
                f"(num_hidden_layers), but the proposer asked for "
                f"{start_layer_idx}. The KV-cache layer name is derived from "
                "this, so the two cannot disagree."
            )
        if not resolved.mtp_num_hidden_layers:
            raise ValueError(
                "speculative_config requests MTP but the checkpoint declares "
                "mtp_num_hidden_layers=0, so it carries no predictor to load."
            )
        if resolved.mtp_num_hidden_layers != 1:
            raise ValueError(
                "Qwen3.5 MTP is implemented for a single predictor layer "
                f"(mtp_num_hidden_layers=1); this checkpoint declares "
                f"{resolved.mtp_num_hidden_layers}. Upstream cycles "
                "`spec_step_idx % num_mtp_layers` over several layers, which "
                "no released Qwen3.5 checkpoint exercises and this does not "
                "implement."
            )
        return cls(resolved)

    # -- sampling ----------------------------------------------------------

    def _sample_draft_token(self, logits: torch.Tensor) -> torch.Tensor:
        """The draft's greedy pick, from whole-vocabulary logits.

        Greedy is the method rather than a simplification: the target is the
        arbiter of every token that gets emitted and the draft only proposes,
        which is why upstream forces greedy drafting too.

        One implementation, deliberately. See ``__init__`` for why the head
        gathers instead of letting a distributed argmax run.
        """
        return torch.argmax(logits, dim=-1).to(torch.int32)

    # -- the propose loop --------------------------------------------------

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        initial_target_hidden_states: torch.Tensor,
        attn_metadata: dict | None = None,
        sampling_positions: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        raw_sampled_token_ids: torch.Tensor | None = None,
        prev_sampled_token_ids: torch.Tensor | None = None,
        prev_num_draft_tokens: torch.Tensor | None = None,
        req_indices_per_token: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Propose ``K`` tokens per request.

        Args mirror the proposer contract the EAGLE draft already answers, so
        the proposer needs no per-method branching in its call:

            input_ids: shifted target token ids ``[T]``.
            positions: absolute positions ``[T]``.
            initial_target_hidden_states: the target's post-final-norm hidden
                states ``[T, H]``. Note ``H``, not ``3H``: there is no
                auxiliary-state concatenation and nothing to combine.
            sampling_positions: index of each request's last token ``[bs]``.
            raw_sampled_token_ids: the rejection sampler's raw output,
                ``[bs, K+1]`` in steady state or ``[bs, 1]`` after prefill.

        Returns ``(stacked_tokens, drafts_only, None)``:

            ``stacked_tokens`` is ``[bs, 1+K]`` -- the accepted bonus token
            then the ``K`` drafts, so the next target forward can take
            ``view(-1)`` as its ``input_ids``;
            ``drafts_only`` is ``[bs, K]`` as a separate stack rather than a
            slice, because ``stacked_tokens[:, 1:]`` is a non-contiguous view
            and Neuron cannot resolve it with ``.contiguous()``.

        The third element is always ``None`` here: it exists in the contract
        for the EAGLE path's per-pass logit capture.
        """
        if attn_metadata is None or sampling_positions is None:
            raise ValueError(
                "Qwen3.5 MTP requires attn_metadata and sampling_positions"
            )

        # The bonus token, and the correction for tokens the sampler rejected.
        # Both are computed on device so nothing crosses to the host between
        # the target's graph and this one.
        if raw_sampled_token_ids is not None:
            # Both extents as Python ints, so the helper can reshape the
            # sampler's output back to a static shape. Dynamo marks that
            # column dimension dynamic after seeing both the prefill
            # (`[bs, 1]`) and steady-state (`[bs, K+1]`) forms, and a symbolic
            # extent cannot be lowered to HLO. See `extract_accepted_tokens`.
            rows, columns = (int(n) for n in raw_sampled_token_ids.shape[:2])
            input_ids, sampling_positions, bonus_token_ids = extract_accepted_tokens(
                input_ids,
                sampling_positions,
                raw_sampled_token_ids,
                self.config.vocab_size,
                self.num_speculative_tokens,
                rows,
                columns,
            )
        else:
            bonus_token_ids = None

        hidden_states = self.model(
            input_ids=input_ids,
            positions=positions,
            target_hidden_states=initial_target_hidden_states,
            attn_metadata=attn_metadata,
            rank=rank,
        )

        # One row per request: the state after its last token.
        sampled_hidden = hidden_states[sampling_positions]
        cur_positions = positions[sampling_positions]

        logits = self.lm_head(sampled_hidden)
        draft_token_ids = self._sample_draft_token(logits)

        all_draft_tokens = (
            [bonus_token_ids, draft_token_ids]
            if bonus_token_ids is not None
            else [draft_token_ids]
        )

        meta = attn_metadata[attention_layer_name(self.layer_idx)]
        block_table_tensor = meta["block_table_tensor"]
        block_size = meta["block_size"]
        max_blocks_per_seq = meta["max_blocks_per_seq"]

        # Unrolled at trace time: K is a compile-time constant. Runs zero
        # times at K=1, which is the configuration to reach for first.
        for _ in range(self.num_speculative_tokens - 1):
            cur_positions = cur_positions + 1
            slot_mapping = compute_slot_mapping(
                cur_positions, block_table_tensor, block_size
            )
            step_metadata = {
                attention_layer_name(self.layer_idx): {
                    "block_table_tensor": block_table_tensor,
                    "slot_mapping": slot_mapping,
                    "max_query_len": 1,
                    "block_size": block_size,
                    "max_blocks_per_seq": max_blocks_per_seq,
                    "decode_token_threshold": 1,
                }
            }

            # The recurrence: the predictor's own previous output becomes the
            # hidden state it fuses with the token it just drafted.
            sampled_hidden = self.model(
                input_ids=draft_token_ids,
                positions=cur_positions,
                target_hidden_states=sampled_hidden,
                attn_metadata=step_metadata,
                rank=rank,
            )
            logits = self.lm_head(sampled_hidden)
            draft_token_ids = self._sample_draft_token(logits)
            all_draft_tokens.append(draft_token_ids)

        stacked_tokens = torch.stack(all_draft_tokens, dim=1)
        drafts_only = torch.stack(
            all_draft_tokens[1:] if bonus_token_ids is not None else all_draft_tokens,
            dim=1,
        )
        return stacked_tokens, drafts_only, None

    # -- cache -------------------------------------------------------------

    def get_kv_spec(self) -> KVSpec:
        """One paged KV cache, for the predictor's single full-attention layer.

        No Mamba group: the predictor's layer is full attention, so the draft
        carries no recurrent state of its own. Every recurrent-state problem in
        speculative decoding for this family is therefore about the *target's*
        state, not the draft's.
        """
        return KVSpec(
            layers=[
                LayerSpec(
                    name=attention_layer_name(self.layer_idx),
                    num_kv_heads=self.policy.kv_heads_per_rank,
                    head_size=self.config.head_dim,
                    dtype=self.config.torch_dtype,
                )
            ]
        )

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        name = attention_layer_name(self.layer_idx)
        if name not in kv_caches:
            raise KeyError(f"KV cache not initialized for MTP layer {name!r}")
        k_cache, v_cache = kv_caches[name]
        self.model.layer.self_attn.k_cache = k_cache
        self.model.layer.self_attn.v_cache = v_cache

    # -- weights -----------------------------------------------------------

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        self._require_mtp_weights(checkpoint)

        mappings = mtp_weight_mappings(self.config)

        # The official FP8 release quantizes the predictor too: `Qwen3.8-27B-FP8`
        # ships 22 `mtp.*` tensors, 7 of them `weight_scale_inv`. Nothing in
        # `mtp_weight_mappings` names a scale key, so left alone those scales
        # are simply never read and the fp8 bytes are reinterpreted as bf16
        # magnitudes -- the predictor then drafts noise, which presents as a
        # useless acceptance rate rather than as an error. Exactly the failure
        # the target model's loader was fixed for.
        #
        # Detected from the checkpoint rather than from `quantization_config`,
        # because the tensors are the authority on how they are stored and this
        # model is built from the target's config without the factory's
        # `quant_spec` plumbing.
        #
        # `adapt_for_block_fp8_checkpoint` needs no per-module knowledge: it
        # adds the scale keys and wraps each affected loader so its slices
        # arrive dequantized, leaving the sharding and QKV fusion that follow
        # unchanged. `mtp.fc.weight` matches none of the quantized suffixes and
        # carries no scale in the checkpoint, so it passes through -- upstream
        # notes the same thing, that `mtp.fc` stays unquantized.
        #
        # The predictor therefore runs BF16 against an FP8 target. That is one
        # layer of dequantized weights, and it costs nothing in correctness:
        # rejection sampling makes the *target* the arbiter of every emitted
        # token, so the draft's precision only moves the acceptance rate.
        if self._checkpoint_is_block_fp8(checkpoint):
            logger.info(
                "Qwen3.5 MTP: reading a block-scaled FP8 predictor; the "
                "128x128 tile scales are dequantized on load and the "
                "predictor runs BF16 against the FP8 target."
            )
            mappings = adapt_for_block_fp8_checkpoint(self, mappings)

        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, mappings, device
        ).state_dict

        destinations = {name: p.dtype for name, p in self.named_parameters()}
        for name, tensor in rank_sharded.items():
            want = destinations.get(name, self.config.torch_dtype)
            if tensor.dtype != want:
                rank_sharded[name] = tensor.to(want)

        # ``assign=True``, not a plain copy. The proposer builds this model
        # under ``torch.device("meta")`` -- as the EAGLE path does -- so the
        # parameters have shapes and dtypes but no storage, and copying into
        # them raises "Cannot copy out of meta tensor; no data!". Assigning
        # replaces the parameter objects with the loaded tensors instead,
        # which is also what makes the dtype normalization above meaningful:
        # after an assign the parameter's dtype is whatever was assigned.
        missing, unexpected = self.load_state_dict(
            rank_sharded, strict=False, assign=True
        )
        if unexpected:
            raise RuntimeError(f"MTP checkpoint had unexpected keys: {unexpected}")
        if missing:
            raise RuntimeError(f"MTP parameters were never filled: {missing}")

    @staticmethod
    def _checkpoint_is_block_fp8(checkpoint: SafetensorsCheckpoint) -> bool:
        """Whether the predictor's own tensors are block-scaled FP8.

        Keyed on the presence of a scale *for a predictor weight*, not on any
        scale anywhere: a checkpoint could in principle quantize the target and
        not the predictor, and dequantizing weights that were never quantized
        would be as wrong as the reverse.
        """
        names = checkpoint.get_tensor_names()
        return any(
            scale_key_for(key) in names
            for key in REQUIRED_MTP_KEYS
            if is_block_quantized_key(key)
        )

    def _require_mtp_weights(self, checkpoint: SafetensorsCheckpoint) -> None:
        """Fail by name when the checkpoint has no predictor to load.

        Without this the loader would leave the predictor at its initialized
        values and the model would draft from an untrained layer -- proposals
        that are never accepted. That presents as "MTP gives no speedup",
        which is a plausible enough outcome that nobody would look for a
        missing-weights bug.
        """
        available = checkpoint.get_tensor_names()
        missing = missing_mtp_keys(available)
        if missing:
            raise ValueError(
                "speculative_config requests MTP but this checkpoint is "
                f"missing {len(missing)} required mtp.* tensor(s): "
                f"{missing[:5]}{'...' if len(missing) > 5 else ''}. Serve "
                "without speculative_config, or use a checkpoint that ships "
                "the predictor."
            )
