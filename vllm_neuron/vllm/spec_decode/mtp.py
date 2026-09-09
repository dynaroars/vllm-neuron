# SPDX-License-Identifier: Apache-2.0
"""The MTP proposer: compile the checkpoint's predictor and drive it.

Deliberately a sibling of ``EagleProposer`` rather than a subclass. The two
share their *shape* -- load a draft, compile buckets, warm them up, call one
fused NEFF that proposes every token -- but almost none of their content:

* the draft model is built from the **target's** config and checkpoint, because
  ``speculative_config.model`` is the target for ``method="mtp"``. There is no
  separate draft config to read a hidden size or a vocabulary from;
* the hidden states are ``[T, H]``, not ``[T, 3H]``: one final hidden state,
  not three concatenated auxiliary layers;
* there is no architecture-name prefixing (``Eagle3`` + target arch) and no
  draft-vocabulary remap.

Inheriting would mean overriding most methods and leaving a base class whose
docstrings describe the other method. The parts genuinely worth sharing are
already shared: the draft-model contract, and the two pure tensor helpers the
draft itself uses.
"""

import contextlib
import logging
import time

import torch
import torch.nn as nn
from vllm.config import VllmConfig
from vllm.distributed.parallel_state import get_world_group
from vllm.v1.attention.backend import AttentionMetadata
from vllm.v1.kv_cache_interface import KVCacheConfig

from vllm_neuron import envs
from vllm_neuron.metrics import (
    COMPILATION_TIME,
    MODEL_LOAD_SIZE,
    MODEL_LOAD_TIME,
    NEFF_EXECUTION_COUNT,
)
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.model.registry import get_models
from vllm_neuron.utils.neuron_utils import model_forward_context

from .capabilities import MTP
from .shape_coverage import ShapeCoverage

logger = logging.getLogger(__name__)

#: Registry name for the Qwen3.5-family predictor. Looked up by name rather
#: than imported so the proposer does not depend on a gated model module.
_DRAFT_ARCH_BY_TARGET = {
    "Qwen3_5ForCausalLM": "Qwen3_5MTP",
    "Qwen3_5ForConditionalGeneration": "Qwen3_5MTP",
}


def _mark_metadata_static(metadata: dict) -> None:
    """Tell Dynamo that nothing in this metadata varies within a graph.

    Every tensor here is bucket-shaped: the runner compiles a graph per
    prefill bucket and per decode batch size, so within any one graph the
    extents are fixed. Across graphs they differ -- ``slot_mapping`` is 2048
    entries on a prefill and ``bs * (1+K)`` on a decode step -- and Dynamo's
    automatic dynamic shapes unify them, which makes the extent symbolic.

    A symbolic extent is fatal rather than merely slower here. HLO has no
    dynamic shapes, so the draft's module is rejected wholesale with

        [NCC_EMOD023] Not all StableHLO ops are supported in HLO

    naming neither the op nor where it came from. Recover that with
    ``tools/qwen3_5/name_lowering_failure.sh``, which is how each of these was
    found -- one per iteration, since the compiler only ever reports the first.

    Stated once, over the whole dict, rather than tensor by tensor: the
    invariant is a property of how the runner buckets its graphs, not of any
    particular entry, and enumerating entries means rediscovering this every
    time the metadata grows a field.
    """
    for value in metadata.values():
        if torch.is_tensor(value):
            for dim in range(value.dim()):
                torch._dynamo.mark_static(value, dim)
        elif isinstance(value, dict):
            _mark_metadata_static(value)


class MTPProposer:
    """Drives the target checkpoint's own multi-token predictor."""

    capabilities = MTP

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        on_device_sampling: bool = True,
    ):
        self.vllm_config = vllm_config
        self.speculative_config = vllm_config.speculative_config
        assert self.speculative_config is not None
        assert self.speculative_config.method == MTP.method

        self.device = device
        self.on_device_sampling = on_device_sampling
        self.num_speculative_tokens = self.speculative_config.num_speculative_tokens

        self.model: nn.Module | None = None
        self.compiled_warmup_model = None
        self.attn_layer_names: list[str] = []
        self.shape_coverage = ShapeCoverage("MTP draft graph")

        self._reject_unsupported_scheduling()

        # A tensor, not `dist.get_rank()`: the latter lowers to a constant.
        world_group = get_world_group()
        world_rank = world_group.rank if world_group else 0
        self.rank_tensor = torch.tensor(
            world_rank, dtype=torch.int32, device=self.device
        )

    def _reject_unsupported_scheduling(self) -> None:
        """Refuse async scheduling now rather than commit state wrongly.

        Async scheduling lets the scheduler advance ``num_computed_tokens``
        before the rejection sampler has ruled on the previous step's drafts.
        For a purely paged target that is recoverable -- the correction runs
        inside the next NEFF. For this hybrid target it is not yet: the
        GatedDeltaNet layers commit a recurrent snapshot on every forward, and
        selecting the snapshot matching the *accepted* prefix has to happen
        before the next forward reads it. That ordering is implemented for
        synchronous scheduling and is neither implemented nor tested for the
        async path, so the combination raises.
        """
        if not self.capabilities.supports_async_scheduling and (
            self.vllm_config.scheduler_config.async_scheduling
        ):
            raise ValueError(
                "Speculative decoding with method='mtp' does not support "
                "async scheduling on this backend yet. Async scheduling "
                "advances num_computed_tokens before the rejection sampler's "
                "verdict is known, and this target's recurrent (GatedDeltaNet) "
                "state is committed per forward -- so the accepted-prefix "
                "state selection would have to be ordered against a verdict "
                "that has not arrived. Serve with --no-async-scheduling, or "
                "without speculative_config."
            )

    # -- model ------------------------------------------------------------

    def load_model(self, target_hidden_size: int) -> None:
        self.model = self.compile_and_load_draft_model(target_hidden_size)
        # One attention layer, numbered just past the target's, so its KV
        # cache is a group of its own. Read off the model rather than
        # recomputed, so the two cannot disagree.
        self.attn_layer_names = [
            spec.name for spec in self.uncompiled_model.get_kv_spec().layers
        ]
        logger.info(
            "MTP draft compiled; draft KV layers: %s", self.attn_layer_names
        )

    @property
    def uncompiled_model(self) -> nn.Module:
        """The module underneath ``torch.compile``'s wrapper."""
        model = self.model
        return getattr(model, "_orig_mod", model)

    def _draft_architecture(self) -> str:
        target_archs = self.vllm_config.model_config.hf_config.architectures or []
        for arch in target_archs:
            if arch in _DRAFT_ARCH_BY_TARGET:
                return _DRAFT_ARCH_BY_TARGET[arch]
        raise ValueError(
            f"speculative_config method='mtp' but the target architecture "
            f"{target_archs} has no MTP draft on this backend. Implemented "
            f"for: {sorted(_DRAFT_ARCH_BY_TARGET)}."
        )

    def compile_and_load_draft_model(self, target_hidden_size: int) -> nn.Module:
        draft_arch = self._draft_architecture()
        registered = dict(get_models())
        if draft_arch not in registered:
            raise ValueError(
                f"MTP draft architecture {draft_arch!r} is not registered. "
                "The Qwen3.5 family is behind VLLM_NEURON_ENABLE_QWEN3_5=1."
            )
        model_cls = registered[draft_arch]

        # The *target's* hf_config: for method='mtp' the draft checkpoint and
        # the draft config are the target's own.
        hf_config = self.vllm_config.model_config.hf_config

        # No on-device sampling config for the draft. Its head gathers the
        # vocabulary and it picks greedily with a local argmax
        # (`Qwen3_5MTPForCausalLM._sample_draft_token`), so there is no
        # `Sampler` and no distributed argmax -- whose gather does not trace
        # at a batch of one. Greedy is the method, not a shortcut: the target
        # arbitrates every emitted token and the draft only proposes.
        #
        # Deliberately independent of whatever the *target* was configured to
        # do, which is what the EAGLE proposer forwards and what this did
        # first.
        neuron_config = NeuronConfig()

        with torch.device("meta"):
            model = model_cls.from_configs(
                config=hf_config,
                neuron_config=neuron_config,
            )
        model.num_speculative_tokens = self.num_speculative_tokens

        if target_hidden_size != model.config.hidden_size:
            # The predictor fuses the target's hidden state with an embedding
            # of the same width, so a padded target hidden size would have to
            # be un-padded before `fc`. Nothing pads it for this family, and
            # guessing would be worse than saying so.
            raise ValueError(
                f"target hidden size {target_hidden_size} does not match the "
                f"MTP predictor's {model.config.hidden_size}; the fusion "
                "projection expects the target's own width."
            )

        cpu_compile = envs.VLLM_NEURON_CPU_COMPILE
        load_start = time.perf_counter()
        if not cpu_compile:
            model.load_weights(
                self.speculative_config.model,
                self.device,
                self.vllm_config.load_config.download_dir,
            )
            logger.info("Moving MTP draft to device: %s", self.device)
            model = model.to(self.device)

            name = self.speculative_config.model
            MODEL_LOAD_TIME.labels(model_name=name).set(
                time.perf_counter() - load_start
            )
            MODEL_LOAD_SIZE.labels(model_name=name).set(
                sum(p.nbytes for p in model.parameters())
            )
        else:
            logger.info("CPU compilation: skipping MTP weight load")
            model = model.to("meta")

        fullgraph = not envs.VLLM_NEURON_DEBUG_MODE
        compiled = torch.compile(
            model,
            backend=envs.get_compile_backend_name(),
            fullgraph=fullgraph,
            options={"model_name": "mtp_draft"},
        )
        self.compiled_warmup_model = compiled
        return compiled

    # -- warmup -----------------------------------------------------------

    def _build_synthetic_inputs(
        self,
        num_tokens: int,
        num_reqs: int,
        device: torch.device | None = None,
        sampler_columns: int | None = None,
    ) -> dict:
        """Inputs that trace the same code path the runtime takes.

        Positions are zeros, not a real range: a warmup bucket must not index
        past the KV cache it was given, and the recurrence does not care what
        the values are while it is being traced.
        """
        assert self.model is not None
        if device is None:
            device = self.device
        hidden_size = self.uncompiled_model.config.hidden_size

        target_token_ids = torch.ones(num_tokens, dtype=torch.int32, device=device)
        target_positions = torch.zeros(num_tokens, dtype=torch.long, device=device)
        # `[T, H]` -- one width, not three. Getting this wrong would compile a
        # graph whose `fc` input is the wrong shape and fail at the first real
        # step, not here.
        target_hidden_states = torch.ones(
            num_tokens, hidden_size, dtype=torch.bfloat16, device=device
        )

        tokens_per_req = num_tokens // num_reqs
        last_token_indices = torch.tensor(
            [(i + 1) * tokens_per_req - 1 for i in range(num_reqs)],
            dtype=torch.long,
            device=device,
        )

        # Shape has to match runtime, and it does not follow from the token
        # count: the runner pads every decode step to the full speculative
        # width, so the *first* decode after a prefill carries
        # `bs * (1 + K)` tokens (with `num_valid_tokens` saying only one is
        # real) while its sampler output is still `[bs, 1]`, there being no
        # drafts to verify yet. Inferring the column count from `num_tokens`
        # gets that step exactly backwards, which is why callers who know the
        # step being warmed pass `sampler_columns` explicitly.
        if sampler_columns is not None:
            columns = sampler_columns
        elif num_tokens == num_reqs * (1 + self.num_speculative_tokens):
            columns = self.num_speculative_tokens + 1
        else:
            columns = 1
        raw_sampled_token_ids = torch.ones(
            num_reqs, columns, dtype=torch.int32, device=device
        )

        return dict(
            target_token_ids=target_token_ids,
            target_positions=target_positions,
            target_hidden_states=target_hidden_states,
            last_token_indices=last_token_indices,
            raw_sampled_token_ids=raw_sampled_token_ids,
        )

    def warmup(
        self,
        num_tokens: int,
        num_reqs: int,
        attn_metadata: AttentionMetadata,
        sampler_columns: int | None = None,
    ) -> None:
        assert self.model is not None
        logger.info(
            "MTP warmup: num_tokens=%d, num_reqs=%d, sampler_columns=%s",
            num_tokens,
            num_reqs,
            sampler_columns,
        )
        self.propose(
            attn_metadata=attn_metadata,
            is_warmup=True,
            **self._build_synthetic_inputs(
                num_tokens, num_reqs, sampler_columns=sampler_columns
            ),
        )

    def graph_extract(
        self,
        num_tokens: int,
        num_reqs: int,
        attn_metadata: AttentionMetadata,
        device: torch.device | None = None,
        sampler_columns: int | None = None,
    ) -> None:
        if self.compiled_warmup_model is None:
            logger.debug("MTP graph extraction skipped (no compiled model)")
            return
        logger.info(
            "MTP graph capture: num_tokens=%d, num_reqs=%d, sampler_columns=%s",
            num_tokens,
            num_reqs,
            sampler_columns,
        )
        self.propose(
            attn_metadata=attn_metadata,
            is_warmup=True,
            model_override=self.compiled_warmup_model,
            **self._build_synthetic_inputs(
                num_tokens, num_reqs, device=device, sampler_columns=sampler_columns
            ),
        )

    def validate_same_kv_cache_group(self, kv_cache_config: KVCacheConfig) -> None:
        """The draft's single layer must sit in one KV cache group.

        Trivially true with one layer, and checked anyway: if the predictor
        ever grows a second layer the assumption that one AttentionMetadata
        serves them all has to be re-examined rather than silently relied on.
        """
        groups: dict[str, int] = {}
        for index, group in enumerate(kv_cache_config.kv_cache_groups):
            for layer_name in group.layer_names:
                groups[layer_name] = index
        assigned = {groups[name] for name in self.attn_layer_names}
        assert len(assigned) == 1, (
            f"MTP draft layers {self.attn_layer_names} span KV cache groups "
            f"{sorted(assigned)}; one AttentionMetadata cannot serve them."
        )

    # -- propose ----------------------------------------------------------

    def propose(
        self,
        target_token_ids: torch.Tensor,
        target_positions: torch.Tensor,
        target_hidden_states: torch.Tensor,
        last_token_indices: torch.Tensor,
        attn_metadata: AttentionMetadata,
        raw_sampled_token_ids: torch.Tensor,
        is_warmup: bool = False,
        model_override: nn.Module | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One fused call that returns the bonus token and ``K`` drafts.

        ``target_token_ids`` is shifted by one here, exactly as the EAGLE path
        shifts it: the predictor at position *p* is asked to predict *p+1*, so
        it consumes the token *after* the one the target consumed. The final
        position's token is a placeholder that
        ``extract_accepted_tokens`` overwrites on device with the accepted
        bonus token.
        """
        assert self.model is not None
        model = model_override if model_override is not None else self.model

        batch_size = last_token_indices.shape[0]
        num_tokens = target_token_ids.shape[0]
        if num_tokens == 0:
            return (
                torch.empty(
                    (batch_size, 1 + self.num_speculative_tokens),
                    device=target_token_ids.device,
                    dtype=torch.int32,
                ),
                torch.empty(
                    (batch_size, self.num_speculative_tokens),
                    device=target_token_ids.device,
                    dtype=torch.int32,
                ),
            )

        # Meta-device callers (parallel-trace fork children) must stay on
        # meta; runtime callers often hand over CPU tensors that the compiled
        # graph needs on device.
        target_device = (
            torch.device("meta")
            if target_token_ids.device.type == "meta"
            else self.device
        )

        if num_tokens > 1:
            shifted = target_token_ids.narrow(0, 1, num_tokens - 1)
            last = target_token_ids.narrow(0, num_tokens - 1, 1)
            input_ids = torch.cat([shifted, last])
        else:
            input_ids = target_token_ids.clone()

        # Specialize the sampler-output shape before the compiled call.
        #
        # `raw_sampled_token_ids` is `[bs, 1]` after a prefill and
        # `[bs, K+1]` in steady state. Dynamo's automatic dynamic shapes see
        # both, mark that dimension symbolic, and then the draft's graph
        # cannot be lowered -- HLO has no dynamic shapes, so neuronx-cc
        # rejects the module with `[NCC_EMOD023] Not all StableHLO ops are
        # supported in HLO`, naming neither op nor location. (Recover the
        # location with `tools/qwen3_5/name_lowering_failure.sh`.)
        #
        # It has to be marked *here*, on the tensor about to be passed in:
        # the symbolic extent ends up on the compiled function's input
        # signature, so nothing inside the graph -- passing the extents as
        # ints, reshaping to them -- can make it static again. Both were
        # tried first.
        #
        # Specializing is free in practice. The runner already compiles the
        # prefill and decode buckets separately, so the two shapes never
        # coexist in one graph; this only stops Dynamo unifying them.
        torch._dynamo.mark_static(raw_sampled_token_ids, 1)

        input_ids = input_ids.to(target_device)
        target_positions = target_positions.to(target_device)
        target_hidden_states = target_hidden_states.to(target_device)
        last_token_indices = last_token_indices.to(target_device)
        raw_sampled_token_ids = raw_sampled_token_ids.to(target_device)

        draft_metadata = {name: attn_metadata[name] for name in self.attn_layer_names}
        _mark_metadata_static(draft_metadata)

        started = time.perf_counter()
        with (
            contextlib.nullcontext()
            if is_warmup
            else model_forward_context(self.vllm_config)
        ):
            rank_tensor = self.rank_tensor.to(target_device)
            call = dict(
                input_ids=input_ids,
                positions=target_positions,
                initial_target_hidden_states=target_hidden_states,
                attn_metadata=draft_metadata,
                sampling_positions=last_token_indices,
                rank=rank_tensor,
                raw_sampled_token_ids=raw_sampled_token_ids,
            )
            # Every extent below is marked static, so warmup must have traced
            # this exact combination or the call retraces and the stance
            # aborts it. Comparing here names the missing shape; the stance's
            # own error says only that one is missing.
            if is_warmup:
                self.shape_coverage.record(call)
            else:
                self.shape_coverage.check(call)
            stacked_tokens, drafts_only, _ = model(**call)
        elapsed = time.perf_counter() - started

        name = self.speculative_config.model
        bucket = f"mtp_draft_s{num_tokens}"
        if is_warmup:
            COMPILATION_TIME.labels(model_name=name, bucket_name=bucket).set(elapsed)
        else:
            NEFF_EXECUTION_COUNT.labels(model_name=name, bucket_name=bucket).inc()

        return stacked_tokens, drafts_only
