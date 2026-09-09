# SPDX-License-Identifier: Apache-2.0
"""Factory for the Qwen3.5-family text decoder (Qwen3.5 / 3.6 / 3.8).

Validates up front so unsupported configurations fail with a clear message
rather than deep inside weight loading or, worse, silently. Follows the shape of
``qwen3/factory.py`` and ``deepseek_v4/factory.py``: subclass ``nn.Module`` to
satisfy vLLM's ``ModelRegistry``, but hand back the real implementation from the
``from_configs`` classmethod.
"""

import logging
from typing import TYPE_CHECKING

import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

if TYPE_CHECKING:
    from vllm_neuron.model.neuron_config import VisionNeuronConfig

from .config import Qwen3_5TextConfig
from .parallel import resolve_sharding
from .quantization import WeightFormat, read_quantization_spec

logger = logging.getLogger(__name__)


class Qwen3_5ForCausalLM(nn.Module):
    """Factory that validates config and selects the Qwen3.5 implementation.

    The second parameter is named ``text_neuron_config`` rather than
    ``neuron_config`` to match what the runner actually calls. Every released
    Qwen3.5-family checkpoint carries a ``vision_config``, which makes
    ``platform.py::_resolve_vision_auto_config`` synthesize a
    ``vision_neuron_config``; ``neuron_model_runner.load_model`` then takes its
    multimodal branch and calls
    ``from_configs(hf_config=..., text_neuron_config=..., vision_neuron_config=...)``
    by keyword. A ``(hf_config, neuron_config)`` signature raises
    ``TypeError: got an unexpected keyword argument 'text_neuron_config'`` on
    every rank, at every TP degree including 1 -- so no released checkpoint
    could load at all. The positional two-argument call used by the text-only
    branch still works unchanged.

    Mirrors ``qwen3_vl/factory.py``, which already carries this signature.
    """

    def __init__(
        self,
        hf_config: PretrainedConfig,
        text_neuron_config: NeuronConfig | None = None,
        vision_neuron_config: "VisionNeuronConfig | None" = None,
    ) -> None:
        super().__init__()
        self._model = self._select_implementation(
            hf_config, text_neuron_config, vision_neuron_config
        )

    def forward(self, *args, **kwargs):
        return self._model(*args, **kwargs)

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        text_neuron_config: NeuronConfig | None = None,
        vision_neuron_config: "VisionNeuronConfig | None" = None,
    ) -> nn.Module:
        return cls._select_implementation(
            hf_config, text_neuron_config, vision_neuron_config
        )

    @classmethod
    def _select_implementation(
        cls,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None,
        vision_neuron_config: "VisionNeuronConfig | None" = None,
    ) -> nn.Module:
        config = Qwen3_5TextConfig.from_configs(hf_config, neuron_config)
        # ``quantization_config`` lives on the multimodal wrapper config and
        # never reaches ``text_config``, so it is read here and attached
        # rather than in ``from_configs``.
        config.quant_spec = read_quantization_spec(hf_config)
        # Engine-level, not checkpoint-level, so it arrives the same way.
        # Attention selects its prefill path from this; see
        # ``Qwen3_5TextConfig.has_cached_prefill_context``.
        config.prefix_caching = cls._prefix_caching_enabled()
        cls._validate_config(config, neuron_config)

        if vision_neuron_config is not None:
            # Accepted so the checkpoint loads, then dropped: this module is the
            # text decoder only, and no vision tower is built. Multimodal input
            # is therefore not served -- the weights under ``model.visual.*``
            # are skipped by prefix at load time. Warn rather than raise,
            # because the runner supplies this config from the mere presence of
            # hf_config.vision_config, not because the caller asked for images.
            logger.warning(
                "Qwen3.5: a vision_neuron_config was supplied but the vision "
                "tower is not implemented; serving the text decoder only. "
                "Image and video inputs will not work."
            )

        from .model import Qwen3_5TextForCausalLM as Model

        return Model.from_configs(config, neuron_config)

    @classmethod
    def _validate_config(
        cls, config: Qwen3_5TextConfig, neuron_config: NeuronConfig | None
    ) -> None:
        quantization = neuron_config.quantization if neuron_config else None
        if quantization not in (None, "bf16", "fp8"):
            raise ValueError(
                f"quantization={quantization!r} is not supported for the "
                "Qwen3.5 family. Implemented: None/'bf16', and 'fp8' "
                "(per-channel weights, runtime activation scales)."
            )

        if quantization == "fp8":
            # Fail here, not ten minutes into graph extraction with a NKI
            # assertion. See the docstring for the measured platform matrix.
            from .model_fp8 import unsupported_platform_reason

            reason = unsupported_platform_reason()
            if reason is not None:
                raise ValueError(f"quantization='fp8': {reason}")

            # Say the cost out loud. Quantizing to e4m3 is lossy in a way the
            # BF16 path is not: measured on the real 27B, each quantized
            # weight tensor carries ~2.6% relative error. That is normal for
            # weight-only FP8 and usually harmless, but it is a change in
            # output that no startup check can verify.
            logger.warning(
                "Qwen3.5: serving with per-channel FP8 weights. The MLP and "
                "full-attention projections are quantized (~70%% of weights); "
                "GatedDeltaNet layers, embeddings and lm_head stay BF16. "
                "Expect ~2.6%% relative error per quantized tensor -- validate "
                "output quality against the BF16 baseline before deploying."
            )

        # A quantized checkpoint used to be refused here, because nothing
        # downstream read its scale tensors: ``text_weight_mappings`` names
        # only ``.weight`` keys, so every ``.weight_scale_inv`` landed in
        # ``unexpected_keys`` and the loader cast the raw fp8 bytes to
        # bfloat16 -- fluent, confidently wrong output announced by nothing.
        #
        # ``weight_loaders_fp8_checkpoint`` now reads that format:
        # ``load_weights`` adds the scale keys and wraps each affected loader
        # so its slices arrive dequantized, leaving the sharding, QKV fusion
        # and ROW requantization that follow unchanged. Verified against the
        # real ``Qwen/Qwen3.8-27B-FP8`` (2.5-2.6% per requantized tensor, the
        # e4m3 floor) by ``tools/qwen3_5/run_fp8_checkpoint_gate.py``.
        #
        # Only the block-scaled format is readable. Anything else this parser
        # learns to recognize in future must be refused until it, too, has a
        # loader -- silence here is the failure mode described above.
        spec = config.quant_spec
        if spec is not None and spec.is_quantized():
            if spec.weight_format is not WeightFormat.FP8_BLOCK128:
                raise ValueError(
                    f"checkpoint declares {spec.weight_format.value} weights, "
                    "which Qwen3.5 has no loader for: the scale tensors would "
                    "be discarded and the quantized bytes reinterpreted as "
                    "BF16, which produces plausible-looking garbage rather "
                    "than an error. Serve the unquantized BF16 checkpoint "
                    "instead."
                )
            logger.info(
                "Qwen3.5: reading a block-scaled FP8 checkpoint (%s). The "
                "128x128 tile scales are dequantized on load; MLP and "
                "full-attention shards are requantized to per-channel FP8, "
                "and GatedDeltaNet -- which this format also quantizes -- is "
                "dequantized to BF16 for lack of a kernel quantization path.",
                spec.weight_format.value,
            )

        # Multi-token prediction is implemented, opt-in, and built elsewhere:
        # `qwen3_5/mtp.py` holds the predictor and the engine reaches it only
        # through `speculative_config={"method": "mtp", ...}`. The target
        # decoder never builds it, so with speculation off the `mtp.*` weights
        # are still skipped by prefix at load time -- exactly as
        # `model.visual.*` is -- and no speculative state is allocated.
        #
        # This is therefore an INFO, not a warning: a checkpoint declaring a
        # predictor it is not being asked to use is the ordinary case, and it
        # used to say "not implemented", which is now false.
        if config.mtp_num_hidden_layers:
            logger.info(
                "Qwen3.5: checkpoint declares mtp_num_hidden_layers=%d. The "
                "predictor is available for speculative decoding via "
                "speculative_config={'method': 'mtp', "
                "'num_speculative_tokens': K}; without it the mtp.* weights "
                "are skipped and the model serves as a plain decoder.",
                config.mtp_num_hidden_layers,
            )

        # Resolve the sharding policy now so an unsupported TP degree is a
        # startup error rather than a silently wrong shard.
        tp_degree = cls._tp_degree()
        resolve_sharding(config, tp_degree)

        # Automatic prefix caching is refused, and the reason is correctness
        # rather than performance.
        #
        # A prefix hit hands the model a request whose first N tokens are
        # already computed: `num_computed_tokens > 0`, those tokens not
        # re-presented as input. For the full-attention layers that works --
        # the shared KV is in the block table and `cached_prefill_attention`
        # reads it. For the GatedDeltaNet layers it does not. Their state is
        # per *request*, one page spanning `max_model_len`
        # (`Qwen3_5GatedDeltaNet.state_index`), and `cached_seq_len > 0` is
        # what tells `forward_paged` to *keep* the page it was given rather
        # than zero it. A request that inherits someone else's prefix owns a
        # different page, which was never advanced over that prefix -- so it
        # resumes the recurrence from stale or zero state while attention
        # correctly sees the shared context.
        #
        # Nothing raises when that happens. The layer kinds simply disagree
        # about how much history exists, and the model emits fluent output
        # conditioned on a prefix half of it never saw.
        #
        # Fixing it means vLLM's `mamba_cache_mode="align"` state pages, so a
        # recurrent snapshot can be shared and copied at a page boundary the
        # way KV blocks are. That is real work, and on this hardware it is
        # unlikely to pay for itself: a single Trainium2 device with 4 cores
        # and 96 GB leaves a small block pool, so there is little room to
        # retain prefixes long enough to hit them. Refusing is therefore the
        # honest state, not a placeholder -- and it is a startup error rather
        # than a warning because the failure it prevents is silent.
        #
        # Chunked prefill is unaffected and still supported: a chunk's prior
        # context is *its own* request's, so the state page it resumes from is
        # the one that wrote it.
        if config.prefix_caching:
            raise ValueError(
                "Qwen3.5 does not support automatic prefix caching. A prefix "
                "hit shares full-attention KV between requests but not the "
                "GatedDeltaNet recurrent state, which is per request and "
                "cannot yet be shared at a page boundary "
                "(mamba_cache_mode='align' is not implemented). The layer "
                "kinds would then disagree about how much history exists and "
                "the model would emit fluent output conditioned on a prefix "
                "most of it never saw, with no error. Serve with "
                "'--no-enable-prefix-caching'. Chunked prefill "
                "(max_num_batched_tokens < max_model_len) is supported and "
                "unaffected."
            )

        # Read the segment buckets off the argument rather than off
        # ``config.neuron_config``. They are the same object in the real path
        # -- ``from_configs`` attaches it -- but ``_validate_config`` is also
        # called directly, with the config and the neuron config as separate
        # arguments, and inferring from the config there would silently report
        # "not chunked" for a chunked run.
        segmented = bool(
            neuron_config is not None and neuron_config.kv_segment_size_buckets
        )
        if segmented:
            logger.info(
                "Qwen3.5 chunked prefill is on: attention gathers the whole "
                "addressable context and masks by absolute position, in "
                "bounded query tiles at head_dim=%d. The recurrence consumes "
                "one prefill bucket at a time.",
                config.head_dim,
            )

    @staticmethod
    def _prefix_caching_enabled() -> bool:
        """Whether the engine turned on automatic prefix caching.

        Defaults to ``False`` outside an engine, which is what every unit test
        and offline tool wants: no engine means no prefix hits, and the
        single-shot prefill path is the one they are checking.
        """
        try:
            from vllm.config import get_current_vllm_config

            cache_config = get_current_vllm_config().cache_config
            return bool(getattr(cache_config, "enable_prefix_caching", False))
        except Exception:  # pragma: no cover - unit tests run outside an engine
            return False

    @staticmethod
    def _tp_degree() -> int:
        """Tensor-parallel degree from vLLM, defaulting to 1 outside an engine."""
        try:
            from vllm.config import get_current_vllm_config

            return get_current_vllm_config().parallel_config.tensor_parallel_size
        except Exception:  # pragma: no cover - unit tests run outside an engine
            return 1
