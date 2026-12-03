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
    from vllm_neuron.model.neuron_config import EncoderNeuronConfig

from .config import Qwen3_5TextConfig
from .parallel import resolve_sharding
from .quantization import WeightFormat, read_quantization_spec

logger = logging.getLogger(__name__)


class Qwen3_5ForCausalLM(nn.Module):
    """Select the text decoder for bare and multimodal-wrapped Qwen checkpoints."""

    #: forward() hands every kwarg to the text decoder, which assembles decode
    #: input_ids from the async-reorder arguments (model.py).
    supports_async_reorder = True

    def __init__(
        self,
        hf_config: PretrainedConfig,
        text_neuron_config: NeuronConfig | None = None,
        vision_neuron_config: "EncoderNeuronConfig | None" = None,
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
        vision_neuron_config: "EncoderNeuronConfig | None" = None,
        *,
        encoder_neuron_config: "EncoderNeuronConfig | None" = None,
    ) -> nn.Module:
        if vision_neuron_config is not None and encoder_neuron_config is not None:
            raise ValueError("Supply one encoder configuration for Qwen3.5")
        encoder_config = (
            encoder_neuron_config if encoder_neuron_config is not None else vision_neuron_config
        )
        return cls._select_implementation(hf_config, text_neuron_config, encoder_config)

    @classmethod
    def _select_implementation(
        cls,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None,
        vision_neuron_config: "EncoderNeuronConfig | None" = None,
    ) -> nn.Module:
        config = Qwen3_5TextConfig.from_configs(hf_config, neuron_config)
        # ``quantization_config`` lives on the multimodal wrapper config and
        # never reaches ``text_config``, so it is read here and attached
        # rather than in ``from_configs``.
        config.quant_spec = read_quantization_spec(hf_config)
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

        # Multi-token prediction is out of scope. This used to raise, on the
        # premise that no released checkpoint ships MTP weights so honouring
        # the config would build a subtree nothing could fill. That premise is
        # wrong: Qwen3.5-0.8B and Qwen3.8-27B both ship 15 `mtp.*` tensors, and
        # both declare mtp_num_hidden_layers=1. Raising therefore made every
        # real checkpoint unservable at every TP degree.
        #
        # Warn instead. Nothing here builds an MTP subtree -- this field is read
        # nowhere else in the model -- so the `mtp.*` weights are simply skipped
        # by prefix at load time, exactly as `model.visual.*` is, and the
        # decoder serves normally without speculative decoding.
        if config.mtp_num_hidden_layers:
            logger.warning(
                "Qwen3.5: config declares mtp_num_hidden_layers=%d, but "
                "multi-token prediction is not implemented. The mtp.* weights "
                "are skipped and the model serves as a plain decoder; "
                "speculative decoding is unavailable.",
                config.mtp_num_hidden_layers,
            )

        # Resolve the sharding policy now so an unsupported TP degree is a
        # startup error rather than a silently wrong shard.
        tp_degree = cls._tp_degree()
        resolve_sharding(config, tp_degree)

        if neuron_config is not None and neuron_config.kv_segment_size_buckets:
            logger.warning(
                "Qwen3.5 cached prefill uses bounded query tiles at head_dim=%d; "
                "the recurrence consumes one prefill bucket at a time.",
                config.head_dim,
            )

    @staticmethod
    def _tp_degree() -> int:
        """Tensor-parallel degree from vLLM, defaulting to 1 outside an engine."""
        try:
            from vllm.config import get_current_vllm_config

            return get_current_vllm_config().parallel_config.tensor_parallel_size
        except Exception:  # pragma: no cover - unit tests run outside an engine
            return 1
