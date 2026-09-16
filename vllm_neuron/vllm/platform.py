# SPDX-License-Identifier: Apache-2.0
"""
Neuron Platform implementation for vLLM

This module provides the NeuronPlatform class that integrates vLLM Neuron with vLLM's
platform plug-in system.
"""

import logging
import os
import sys
import time as _time
from multiprocessing.process import BaseProcess
from typing import TYPE_CHECKING

import torch
from vllm_neuron import envs
from vllm_neuron.vllm.patches import Phase, apply_phase
from vllm_neuron.vllm.scheduler_selection import resolve_neuron_scheduler_cls

from vllm.platforms import Platform, PlatformEnum
from vllm.v1.attention.backends.registry import AttentionBackendEnum

if TYPE_CHECKING:
    from vllm.v1.attention.selector import AttentionSelectorConfig
    from vllm.config import VllmConfig
    from vllm.inputs import EngineInput
    from vllm.sampling_params import SamplingParams
    from vllm.pooling_params import PoolingParams
else:
    VllmConfig = None

logger = logging.getLogger(__name__)

SO_DISABLED_MESSAGE = (
    "Structured outputs were requested, but this Neuron server was started "
    "with additional_config.neuron_config.enable_structured_outputs=false. "
    "Restart the server with enable_structured_outputs=true to serve "
    "structured-output requests. For this SO-off-only server, retry the "
    "request without structured_outputs."
)


# Relax DCP config validation for prefill-side DCP where TP <= num_kv_heads.
# Upstream asserts TP > num_kv_heads when DCP is enabled, but prefill DCP
# shards attention across the DCP sub-group, not full TP.
#
# During plugin registration, vllm.config.model may not be importable due to
# circular imports. We attempt eagerly; if that fails we use sys.addaudithook
# to patch as soon as the module loads. The hook self-disables after one
# successful patch, so ongoing overhead is a single boolean check per import.
_dcp_config_patched = False


def _patch_dcp_config_validation():
    """Patch ModelConfig.verify_with_parallel_config to skip DCP checks on prefill.

    Called during plugin registration. If the import fails (circular import),
    installs an audit hook that patches on first successful import of
    vllm.config.model. The hook is lightweight (one boolean check) after
    firing and cannot be removed per CPython API, but the cost is negligible
    compared to import overhead itself.
    """
    global _dcp_config_patched
    if _dcp_config_patched:
        return
    _dcp_config_patched = True

    try:
        from vllm.config.model import ModelConfig

        _apply_dcp_patch(ModelConfig)
    except (ImportError, AttributeError):
        # Circular import during plugin registration. Use an audit hook to
        # apply the patch as soon as vllm.config.model finishes loading.
        # The hook fires on every "import" event but self-disables (via
        # _applied flag) after the first successful patch, reducing ongoing
        # cost to a single boolean check per subsequent import.
        import sys

        _applied = [False]

        def _audit_hook(event, args):
            if _applied[0]:
                return
            if event == "import" and "vllm.config" in str(args[0]):
                mod = sys.modules.get("vllm.config.model")
                if mod is not None and hasattr(mod, "ModelConfig"):
                    _applied[0] = True
                    _apply_dcp_patch(mod.ModelConfig)

        sys.addaudithook(_audit_hook)


def _apply_dcp_patch(ModelConfig):
    """Monkey-patch verify_with_parallel_config to bypass DCP assertion for prefill."""
    if getattr(
        ModelConfig.__dict__.get("verify_with_parallel_config"),
        "_neuron_dcp_patched",
        False,
    ):
        return

    _orig_verify = ModelConfig.verify_with_parallel_config

    def _patched_verify(self, parallel_config):
        dcp = parallel_config.decode_context_parallel_size
        if dcp > 1 and not self.use_mla:
            saved_dcp = parallel_config.decode_context_parallel_size
            parallel_config.decode_context_parallel_size = 1
            _orig_verify(self, parallel_config)
            parallel_config.decode_context_parallel_size = saved_dcp
            return
        _orig_verify(self, parallel_config)

    _patched_verify._neuron_dcp_patched = True
    ModelConfig.verify_with_parallel_config = _patched_verify


#: Architectures with a stage-partitioned implementation, and the precisions
#: each one has partitioned. Keyed by ``model_config.architecture``.
#:
#: The Qwen3.5 family declares ``Qwen3_5ForConditionalGeneration`` in every
#: released checkpoint (they are multimodal wrappers whose text decoder is what
#: this backend serves), so both names appear -- omitting the wrapper name
#: would make every real checkpoint unservable under PP while the tests, which
#: use the bare name, passed.
_PIPELINE_SUPPORTED_ARCHITECTURES: dict[str, frozenset] = {
    "GptOssForCausalLM": frozenset({"bf16"}),
    "Qwen3_5ForCausalLM": frozenset({"bf16", "fp8", None}),
    "Qwen3_5ForConditionalGeneration": frozenset({"bf16", "fp8", None}),
}


def _decoder_layer_count(hf_config) -> int | None:
    """The decoder-layer count, wherever this family keeps it.

    GPT-OSS puts ``num_hidden_layers`` at the top level. Every released
    Qwen3.5-family checkpoint is a multimodal wrapper that keeps it under
    ``text_config`` instead, so reading only the top level made pipeline
    parallelism reject every real Qwen checkpoint with "hf_config has no
    num_hidden_layers" -- while a hand-written text-only config worked.

    The top level is preferred when both exist, so a config that carries the
    count in the ordinary place is unaffected.
    """
    for source in (hf_config, getattr(hf_config, "text_config", None)):
        count = getattr(source, "num_hidden_layers", None)
        if count is not None:
            return count
    return None


class NeuronPlatform(Platform):
    # OOT (Out-Of-Tree) refers to hardware platforms that are integrated with vLLM
    # through plugin projects.
    _enum = PlatformEnum.OOT
    # Note we need to make sure TorchNeuron Native has been imported before
    # getting here. This is to guarantee the privateuseone binding and
    # neuron renaming has been registered with torch.
    device_name: str = "cpu" if envs.VLLM_NEURON_CPU_MODE else "neuron"
    device_type: str = "cpu" if envs.VLLM_NEURON_CPU_MODE else "neuron"
    ray_device_key: str = "neuron_cores"
    supported_quantization: list[str] = [
        "neuron_quant",
        "compressed-tensors",
        "modelopt",
        # ``quant_method: "fp8"`` -- what a block-scaled FP8 release such as
        # Qwen/Qwen3.8-27B-FP8 declares. vLLM auto-detects this from the
        # checkpoint's own quantization_config, so without it here the
        # checkpoint cannot be pointed at at all ("fp8 quantization is
        # currently not supported in neuron"), whatever the model's loader is
        # able to read.
        #
        # It describes the *checkpoint*, not what the device runs. The 128x128
        # tile scales are dequantized on the loader thread and each rank's
        # shard is requantized to the per-channel form the kernels take, so no
        # device graph ever sees block-scaled FP8 -- the same relationship the
        # ``_cpu_dequant_quantizations`` note below describes, arrived at from
        # the checkpoint side rather than from operator intent.
        "fp8",
    ]
    # Neuron quantization paths that CPU-dequant compressed-tensors weights to
    # BF16 on the loader thread. On these paths the device only ever sees BF16
    # (the graph is identical to bf16), so an on-disk compressed-tensors weight/
    # activation quant config describes the checkpoint, not what the device runs.
    # The KV-cache-only guard in _validate_quantization_config is waived for
    # them -- gated on operator intent (neuron_config.quantization), NOT the
    # checkpoint format, so pointing at an MXFP8 checkpoint WITHOUT selecting
    # this path still fails loud.
    _cpu_dequant_quantizations: frozenset[str] = frozenset({"mxfp8"})

    @classmethod
    def register_custom_kv_cache_specs(cls, vllm_config: "VllmConfig") -> None:
        """Validate the heterogeneous specs DeepSeek-V4 relies on.

        vLLM owns these spec classes and registers their lifecycle managers
        before invoking this platform hook. Neuron does not introduce a shadow
        spec: doing so would fork the scheduler semantics. This hook makes that
        upstream contract an executable compatibility check.

        ``RSWASpec`` is deliberately absent from the required set: it lands in
        vLLM 0.26 and no DeepSeek-V4 layer declares an R-SWA cache. Only the
        synthetic model does, and ``kv_spec_conversion`` rejects that path with
        a NotImplementedError rather than letting it reach a manager lookup.
        """
        from vllm.v1.kv_cache_interface import (
            MLAAttentionSpec,
            SlidingWindowMLASpec,
        )
        from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry

        required = (
            MLAAttentionSpec(
                block_size=128,
                num_kv_heads=1,
                head_size=512,
                dtype=torch.bfloat16,
            ),
            MLAAttentionSpec(
                block_size=128,
                num_kv_heads=1,
                head_size=512,
                dtype=torch.bfloat16,
                compress_ratio=4,
            ),
            MLAAttentionSpec(
                block_size=128,
                num_kv_heads=1,
                head_size=512,
                dtype=torch.bfloat16,
                compress_ratio=128,
            ),
            SlidingWindowMLASpec(
                block_size=32,
                num_kv_heads=1,
                head_size=512,
                dtype=torch.bfloat16,
                sliding_window=128,
            ),
            SlidingWindowMLASpec(
                block_size=4,
                num_kv_heads=1,
                head_size=2048,
                dtype=torch.float32,
                sliding_window=8,
            ),
            SlidingWindowMLASpec(
                block_size=8,
                num_kv_heads=1,
                head_size=1024,
                dtype=torch.float32,
                sliding_window=128,
            ),
        )
        missing = [
            type(spec).__name__
            for spec in required
            if KVCacheSpecRegistry.get_manager_class(spec) is None
        ]
        if missing:
            raise RuntimeError(
                "vLLM did not register lifecycle managers required by "
                f"Neuron heterogeneous caches: {missing}"
            )
    device_control_env_var: str = "NEURON_VISIBLE_DEVICES"
    _device_count: int = -1
    _termination_timeout_patched: bool = False
    # Max embeds a single image can produce. Set once in check_and_update_config.
    # None means "no vision validation". In embed (post-merge) space so
    # validate_request can compare directly against mm_pos.length.
    _max_embeds_per_image: int | None = None
    # Structured outputs are request-level, while the SO-off perf mode is a
    # server-level compile choice. Validate requests before they reach the
    # engine so a bad request returns a normal request error.
    _enable_structured_outputs: bool = False
    _deepseek_dense_csa_bound = None

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        # TODO: Return based on hardware generation like GPUs and TPUs
        # It is only used for logging and debugging - hence not critical
        return f"neuron:{device_id}"

    @classmethod
    def pre_register_and_update(cls, parser=None) -> None:
        """Register Neuron model architectures before ModelConfig validation."""
        import os

        if os.environ.get("VLLM_NEURON_SYNTHETIC_MODEL") == "1":
            from vllm.model_executor.models.registry import ModelRegistry

            ModelRegistry.register_model(
                "SyntheticNeuronModel",
                "vllm_neuron.model.synthetic:SyntheticNeuronModel",
            )

    @classmethod
    def update_block_size_for_backend(cls, vllm_config: "VllmConfig") -> None:
        """Default block_size to 32 for Neuron when the user didn't override."""
        cache_config = vllm_config.cache_config
        if cache_config.user_specified_block_size:
            return
        cache_config.block_size = 32

    @classmethod
    def apply_config_platform_defaults(cls, vllm_config: "VllmConfig") -> None:
        """Default optimization_level to O1 on Neuron (vLLM defaults to O2).

        O1 preserves the optlevel vllm-neuron has always compiled with.
        vLLM doesn't track whether the user set the level explicitly, so an
        explicit O2 is detected from argv (CLI only); other levels pass
        through. Offline LLM(optimization_level=O2) is indistinguishable
        from the default and also maps to O1 — pass O3 to force -O3.
        """
        from vllm.config.vllm import OptimizationLevel

        explicit = any(a.startswith("--optimization-level") for a in sys.argv)
        if explicit:
            logger.info(
                "Explicit --optimization-level: keeping O%s",
                vllm_config.optimization_level.value,
            )
            return
        # Not explicit on the CLI. Non-O2 values can only come from the
        # offline API — respect them; only the ambiguous default lowers.
        if vllm_config.optimization_level == OptimizationLevel.O2:
            vllm_config.optimization_level = OptimizationLevel.O1
            logger.info("Defaulting optimization level to O1 on Neuron")

    @classmethod
    def _resolve_vision_auto_config(
        cls, vllm_config: "VllmConfig", model_config
    ) -> None:
        """Auto-generate vision token buckets when not explicitly configured. Only called for models with hf_config.vision_config."""
        from vllm_neuron.model.neuron_config import VisionNeuronConfig
        from vllm_neuron.utils.bucket_utils import (
            get_default_num_vision_tokens_buckets,
            next_power_of_2,
        )

        if "vision_neuron_config" not in vllm_config.additional_config:
            vllm_config.additional_config["vision_neuron_config"] = {}
        vnc_dict = vllm_config.additional_config["vision_neuron_config"]
        block_size = vnc_dict.get(
            "vision_attention_block_size",
            VisionNeuronConfig.vision_attention_block_size,
        )

        mm_config = getattr(model_config, "multimodal_config", None)
        user_max_pixels = None
        if mm_config and mm_config.mm_processor_kwargs:
            user_max_pixels = mm_config.mm_processor_kwargs.get("max_pixels")
        if user_max_pixels:
            from vllm_neuron.utils.vision_utils import get_max_pixels_token_count

            per_image_tokens = get_max_pixels_token_count(
                model_config.hf_config, user_max_pixels
            )
            if per_image_tokens is not None and per_image_tokens > block_size:
                block_size = next_power_of_2(per_image_tokens)
                vnc_dict["vision_attention_block_size"] = block_size
                logger.warning(
                    "Block size increased to %d to fit max_pixels=%d. Performance may be degraded for lower-resolution inputs.",
                    block_size,
                    user_max_pixels,
                )

        if vnc_dict.get("num_vision_tokens_buckets"):
            if vnc_dict.get("max_vision_seq_len"):
                raise ValueError(
                    "Cannot set both num_vision_tokens_buckets and max_vision_seq_len in vision_neuron_config. Use num_vision_tokens_buckets for explicit control, or max_vision_seq_len to cap auto-generated buckets."
                )
            max_explicit = max(vnc_dict["num_vision_tokens_buckets"])
            if max_explicit < block_size:
                raise ValueError(
                    f"Largest bucket ({max_explicit}) is smaller than vision_attention_block_size ({block_size}). Increase num_vision_tokens_buckets or reduce max_pixels."
                )
            return

        from vllm_neuron.utils.vision_utils import get_vision_token_merge_factor

        merge_factor = get_vision_token_merge_factor(model_config.hf_config)
        max_model_len = vllm_config.model_config.max_model_len
        max_bucket = next_power_of_2(max_model_len * merge_factor)

        max_vision_seq_len = vnc_dict.get("max_vision_seq_len") or block_size
        if max_vision_seq_len < block_size:
            raise ValueError(
                f"max_vision_seq_len ({max_vision_seq_len}) must be >= "
                f"vision_attention_block_size ({block_size})."
            )
        max_bucket = min(max_bucket, max_vision_seq_len)

        buckets = get_default_num_vision_tokens_buckets(max_bucket, block_size)
        vnc_dict["num_vision_tokens_buckets"] = buckets

        logger.info(
            "Auto-generated vision buckets %s (max_model_len=%d, max_vision_seq_len=%d).",
            buckets,
            max_model_len,
            max_vision_seq_len,
        )
        if max_vision_seq_len < next_power_of_2(max_model_len * merge_factor):
            logger.info(
                "Vision buckets are capped by max_vision_seq_len=%d. "
                "Set max_vision_seq_len in vision_neuron_config to increase.",
                max_vision_seq_len,
            )

    @staticmethod
    def _reject_v2_model_runner() -> None:
        """Reject an explicit request for vLLM's V2 model runner.

        Neuron always runs its own v1-style NeuronModelRunner and has no V2 model
        runner. When V2 is enabled, the base scheduler stops sending
        CachedRequestData.all_token_ids, which our worker reads -- so honoring V2
        would crash mid-decode with a KeyError -> EngineDeadError. The plugin's
        _init_backend defaults VLLM_USE_V2_MODEL_RUNNER to "0" so V2 is never
        turned on implicitly; this guard catches the case where a user sets it
        truthy explicitly, failing fast with an actionable message instead of the
        confusing runtime crash.
        """
        raw = os.environ.get("VLLM_USE_V2_MODEL_RUNNER")
        if raw is not None and raw.strip().lower() in ("1", "true", "yes", "on"):
            raise ValueError(
                "VLLM_USE_V2_MODEL_RUNNER is set to a truthy value, but the "
                "Neuron platform does not implement vLLM's V2 model runner "
                "(it always uses the v1-style NeuronModelRunner). Unset the "
                "variable or set VLLM_USE_V2_MODEL_RUNNER=0."
            )

    @classmethod
    def check_and_update_config(cls, vllm_config: "VllmConfig") -> None:
        """Configure vLLM for vLLM Neuron platform."""
        cls._reject_v2_model_runner()

        # Assert the upstream symbols the platform-config patches below depend on
        # still look the way they expect. Runs first so drift is reported before
        # any patch installs itself against a moved target.
        apply_phase(Phase.PLATFORM_CONFIG)

        cls._patch_termination_timeouts()

        model_config = vllm_config.model_config
        if model_config is None:
            return

        cls._normalize_deepseek_v4_hf_config(model_config)
        cls._validate_deepseek_v4_unsupported_features(vllm_config)
        cls._validate_qwen3_unsupported_features(vllm_config)
        cls._configure_deepseek_v4_dense_csa_bound(model_config)

        # Frontend multimodal patchify runs under vLLM's
        # set_default_torch_num_threads(), which pins torch to OMP_NUM_THREADS or
        # 1 when unset -- so patchify runs single-threaded by default. Default OMP
        # to a small count so it parallelizes. Workers inherit this and reset to 1
        # in NeuronWorker.init_device; setdefault lets an operator value win.
        if model_config.multimodal_config is not None:
            os.environ.setdefault("OMP_NUM_THREADS", str(min(8, os.cpu_count() or 1)))

        neuron_config = vllm_config.additional_config.get("neuron_config", {})
        enable_structured_outputs = neuron_config.get(
            "enable_structured_outputs", False
        )
        if not isinstance(enable_structured_outputs, bool):
            raise ValueError(
                "enable_structured_outputs must be a boolean, "
                f"got {enable_structured_outputs}"
            )
        cls._enable_structured_outputs = enable_structured_outputs

        # Component DP on dense models needs the MoE/DP engine path to
        # preserve data_parallel_size across engine core subprocesses.
        if cls._has_neuron_component_dp(vllm_config):
            cls._validate_component_dp_config(vllm_config)
        cls._maybe_enable_moe_for_component_dp(vllm_config)

        cls._validate_dcp_config(vllm_config)
        cls._validate_pipeline_parallel_config(vllm_config)
        cls._auto_set_neuron_connector_module_path(vllm_config)
        cls._auto_set_neuron_ec_connector_module_path(vllm_config)
        cls._validate_quantization_config(vllm_config)

        parallel_config = vllm_config.parallel_config
        # TODO: Implement a CPU fallback based on the value from DeviceConfig
        if parallel_config.worker_cls == "auto":
            parallel_config.worker_cls = (
                "vllm_neuron.vllm.worker.neuron_worker.NeuronWorker"
            )
            # block_size is set in `update_block_size_for_backend`.
            # TODO: Move all Neuron specific config overrides into a separate function
            # TODO: Can vLLM to vLLM Neuron config mapping be done here after the overrides are applied?

        allowed_backends = ("mp", "uni")
        if parallel_config.distributed_executor_backend not in allowed_backends:
            # multi-process executor is now the default executor in vLLM. But want
            # to explicitly set it here for clarity
            parallel_config.distributed_executor_backend = "mp"

        logger.warning(
            f"Neuron Platform only supports the following distributed executor backends: {allowed_backends}, using {parallel_config.distributed_executor_backend}"
        )

        # Set custom scheduler for Neuron platform
        scheduler_config = vllm_config.scheduler_config

        if scheduler_config.enable_chunked_prefill:
            logger.warning(
                "Chunked prefill is enabled on Neuron platform. Currently Neuron only supports"
                " chunking prefills with batch size of 1. Mixing prefill and decode in the same"
                " batch is not supported"
            )

        # Note: we do NOT set disable_chunked_mm_input=True here because
        # upstream vLLM enforces max_tokens_per_mm_item <= max_num_batched_tokens
        # when that flag is set — which fails for models like Qwen3-VL where a
        # single image can theoretically produce more tokens than our
        # max_num_batched_tokens. The encoder budget cap in NeuronScheduler
        # already prevents overflow without needing this flag.

        if hasattr(model_config.hf_config, "vision_config"):
            cls._resolve_vision_auto_config(vllm_config, model_config)

        # Compute per-image embed limit for request validation.
        # Buckets are in raw-token space; mm_pos.length is in embed space.
        # Convert once here: max_embeds = max_bucket / merge_factor.
        vision_config_dict = vllm_config.additional_config.get("vision_neuron_config")
        if vision_config_dict:
            buckets = vision_config_dict.get("num_vision_tokens_buckets")
            if buckets:
                from vllm_neuron.utils.vision_utils import (
                    get_vision_token_merge_factor,
                )

                merge_factor = get_vision_token_merge_factor(model_config.hf_config)
                cls._max_embeds_per_image = max(buckets) // max(merge_factor, 1)

        if envs.VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_ENABLE:
            # Capture copies a forward's inputs to host via a standalone op run
            # just before a plain execute. Under async scheduling the input
            # buffers may still hold, or be overwritten by, another in-flight
            # forward, so the op could serialize the wrong tensors — require
            # synchronous scheduling.
            if scheduler_config.async_scheduling:
                raise ValueError(
                    "Snapshot capture (VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_ENABLE) is "
                    "incompatible with async scheduling. Disable async "
                    "scheduling (async_scheduling=False or "
                    "--no-async-scheduling) to capture snapshots."
                )
            # Resolve (and cache) the snapshot config now so a malformed
            # selection or FORMAT fails at startup, not on the first forward.
            from vllm_neuron.snapshot.config import get_snapshot_config

            get_snapshot_config()

        # Override the default vLLM scheduler with our custom Neuron scheduler.
        # We override even when it is already set to an upstream default path.
        resolved = resolve_neuron_scheduler_cls(
            scheduler_config.scheduler_cls, scheduler_config.async_scheduling
        )
        if resolved is not None:
            scheduler_config.scheduler_cls = resolved
        else:
            logger.warning(
                "scheduler_cls already set to non-default: %s, "
                "NOT overriding with custom Neuron scheduler",
                scheduler_config.scheduler_cls,
            )

    @classmethod
    def validate_request(
        cls,
        processed_inputs: "EngineInput",
        params: "SamplingParams | PoolingParams",
    ) -> None:
        """Reject requests unsupported by the current Neuron server config.

        Called per-request before scheduling. Raises ValueError before model
        execution so SO-off servers do not enter the SO mask path.
        """
        if (
            not cls._enable_structured_outputs
            and getattr(params, "structured_outputs", None) is not None
        ):
            raise ValueError(SO_DISABLED_MESSAGE)

        if cls._deepseek_dense_csa_bound is not None:
            from vllm_neuron.model.deepseek_v4.dense_csa import check_admission

            prompt_ids = processed_inputs.get("prompt_token_ids")
            if prompt_ids is None:
                prompt_embeds = processed_inputs.get("prompt_embeds")
                if prompt_embeds is None:
                    raise ValueError(
                        "DeepSeek-V4 dense-CSA admission requires prompt token count"
                    )
                prompt_tokens = prompt_embeds.shape[0]
            else:
                prompt_tokens = len(prompt_ids)
            check_admission(
                prompt_tokens,
                getattr(params, "max_tokens", None),
                cls._deepseek_dense_csa_bound,
            )

        if cls._max_embeds_per_image is None:
            return

        mm_placeholders = processed_inputs.get("mm_placeholders")
        if not mm_placeholders:
            return

        for modality, positions in mm_placeholders.items():
            for mm_pos in positions:
                # Use get_num_embeds(), not length: a video placeholder span
                # interleaves timestamp TEXT tokens with the vision embeds
                # (is_embed mask), so length overcounts what the vision
                # encoder actually produces. For images they are equal.
                num_embeds = mm_pos.get_num_embeds()
                if num_embeds > cls._max_embeds_per_image:
                    raise ValueError(
                        f"A {modality} in this request produces "
                        f"{num_embeds} embedding tokens, which exceeds "
                        f"the maximum supported by the compiled vision "
                        f"encoder ({cls._max_embeds_per_image}). Reduce the "
                        f"image resolution (e.g. set max_pixels in "
                        f"mm_processor_kwargs) or increase "
                        f"num_vision_tokens_buckets in vision_neuron_config."
                    )

    @classmethod
    def _validate_qwen3_unsupported_features(cls, vllm_config: "VllmConfig") -> None:
        """Reject parallelism modes the Qwen3 dense model does not implement.

        Llama implements component data parallelism and decode context
        parallelism; Qwen3 shards across the tensor-parallel group only. Both
        knobs are otherwise model-agnostic, so without this the model builds
        TP-only weights and then reads DP-gathered batches, or reads a cache
        holding 1/dcp_size of the tokens -- wrong tokens, no error.
        """
        model_config = vllm_config.model_config
        hf_config = getattr(model_config, "hf_config", None)
        if getattr(hf_config, "model_type", None) != "qwen3":
            return

        neuron_config = vllm_config.additional_config.get("neuron_config", {})
        for field in (
            "attention_dp_size",
            "embedding_dp_size",
            "lm_head_dp_size",
            "mlp_dp_size",
        ):
            value = neuron_config.get(field, 1)
            if value != 1:
                raise NotImplementedError(
                    f"Qwen3 does not implement component data parallelism: "
                    f"{field}={value}. Leave {field} at 1."
                )

        dcp_size = getattr(
            vllm_config.parallel_config, "decode_context_parallel_size", 1
        )
        if dcp_size and dcp_size > 1:
            raise NotImplementedError(
                "Qwen3 does not implement decode context parallelism: its "
                f"attention reads an unsharded KV cache. Got "
                f"decode_context_parallel_size={dcp_size}; set it to 1."
            )

    @classmethod
    def _validate_deepseek_v4_unsupported_features(cls, vllm_config: "VllmConfig") -> None:
        """Reject lifecycle features whose compressor-state semantics are unproven."""
        model_config = vllm_config.model_config
        hf_config = getattr(model_config, "hf_config", None)
        if getattr(hf_config, "model_type", None) != "deepseek_v4":
            return
        if getattr(vllm_config.cache_config, "enable_prefix_caching", False):
            raise NotImplementedError(
                "DeepSeek-V4 prefix caching is disabled until compressor carry-state "
                "reuse semantics are implemented and lifecycle-tested"
            )
        if vllm_config.speculative_config is not None:
            raise NotImplementedError(
                "DeepSeek-V4 speculative decoding is disabled until heterogeneous "
                "cache fork and rollback are implemented"
            )

    @classmethod
    def _normalize_deepseek_v4_hf_config(cls, model_config) -> None:
        """Re-run ``DeepseekV4Config.__init__``'s derivations on a loaded config.

        vLLM's ``get_config`` rebuilds the config in a way that skips the
        normalization the transformers class does in ``__init__``. An official
        checkpoint ships ``compress_ratios``, ``rope_theta``/``compress_rope_theta``
        and ``rope_scaling``; the model needs the derived ``layer_types``,
        ``mlp_layer_types`` and the ``main``/``compress`` split of
        ``rope_parameters``. Without this the config looks superficially fine and
        then fails deep in the model -- e.g. the rotary embedding has no
        ``main_inv_freq`` because ``rope_parameters`` was still the flat
        ``rope_scaling`` dict.

        Round-tripping through the config class is idempotent: a config that
        already carries the derived fields re-derives the same values.
        """
        hf_config = getattr(model_config, "hf_config", None)
        if getattr(hf_config, "model_type", None) != "deepseek_v4":
            return
        from transformers import DeepseekV4Config

        try:
            normalized = DeepseekV4Config(**hf_config.to_dict())
        except Exception as error:  # pragma: no cover - config shape drift
            logger.warning(
                "Could not normalize the DeepSeek-V4 config (%s); using it as "
                "loaded. Derived fields may be missing.",
                error,
            )
            return
        model_config.hf_config = normalized
        text_config = getattr(model_config, "hf_text_config", None)
        if text_config is hf_config:
            model_config.hf_text_config = normalized

    @classmethod
    def _configure_deepseek_v4_dense_csa_bound(cls, model_config) -> None:
        """Install the dense-CSA admission ceiling, if it is still wanted.

        It normally is not. The ceiling existed because this plugin attended
        densely over every compressed entry, which is exact only while the
        eligible set fits inside ``index_topk`` -- past that the logits were
        quietly wrong, so requests that could cross the bound were refused. The
        lightning indexer removes the premise: selection now happens, at any
        length.

        ``VLLM_NEURON_DEEPSEEK_V4_DENSE_CSA_BOUND=1`` puts the ceiling back. It
        does not change the model -- the indexer still runs -- it just refuses
        requests that could leave the range where the indexer and dense
        attention provably agree. That makes it a bisection tool: if long
        outputs look wrong, clamping to the regime the equivalence tests cover
        says whether selection is implicated without rebuilding anything.
        """
        hf_config = getattr(model_config, "hf_config", None)
        if getattr(hf_config, "model_type", None) != "deepseek_v4":
            cls._deepseek_dense_csa_bound = None
            return
        if os.environ.get("VLLM_NEURON_DEEPSEEK_V4_DENSE_CSA_BOUND") != "1":
            cls._deepseek_dense_csa_bound = None
            return
        from vllm_neuron.model.deepseek_v4.config import normalize_layer_specs
        from vllm_neuron.model.deepseek_v4.dense_csa import (
            CountingMode,
            geometry_from_config,
            model_bound,
        )

        # Resolve per-layer structure through the normalizer rather than reading
        # ``hf_config.layer_types`` directly: official checkpoints carry only
        # ``compress_ratios``, and vLLM's config loader does not derive the
        # ``layer_types`` spelling from it.
        layer_type_names = {
            0: "sliding_attention",
            4: "compressed_sparse_attention",
            128: "heavily_compressed_attention",
        }
        geometries = {
            spec.index: geometry_from_config(
                hf_config,
                layer_type_names.get(
                    spec.compress_ratio, f"ratio_{spec.compress_ratio}"
                ),
            )
            for spec in normalize_layer_specs(hf_config)
        }
        cls._deepseek_dense_csa_bound = model_bound(
            geometries, hf_config.index_topk, mode=CountingMode.COMPLETE
        )

    @classmethod
    def _validate_quantization_config(cls, vllm_config) -> None:
        """Validate quantization config. Only KV cache quantization
        (q_scale/k_scale/v_scale) is supported for compressed-tensors, except on
        Neuron CPU-dequant paths (e.g. quantization="mxfp8") where the device
        never sees on-device weight/activation quant."""
        neuron_config = vllm_config.additional_config.get("neuron_config", {})
        if neuron_config.get("quantization") in cls._cpu_dequant_quantizations:
            return
        model_config = vllm_config.model_config
        quant_cfg = getattr(model_config.hf_config, "quantization_config", None)
        if not quant_cfg or quant_cfg.get("quant_method") != "compressed-tensors":
            return
        for group_name, group in quant_cfg.get("config_groups", {}).items():
            if group.get("weights"):
                raise ValueError(
                    f"Neuron only supports compressed-tensors for KV cache "
                    f"quantization (q_scale/k_scale/v_scale). Weight quantization "
                    f"in config_groups['{group_name}'] is not supported."
                )
            if group.get("output_activations"):
                raise ValueError(
                    f"Neuron only supports compressed-tensors for KV cache "
                    f"quantization (q_scale/k_scale/v_scale). Output activation "
                    f"quantization in config_groups['{group_name}'] is not "
                    f"supported."
                )
            targets = group.get("targets", [])
            if group.get("input_activations") and not any(
                "Attention" in t for t in targets
            ):
                raise ValueError(
                    f"Neuron only supports compressed-tensors for KV cache "
                    f"quantization (q_scale/k_scale/v_scale). Input activation "
                    f"quantization on non-attention targets in "
                    f"config_groups['{group_name}'] is not supported."
                )

    @staticmethod
    def _has_neuron_component_dp(vllm_config) -> bool:
        """Check if any Neuron component DP size > 1 in additional_config."""
        neuron_config = vllm_config.additional_config.get("neuron_config", {})
        return (
            neuron_config.get("attention_dp_size", 1) > 1
            or neuron_config.get("embedding_dp_size", 1) > 1
            or neuron_config.get("mlp_dp_size", 1) > 1
            or neuron_config.get("lm_head_dp_size", 1) > 1
        )

    @classmethod
    def _maybe_enable_moe_for_component_dp(cls, vllm_config) -> None:
        """Mark model as MoE when component DP needs cross-DP process groups.

        vLLM's run_engine_core only keeps data_parallel_size > 1 for MoE models.
        Component DP creates cross-DP process groups that require all DP workers
        in the same torch distributed world. Setting num_experts=1 causes
        run_engine_core to take the DPEngineCoreProc path.
        """
        if (
            vllm_config.parallel_config.data_parallel_size > 1
            and not vllm_config.model_config.is_moe
            and cls._has_neuron_component_dp(vllm_config)
        ):
            vllm_config.model_config.model_arch_config.num_experts = 1
            logger.info(
                "Component DP enabled — setting num_experts=1 to preserve "
                "data_parallel_size for cross-DP process groups"
            )

    @classmethod
    def _validate_component_dp_config(cls, vllm_config) -> None:
        """Validate component DP (attention/embedding/mlp/lm_head DP) constraints.

        Component DP is decode-only and requires disaggregated inference (DI)
        with data_parallel_size > 1. Single-node non-DI serving is not supported.
        """
        neuron_config = vllm_config.additional_config.get("neuron_config", {})
        dp_configs = {
            "attention_dp_size": neuron_config.get("attention_dp_size", 1),
            "embedding_dp_size": neuron_config.get("embedding_dp_size", 1),
            "mlp_dp_size": neuron_config.get("mlp_dp_size", 1),
            "lm_head_dp_size": neuron_config.get("lm_head_dp_size", 1),
        }
        active = {k: v for k, v in dp_configs.items() if v > 1}
        if not active:
            return

        kv_config = vllm_config.kv_transfer_config
        if kv_config is None:
            raise ValueError(
                f"Component DP ({active}) requires disaggregated inference "
                f"(--kv-transfer-config). Single-node serving without DI is "
                f"not supported with component DP."
            )

        kv_role = kv_config.kv_role
        if kv_role not in ("kv_consumer", "kv_both"):
            raise ValueError(
                f"Component DP ({active}) is only supported on the decode "
                f"server (kv_role='kv_consumer' or 'kv_both'), got "
                f"kv_role='{kv_role}'. The prefill server should not set "
                f"component DP sizes > 1."
            )

        if vllm_config.parallel_config.data_parallel_size < 2:
            raise ValueError(
                f"Component DP ({active}) requires --data-parallel-size >= 2. "
                f"Component DP shards modules across DP replicas and needs "
                f"multiple DP ranks to function."
            )

    @classmethod
    def _validate_pipeline_parallel_config(cls, vllm_config: "VllmConfig") -> None:
        """Validate and finalize the configuration for pipeline parallelism.

        The first pipeline release deliberately supports one shape: GPT-OSS in
        BF16, tensor-parallel within each stage, one scheduled batch traversing
        the stages at a time. Everything else that would interact with a stage
        boundary -- expert parallelism, the component-DP columns, context
        parallelism, speculative decoding, the disaggregation connectors -- is
        rejected here with the flag that has to change, rather than being left
        to fail somewhere inside a stage's forward pass.

        No-op when ``pipeline_parallel_size == 1``, which is why PP=1 serving
        is byte-for-byte unaffected by any of this.
        """
        parallel_config = vllm_config.parallel_config
        pp_size = parallel_config.pipeline_parallel_size
        if pp_size <= 1:
            return

        model_config = vllm_config.model_config
        neuron_config = vllm_config.additional_config.get("neuron_config", {}) or {}

        def _reject(what: str, fix: str) -> None:
            raise ValueError(
                f"pipeline_parallel_size={pp_size} does not support {what}. {fix}"
            )

        # ── Model family and precision ───────────────────────────────────
        # Each family is admitted only once it has a stage-partitioned
        # implementation -- a ``layers`` ModuleDict keyed by global layer ID,
        # embedding/final-norm/LM-head ownership, a ``hidden_states_in``
        # forward, and a stage-filtered KV spec. Relaxing this list without
        # that machinery does not produce a pipeline; it produces every stage
        # building the whole model and the last one answering.
        architecture = getattr(model_config, "architecture", None)
        supported = _PIPELINE_SUPPORTED_ARCHITECTURES
        if architecture not in supported:
            _reject(
                f"model architecture {architecture!r}",
                "Pipeline parallelism supports "
                f"{', '.join(sorted(supported))}. Other model families are "
                "not yet partitioned across stages.",
            )
        # Precision is per family, because what is partitioned differs. GPT-OSS
        # has a stage-partitioned BF16 path only -- its factory picks MXFP4 by
        # default on trn3, and MXFP4 has no such path, so the choice must be
        # explicit rather than silently selected. The Qwen3.5 family's FP8 path
        # is the same modules as its BF16 one with quantized projections
        # swapped in, so both are partitioned by construction.
        quantization = neuron_config.get("quantization")
        allowed = supported[architecture]
        if quantization not in allowed:
            _reject(
                f"quantization={quantization!r} for {architecture}",
                "Pass one of "
                f"{', '.join(repr(q) for q in sorted(allowed, key=str))} as "
                '"quantization" in --additional-config neuron_config.',
            )

        # ── Parallelism dimensions that must stay collapsed ──────────────
        if (
            parallel_config.enable_expert_parallel
            or neuron_config.get("ep_degree", 1) != 1
        ):
            _reject(
                "expert parallelism",
                "Each stage keeps every expert belonging to its own layers, "
                "tensor-sharded. Drop --enable-expert-parallel and leave "
                "ep_degree at 1.",
            )
        if parallel_config.data_parallel_size > 1:
            _reject(
                f"data_parallel_size={parallel_config.data_parallel_size}",
                "Run one pipeline per engine: set --data-parallel-size 1.",
            )
        for field in (
            "attention_dp_size",
            "embedding_dp_size",
            "lm_head_dp_size",
            "mlp_dp_size",
        ):
            value = neuron_config.get(field, 1)
            if value != 1:
                _reject(
                    f"{field}={value}",
                    f"Component data parallelism is not supported across "
                    f"pipeline stages. Leave {field} at 1.",
                )
        ods_config = neuron_config.get("on_device_sampling_config") or {}
        sampling_dp = int(ods_config.get("sampling_dp_degree", 1)) if ods_config else 1
        if sampling_dp != 1:
            _reject(
                f"sampling_dp_degree={sampling_dp}",
                "Only the final stage samples. Leave sampling_dp_degree at 1.",
            )
        if parallel_config.decode_context_parallel_size > 1:
            _reject(
                "decode context parallelism",
                "Set --decode-context-parallel-size 1.",
            )
        if getattr(parallel_config, "prefill_context_parallel_size", 1) > 1:
            _reject(
                "prefill context parallelism",
                "Set --prefill-context-parallel-size 1.",
            )

        # ── Features whose control flow spans the stage boundary ─────────
        if vllm_config.speculative_config is not None:
            _reject(
                "speculative decoding",
                "The drafter runs against the full model, which no single "
                "stage holds. Remove --speculative-config.",
            )
        if vllm_config.kv_transfer_config is not None:
            _reject(
                "a disaggregated KV connector",
                "Cross-host pipeline traffic is TCP only; NIXL/libfabric "
                "transfer paths are not initialized. Remove "
                "--kv-transfer-config.",
            )
        if getattr(vllm_config, "ec_transfer_config", None) is not None:
            _reject(
                "a disaggregated encoder connector",
                "Remove --ec-transfer-config.",
            )

        # ── Async scheduling ─────────────────────────────────────────────
        # Under PP, the earlier stages learn each step's sampled tokens from
        # the *scheduler*: upstream populates SchedulerOutput.new_token_ids for
        # cached requests only when PP>1 and async scheduling is off
        # (vllm/v1/core/sched/scheduler.py). With async scheduling on, that
        # feedback never arrives and the earlier stages would build their next
        # decode input from stale token IDs. vLLM resolves the async default to
        # True before this hook runs, so an explicit request has to be
        # recovered from argv -- the same technique
        # apply_config_platform_defaults uses for --optimization-level.
        scheduler_config = vllm_config.scheduler_config
        explicit_async = any(
            arg == "--async-scheduling" or arg.startswith("--async-scheduling=")
            for arg in sys.argv
        )
        if explicit_async:
            _reject(
                "asynchronous scheduling",
                "Earlier stages depend on the scheduler feeding back each "
                "step's sampled tokens, which upstream only does under "
                "synchronous scheduling. Pass --no-async-scheduling.",
            )
        if scheduler_config.async_scheduling:
            logger.info(
                "Pipeline parallelism (PP=%d): disabling asynchronous "
                "scheduling so the scheduler feeds sampled tokens back to the "
                "earlier stages.",
                pp_size,
            )
            scheduler_config.async_scheduling = False

        # ── Placement ────────────────────────────────────────────────────
        tp_size = parallel_config.tensor_parallel_size
        world_size = parallel_config.world_size
        if world_size != tp_size * pp_size:
            _reject(
                f"world_size={world_size} with TP={tp_size}, PP={pp_size}",
                "Workers must be homogeneous: every stage runs the same "
                "tensor-parallel degree, so world_size must equal TP * PP.",
            )
        local_world_size = parallel_config.local_world_size
        if local_world_size % tp_size != 0:
            _reject(
                f"a placement with {local_world_size} ranks per host and "
                f"TP={tp_size}",
                "A tensor-parallel group must not cross a host boundary -- its "
                "collectives run on Neuron device links, which do not span "
                "hosts. Choose a placement where the per-host rank count is a "
                "multiple of the tensor-parallel degree.",
            )

        # ── Layer partition ──────────────────────────────────────────────
        # Resolve the partition now so a bad pipeline_layer_counts fails at
        # startup with the model's real layer count in the message, rather than
        # at model construction inside a worker subprocess.
        from vllm_neuron.parallel.pipeline import partition_layers

        num_layers = _decoder_layer_count(model_config.hf_config)
        if num_layers is None:
            raise ValueError(
                "pipeline parallelism needs the model's decoder-layer count, "
                "but neither hf_config nor hf_config.text_config has "
                "num_hidden_layers."
            )
        counts = partition_layers(
            num_layers, pp_size, neuron_config.get("pipeline_layer_counts")
        )
        logger.info(
            "Pipeline parallelism: %d stages over %d decoder layers, "
            "partition %s, TP=%d per stage.",
            pp_size,
            num_layers,
            counts,
            tp_size,
        )

    @classmethod
    def _validate_dcp_config(cls, vllm_config) -> None:
        """Validate all constraints for decode_context_parallel_size > 1."""
        dcp_size = vllm_config.parallel_config.decode_context_parallel_size
        if dcp_size <= 1:
            return

        tp_size = vllm_config.parallel_config.tensor_parallel_size
        num_kv_heads = vllm_config.model_config.get_total_num_kv_heads()
        num_q_heads = vllm_config.model_config.hf_config.num_attention_heads

        block_size = vllm_config.cache_config.block_size
        long_prefill_token_threshold = (
            vllm_config.scheduler_config.long_prefill_token_threshold
        )
        ownership_stride = dcp_size * block_size
        if (
            long_prefill_token_threshold > 0
            and long_prefill_token_threshold % ownership_stride != 0
        ):
            raise ValueError(
                "DCP requires long_prefill_token_threshold to be divisible by "
                "decode_context_parallel_size * block_size "
                f"({dcp_size} * {block_size} = {ownership_stride}); got "
                f"{long_prefill_token_threshold}."
            )

        # DI is optional: prefill and decode share one layout/semantics, so DCP
        # runs single-node. If a connector IS set (P/D split) it must be Nixl.
        kv_config = vllm_config.kv_transfer_config
        if kv_config is not None and kv_config.kv_connector != "NeuronNixlConnector":
            raise ValueError(
                "DCP requires kv_connector='NeuronNixlConnector'. "
                'Set "kv_connector": "NeuronNixlConnector" in --kv-transfer-config'
            )

        # Each KV head must be replicated across a complete DCP group, and its
        # GQA query-head group must split evenly across those ranks.
        if tp_size < dcp_size * num_kv_heads:
            raise ValueError(
                "DCP requires tensor_parallel_size >= "
                "decode_context_parallel_size * num_kv_heads "
                f"(tp={tp_size}, dcp={dcp_size}, num_kv_heads={num_kv_heads}; "
                f"need tp >= {dcp_size * num_kv_heads}). KV must be replicated "
                "across the DCP group so each group member shares a KV head."
            )

        gqa_ratio = num_q_heads // num_kv_heads
        if gqa_ratio % dcp_size != 0:
            raise ValueError(
                "DCP requires (num_q_heads // num_kv_heads) % dcp == 0 "
                f"(gqa_ratio={gqa_ratio}, dcp={dcp_size})."
            )

        # DCP groups cannot cover every TP rank unless the sizes divide evenly.
        if tp_size % dcp_size != 0:
            raise ValueError(
                f"DCP requires tp % decode_context_parallel_size == 0 so the replica "
                f"mesh covers every rank (tp={tp_size}, dcp={dcp_size})"
            )

        if tp_size > num_q_heads:
            logger.warning(
                "tensor_parallel_size (%d) > num_attention_heads (%d). "
                "Multiple ranks will share the same Q heads, wasting attention "
                "computation FLOPs. This may still be useful to shard the KV "
                "sequence across more DCP ranks for long-context workloads.",
                tp_size,
                num_q_heads,
            )

    @classmethod
    def is_pin_memory_available(cls) -> bool:
        return False

    @classmethod
    def manual_seed_all(cls, seed: int) -> None:
        import torch

        torch.manual_seed(seed)

    @classmethod
    def get_device_communicator_cls(cls) -> str:
        return "vllm_neuron.parallel.neuron_communicator.NeuronDeviceCommunicator"

    @classmethod
    def get_attn_backend_cls(
        cls,
        selected_backend: AttentionBackendEnum,
        attn_selector_config: "AttentionSelectorConfig",
        num_heads: int | None = None,
    ) -> str:
        logger.info("Using NEURON custom attention backend.")
        return "vllm_neuron.vllm.attention.attn.NeuronAttentionBackend"

    @classmethod
    def get_nixl_supported_devices(cls) -> dict[str, tuple[str, ...]]:
        """
        Returns a mapping from device_type to a tuple of supported
        kv_buffer_device for nixl.
        """
        # "cuda" here means device. Neuron DI uses device-to-device
        # direct transfer.
        return {NeuronPlatform.device_type: {"cuda"}}

    @classmethod
    def support_hybrid_kv_cache(cls) -> bool:
        """
        Whether the platform supports hybrid KV cache with multiple cache groups.

        When True, models with mixed attention types (e.g., full attention and
        sliding window attention) will use separate KV cache groups, enabling
        memory optimization by freeing blocks outside the sliding window.

        Returns:
            True to enable hybrid KV cache support on Neuron.
        """
        return True

    @classmethod
    def device_count(cls) -> int:
        """
        Gets the visible device count. This returns the configured device count
        if set, otherwise falls back to the number of visible devices returned
        by the torch runtime.
        """
        if cls._device_count != -1:
            return cls._device_count

        import torch_neuronx

        nc_count = torch_neuronx.device_count()
        if nc_count <= 0:
            raise RuntimeError(
                "TorchNeuron Native found no visible Neuron devices; cannot "
                "determine the available device count"
            )
        return nc_count

    @classmethod
    def set_device(cls, device: torch.device) -> None:
        pass

    @classmethod
    def set_device_count(cls, device_count: int) -> None:
        """
        Sets the visible device count.

        In the new vLLM Neuron backend, each worker thread has a single visible device,
        so the torch runtime can only see one device. This is a problem because
        vLLM expects that the device count returns the number of devices visible
        to a node, such as when initializing MultiprocExecutor for a multi-node
        server. To fix that issue, each worker thread sets the device count to
        the number of visible devices on the local node.
        """
        cls._device_count = device_count

    @classmethod
    def _auto_set_neuron_connector_module_path(cls, vllm_config) -> None:
        """Auto-inject kv_connector_module_path for NeuronNixlConnector.

        The factory needs module_path to locate the class in worker subprocesses.
        We set it here so users only need to specify kv_connector name.
        """
        kv_config = vllm_config.kv_transfer_config
        if kv_config is None:
            return
        if (
            kv_config.kv_connector == "NeuronNixlConnector"
            and not kv_config.kv_connector_module_path
        ):
            kv_config.kv_connector_module_path = (
                "vllm_neuron.vllm.kv_connector.neuron_nixl_connector"
            )
        if (
            kv_config.kv_connector == "NeuronDecodeBenchConnector"
            and not kv_config.kv_connector_module_path
        ):
            kv_config.kv_connector_module_path = (
                "vllm_neuron.vllm.kv_connector.neuron_decode_bench_connector"
            )

    @classmethod
    def _auto_set_neuron_ec_connector_module_path(cls, vllm_config) -> None:
        """Auto-inject ec_connector_module_path for NeuronNixlECConnector.

        The EC connector factory imports the class by module path in worker
        subprocesses (it is not in the built-in registry), so we set it here when
        the user selects the connector by name. No-op when no EC transfer is
        configured (the default monolith path).
        """
        ec_config = getattr(vllm_config, "ec_transfer_config", None)
        if ec_config is None:
            return
        if (
            ec_config.ec_connector == "NeuronNixlECConnector"
            and not ec_config.ec_connector_module_path
        ):
            ec_config.ec_connector_module_path = (
                "vllm_neuron.vllm.ec_connector.neuron_nixl_ec_connector"
            )

    @classmethod
    def _patch_termination_timeouts(cls) -> None:
        """Patch vLLM process termination to use a configurable timeout.

        Upstream vLLM has two hardcoded SIGTERM-to-SIGKILL timeout paths:

        1. ``v1/utils.py:shutdown()`` (5 s) — Main process kills the
           EngineCore process tree via ``kill_process_tree()``.
        2. ``MultiprocExecutor._ensure_worker_termination()`` (4 s) —
           EngineCore kills individual worker processes.

        When Neuron profiling is enabled (``NEURON_RT_INSPECT_ENABLE=1``),
        the runtime needs extra time after SIGTERM to flush profiling data
        to disk.  This method monkey-patches both paths so the timeout is
        controlled by ``VLLM_NEURON_WORKER_TERMINATION_TIMEOUT`` (default
        5 s, matching upstream).

        For path (1), ``v1/engine/utils.py`` does
        ``from vllm.v1.utils import shutdown`` which creates a module-level
        binding later captured by ``weakref.finalize``.  We must replace
        the name in **both** modules so the finalizer gets our version.
        """
        if cls._termination_timeout_patched:
            return
        cls._termination_timeout_patched = True

        timeout = envs.VLLM_NEURON_WORKER_TERMINATION_TIMEOUT

        if timeout == 5 and os.getenv("NEURON_RT_INSPECT_ENABLE") == "1":
            logger.warning(
                "Neuron profiling is enabled but VLLM_NEURON_WORKER_TERMINATION_TIMEOUT "
                "is at default (5s). Profile data may be incomplete. "
                "Consider setting VLLM_NEURON_WORKER_TERMINATION_TIMEOUT=60."
            )
            return

        if timeout == 5:
            return

        logger.info(
            "Patching vLLM termination timeouts to %ss (pid=%s)", timeout, os.getpid()
        )
        cls._patch_shutdown(timeout)
        cls._patch_ensure_worker_termination(timeout)

    @classmethod
    def _patch_shutdown(cls, neuron_timeout: int) -> None:
        """Patch ``v1.utils.shutdown`` (5 s → *timeout*)."""
        import vllm.v1.engine.utils as engine_utils
        import vllm.v1.utils as v1_utils
        from vllm.utils.system_utils import kill_process_tree

        def _shutdown(procs: list[BaseProcess], timeout: float | None = None) -> None:
            logger.info(
                "patched shutdown: pid=%s, timeout=%ss, %s proc(s)",
                os.getpid(),
                timeout,
                len(procs),
            )
            for proc in procs:
                if proc.is_alive():
                    proc.terminate()
            timeout = max(neuron_timeout, timeout) if timeout else neuron_timeout
            deadline = _time.monotonic() + timeout
            for proc in procs:
                remaining = deadline - _time.monotonic()
                if remaining <= 0:
                    break
                if proc.is_alive():
                    proc.join(remaining)

            for proc in procs:
                if proc.is_alive() and (pid := proc.pid) is not None:
                    logger.warning(
                        "%s (pid=%s) still alive after %ss — sending SIGKILL",
                        proc.name,
                        pid,
                        timeout,
                    )
                    kill_process_tree(pid)

        v1_utils.shutdown = _shutdown
        engine_utils.shutdown = _shutdown

    @classmethod
    def _patch_ensure_worker_termination(cls, timeout: int) -> None:
        """Patch ``MultiprocExecutor._ensure_worker_termination`` (4 s → *timeout*)."""
        from vllm.v1.executor.multiproc_executor import MultiprocExecutor

        @staticmethod  # type: ignore[misc]
        def _ensure_worker_termination(worker_procs: list[BaseProcess]) -> None:
            active = [p for p in worker_procs if p.is_alive()]
            logger.info(
                "patched _ensure_worker_termination: pid=%s, timeout=%ss, %s worker(s)",
                os.getpid(),
                timeout,
                len(active),
            )
            for p in active:
                p.terminate()

            deadline = _time.monotonic() + timeout
            for p in active:
                remaining = deadline - _time.monotonic()
                if remaining <= 0:
                    break
                if p.is_alive():
                    p.join(remaining)

            still_alive = [p for p in active if p.is_alive()]
            if still_alive:
                for p in still_alive:
                    logger.warning(
                        "Worker %s (pid=%s) still alive after %ss — sending SIGKILL",
                        p.name,
                        p.pid,
                        timeout,
                    )
                    p.kill()

        MultiprocExecutor._ensure_worker_termination = _ensure_worker_termination

    @classmethod
    def device_id_to_physical_device_id(cls, device_id: int):
        """Map logical device ID to physical Neuron core ID."""
        if cls.device_control_env_var in os.environ:
            # Parse NEURON_VISIBLE_DEVICES range (e.g., "0-7")
            core_range = os.environ[cls.device_control_env_var]
            if "-" in core_range:
                start, end = map(int, core_range.split("-"))
                available_cores = list(range(start, end + 1))
            else:
                # Single core or comma-separated list
                available_cores = [int(c.strip()) for c in core_range.split(",")]
            logger.debug(
                "device id: %s, physical device id: %s",
                device_id,
                available_cores[device_id],
            )
            return available_cores[device_id]
        return device_id
