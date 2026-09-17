# SPDX-License-Identifier: Apache-2.0
"""
Qwen2 / Qwen2.5 Config
======================

<-- MODEL-SPECIFIC: All fields in this config are Qwen2-specific.
Qwen2.5-7B-Instruct: 28 layers, 28 Q heads / 4 KV heads, head_dim=128,
hidden=3584, intermediate=18944, vocab=152064, untied embeddings.

Key differences from Qwen3 (this repo's template):
  - Q/K/V projections carry biases (unconditional in the architecture)
  - No per-head Q/K RMSNorm
  - ``head_dim`` is not a checkpoint field; it is hidden_size // num_heads
  - ``tie_word_embeddings`` is True for the small checkpoints (0.5B, 1.5B, 3B)
  - ``sliding_window`` is populated but inactive (``use_sliding_window=False``)

The dataclass accepts both the legacy checkpoint spelling shipped in the
Qwen2.5 ``config.json`` files (``rope_theta``, ``torch_dtype``) and the
normalized Transformers 5 spelling (``rope_parameters``, ``dtype``).
"""

import json
from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

#: ``rope_type`` values that mean "plain RoPE, no scaling applied".
_UNSCALED_ROPE_TYPES = (None, "default", "original")

#: Quantization settings this implementation accepts. BF16 only for now.
_SUPPORTED_QUANTIZATION = (None, "bf16")


@dataclass
class Qwen2Config:
    # <-- MODEL-SPECIFIC: Qwen2.5-7B-Instruct architecture parameters
    vocab_size: int = 152064
    hidden_size: int = 3584
    intermediate_size: int = 18944
    num_hidden_layers: int = 28
    num_attention_heads: int = 28
    num_key_value_heads: int = 4
    head_dim: int | None = None
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    rope_scaling: dict | None = None
    tie_word_embeddings: bool = False
    # Qwen2.5 ships a populated ``sliding_window`` with ``use_sliding_window``
    # off. Only the flag decides whether SWA is actually applied, so the two
    # must be tracked separately -- see ``validate_features``.
    use_sliding_window: bool = False
    sliding_window: int | None = None
    max_window_layers: int | None = None
    torch_dtype: torch.dtype = torch.bfloat16

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        # <-- MODEL-SPECIFIC: Qwen2 has no head_dim field; derive it.
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads

    # ── Construction ──────────────────────────────────────────────────────

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig = None
    ):
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
            if hasattr(hf_config, "torch_dtype") and hf_config.torch_dtype is not None:
                config_dict["torch_dtype"] = hf_config.torch_dtype
        else:
            config_dict = dict(hf_config)

        config_dict = _normalize(config_dict)

        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {k: v for k, v in config_dict.items() if k in field_names}

        if "torch_dtype" in filtered_dict and isinstance(
            filtered_dict["torch_dtype"], str
        ):
            filtered_dict["torch_dtype"] = getattr(torch, filtered_dict["torch_dtype"])

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)

    # ── Validation ────────────────────────────────────────────────────────

    def validate_features(self) -> None:
        """Reject configurations this implementation cannot serve correctly.

        Everything here is checked before compilation so a user gets a clear
        message instead of a wrong-numbers server or a cryptic kernel failure
        forty minutes into a cold compile.
        """
        quantization = self.neuron_config.quantization if self.neuron_config else None
        if quantization not in _SUPPORTED_QUANTIZATION:
            raise ValueError(
                f"quantization={quantization!r} is not supported for Qwen2. "
                "Only BF16 (quantization=None or 'bf16') is implemented."
            )

        # A populated sliding_window with the flag off is the shipped Qwen2.5
        # configuration and must load; only an *active* window is rejected.
        if self.use_sliding_window:
            raise ValueError(
                "use_sliding_window=True is not supported for Qwen2. This "
                "implementation serves full causal attention only. The stock "
                "Qwen2.5 checkpoints ship use_sliding_window=False (with a "
                f"populated sliding_window={self.sliding_window}), which is "
                "supported."
            )

        rope_type = (self.rope_scaling or {}).get("rope_type") or (
            self.rope_scaling or {}
        ).get("type")
        if self.rope_scaling and rope_type not in _UNSCALED_ROPE_TYPES:
            raise ValueError(
                f"rope_scaling={self.rope_scaling!r} is not supported for Qwen2. "
                "Only unscaled RoPE is implemented; YaRN and other scaled "
                "variants are deferred."
            )

        if self.num_attention_heads * self.head_dim != self.hidden_size:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) * head_dim "
                f"({self.head_dim}) != hidden_size ({self.hidden_size}). Qwen2 "
                "attention assumes the query projection spans the hidden size."
            )

        if self.num_key_value_heads > self.num_attention_heads:
            raise ValueError(
                f"num_key_value_heads ({self.num_key_value_heads}) exceeds "
                f"num_attention_heads ({self.num_attention_heads})."
            )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be a "
                f"multiple of num_key_value_heads ({self.num_key_value_heads})."
            )

    def validate_parallelism(self, tp_size: int) -> None:
        """Reject TP layouts this implementation cannot shard."""
        if self.num_attention_heads % tp_size != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be "
                f"divisible by tensor_parallel_size ({tp_size})."
            )
        if self.intermediate_size % tp_size != 0:
            raise ValueError(
                f"intermediate_size ({self.intermediate_size}) must be "
                f"divisible by tensor_parallel_size ({tp_size})."
            )
        # The column-parallel LM head shards the vocabulary without padding,
        # and a tied LM head must land on exactly the embedding's shard.
        if self.vocab_size % tp_size != 0:
            raise ValueError(
                f"vocab_size ({self.vocab_size}) must be divisible by "
                f"tensor_parallel_size ({tp_size})."
            )

        # Measured defect, 2026-09-13: Qwen2.5-7B-Instruct at TP=2 -- 4 KV heads
        # sharded onto 2 ranks, so each rank holds two -- diverges badly from
        # HuggingFace in decode. Three-way logit validation gave a cross-prompt
        # sigma ratio of 7.70 (>= 1.0 fails) with every per-prompt threshold
        # failing, while the same checkpoint at TP=4 (one KV head per rank) sat
        # at 1.04 and Qwen2.5-0.5B at TP=1 passed at 0.89.
        #
        # The signature is specific: generation token 0 -- the one prefill
        # produces -- is clean in every prompt, and the error appears from token
        # 1 on, i.e. in decode steps reading a cache that prefill wrote. The
        # decoder layer's own arithmetic at this geometry is *not* the cause:
        # test_qwen2_tp_equivalence.py reproduces the exact sharding on CPU,
        # including prefill-then-decode continuity across ranks, and matches
        # TP=1. So the fault is device-specific and not yet root-caused.
        #
        # Refuse the geometry rather than serve wrong logits. This costs 7B at
        # TP=2 and 14B/32B at TP=2 or 4; TP=1 (no collectives) and TP >= the KV
        # head count (one KV head per rank) are unaffected.
        if tp_size > 1 and tp_size < self.num_key_value_heads:
            raise ValueError(
                f"tensor_parallel_size ({tp_size}) below num_key_value_heads "
                f"({self.num_key_value_heads}) shards the KV heads, leaving "
                f"{self.num_key_value_heads // tp_size} of them on each rank. "
                "That geometry is not supported: it produces wrong decode "
                "output on device (measured on Qwen2.5-7B-Instruct at TP=2; see "
                "docs/model-dev/qwen2.5-support.md). Use tensor_parallel_size=1, "
                f"or >= num_key_value_heads ({self.num_key_value_heads})."
            )

        # The fused decode megakernel (nkilib attention_block_tkg) splits the
        # hidden dimension across an LNC-2 grid and asserts
        # ``H1 % num_shards == 0`` where ``H1 = hidden_size // 128`` and
        # ``num_shards`` is the grid size, 2 -- so hidden_size must be a
        # multiple of 256. num_shards is the LNC split, NOT the TP degree, so
        # raising TP does not help.
        #
        # That kernel is only selected when a rank holds exactly one KV head,
        # which is precisely when tp_size >= num_key_value_heads; below that the
        # decode path takes the PyTorch fallback and the constraint does not
        # apply. Qwen2.5-0.5B (hidden_size 896 = 7 * 128) is the one shipped
        # checkpoint this excludes, and it is why 0.5B runs at TP=1 only.
        if tp_size >= self.num_key_value_heads and (self.hidden_size // 128) % 2 != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be a multiple of 256 to "
                f"run the fused decode kernel, which tensor_parallel_size "
                f"({tp_size}) selects by giving each rank a single KV head "
                f"(num_key_value_heads={self.num_key_value_heads}). "
                f"hidden_size // 128 = {self.hidden_size // 128} is odd, and the "
                "kernel shards that across an LNC-2 grid. Use "
                f"tensor_parallel_size < {self.num_key_value_heads} (the decode "
                "PyTorch fallback has no such constraint)."
            )

        # KV heads are either sharded across ranks or replicated onto them;
        # anything in between would give a rank a fractional head.
        if tp_size >= self.num_key_value_heads:
            if tp_size % self.num_key_value_heads != 0:
                raise ValueError(
                    f"tensor_parallel_size ({tp_size}) must be a multiple of "
                    f"num_key_value_heads ({self.num_key_value_heads}) when it "
                    "meets or exceeds the KV head count (KV replication)."
                )
        elif self.num_key_value_heads % tp_size != 0:
            raise ValueError(
                f"num_key_value_heads ({self.num_key_value_heads}) must be "
                f"divisible by tensor_parallel_size ({tp_size}) when it exceeds "
                "the TP degree (KV sharding)."
            )


def _normalize(config_dict: dict) -> dict:
    """Fold the Transformers 5 spellings back onto the legacy field names.

    Transformers 5 moved ``rope_theta``/``rope_scaling`` into a single
    ``rope_parameters`` dict and renamed ``torch_dtype`` to ``dtype``. Stock
    Qwen2.5 ``config.json`` files still carry the legacy names, so both arrive
    in practice depending on whether the caller hands us a parsed
    ``PretrainedConfig`` or the raw JSON.
    """
    normalized = dict(config_dict)

    rope_parameters = normalized.get("rope_parameters")
    if isinstance(rope_parameters, dict):
        if "rope_theta" not in normalized and "rope_theta" in rope_parameters:
            normalized["rope_theta"] = rope_parameters["rope_theta"]
        if "rope_scaling" not in normalized:
            rope_type = rope_parameters.get("rope_type") or rope_parameters.get("type")
            if rope_type not in _UNSCALED_ROPE_TYPES:
                normalized["rope_scaling"] = rope_parameters

    if normalized.get("torch_dtype") is None and normalized.get("dtype") is not None:
        normalized["torch_dtype"] = normalized["dtype"]

    return normalized
