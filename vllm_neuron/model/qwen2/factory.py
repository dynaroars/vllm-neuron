# SPDX-License-Identifier: Apache-2.0
"""Factory for Qwen2 model selection based on platform and configuration.

Official Qwen2.5 checkpoints -- base, Instruct, Coder and Math -- all declare
``Qwen2ForCausalLM``, so this one entry point covers the family. There is no
separate ``Qwen2_5ForCausalLM`` architecture to register.
"""

import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

from .config import Qwen2Config


class Qwen2ForCausalLM(nn.Module):
    """Factory that validates config and selects the Qwen2 implementation.

    Extends nn.Module to satisfy vLLM's ModelRegistry requirements.
    """

    def __init__(
        self, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        super().__init__()
        self._model = self._select_implementation(hf_config, neuron_config)

    def forward(self, *args, **kwargs):
        return self._model(*args, **kwargs)

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        cls._validate_config(hf_config, neuron_config)

        from .model import Qwen2ForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        """Reject unsupported configurations before anything is compiled.

        The model constructor validates again (and additionally checks the TP
        layout, which needs a live TP group). Doing it here as well means a
        user driving the factory directly -- or a config that fails on a
        feature rather than on sharding -- gets the error immediately rather
        than after the model tree is built.
        """
        Qwen2Config.from_configs(hf_config, neuron_config).validate_features()
