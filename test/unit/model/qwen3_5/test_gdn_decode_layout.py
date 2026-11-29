# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.model.qwen3_5.gated_deltanet import _OutputTiledLinear
from vllm_neuron.model.qwen3_5.model import Qwen3_5TextForCausalLM, linear_layer_name
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    get_weight_loader,
    set_weight_loader,
)


@pytest.mark.parametrize("width", [128, 256, 512])
def test_tile_loader_preserves_rank_and_contraction(width):
    generator = torch.Generator().manual_seed(2026)
    linear = nn.Linear(128, 1024, bias=False, dtype=torch.bfloat16)
    matrix = torch.randn(2048, 128, generator=generator).bfloat16()

    def load_rank(slices, rank):
        return slices[0][rank * 1024 : (rank + 1) * 1024]

    set_weight_loader(linear.weight, SafetensorsWeightLoader(transform=load_rank))
    packed = _OutputTiledLinear(linear, width)
    assert torch.equal(packed.weight.transpose(1, 2).reshape_as(linear.weight), linear.weight)
    loader = get_weight_loader(packed.weight)
    for rank in (0, 1):
        weight = loader.load([matrix], rank)
        reference = load_rank([matrix], rank)
        assert weight.is_contiguous()
        assert torch.equal(weight.transpose(1, 2).reshape_as(reference), reference)
        with torch.no_grad():
            packed.weight.copy_(weight)
        for batch, tokens in [(1, 1), (2, 1), (8, 1), (1, 7)]:
            hidden = torch.randn(batch, tokens, 128, generator=generator).bfloat16()
            torch.testing.assert_close(packed(hidden), F.linear(hidden, reference), rtol=0, atol=0)
    assert NeuronConfig.from_dict({"qwen_gdn_output_tile_size": width}).qwen_gdn_output_tile_size == width


def test_gdn_decode_options_require_supported_values():
    config = NeuronConfig.from_dict({})
    assert config.qwen_gdn_output_tile_size == 0
    assert config.qwen_gdn_direct_pages is False
    for value in (True, 64, -1, 256.0):
        with pytest.raises(ValueError, match="qwen_gdn_output_tile_size"):
            NeuronConfig.from_dict({"qwen_gdn_output_tile_size": value})
    with pytest.raises(TypeError, match="qwen_gdn_direct_pages"):
        NeuronConfig.from_dict({"qwen_gdn_direct_pages": 1})


def test_direct_writer_binds_the_padded_fp32_page():
    rows = 3
    page = torch.zeros(rows, 204800, dtype=torch.float32)
    conv = page[:, :7680].reshape(rows, 2560, 3)
    state = page[:, 7680:204288].reshape(rows, 12, 128, 128)
    gdn = SimpleNamespace(world_size=4, conv_state_cache=conv, recurrent_state_cache=state, backing=None)
    layer = SimpleNamespace(is_linear=True, linear_attn=gdn)
    model = SimpleNamespace(model=SimpleNamespace(owned_layers=lambda: [(0, layer)]))
    pages = {linear_layer_name(0): page}
    Qwen3_5TextForCausalLM.bind_decode_state_pages(model, pages)
    assert gdn.backing is page

    gdn.backing = None
    gdn.recurrent_state_cache = state.clone()
    Qwen3_5TextForCausalLM.bind_decode_state_pages(model, pages)
    assert gdn.backing is None
