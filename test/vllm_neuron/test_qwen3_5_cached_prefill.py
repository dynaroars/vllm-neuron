"""Cached prefill must preserve earlier chunks and ignore future/cache padding."""
import pytest
import torch
from vllm_neuron.model.qwen3_5.attention import cached_prefill_attention


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('chunk', [17, 64, 257])
def test_cached_chunks_match_dense_full_attention(dtype, chunk):
    torch.manual_seed(7)
    heads, length, dim = 2, 301, 256
    q, k, v = [torch.randn(heads, length, dim).to(dtype) for _ in range(3)]
    scale = dim**-0.5
    mask = torch.arange(length)[None, :] > torch.arange(length)[:, None]
    scores = (q @ k.transpose(-1, -2)) * scale
    expected = torch.softmax(scores.masked_fill(mask, torch.finfo(dtype).min).float(), -1).to(dtype) @ v
    # Random unallocated/future slots must never affect real query outputs.
    cache_k, cache_v = [torch.randn(heads, 384, dim).to(dtype) * 10 for _ in range(2)]
    pieces=[]
    for start in range(0, length, chunk):
        stop=min(start+chunk,length)
        cache_k[:,start:stop]=k[:,start:stop]
        cache_v[:,start:stop]=v[:,start:stop]
        pieces.append(cached_prefill_attention(q[:,start:stop],cache_k,cache_v,torch.arange(start,stop),scale))
    actual=torch.cat(pieces,dim=1)
    torch.testing.assert_close(actual,expected,rtol=0,atol=1e-6 if dtype==torch.float32 else 0.008)
    # Negative control: forgetting the prefix must produce a detectable error.
    truncated=cached_prefill_attention(q[:,-17:],k[:,-17:],v[:,-17:],torch.arange(17),scale)
    assert (truncated.float()-expected[:,-17:].float()).abs().max() > 0.1


def test_attention_graph_bounds_score_query_axis():
    from torch.fx.experimental.proxy_tensor import make_fx
    # Fake tracing records shapes without allocating the 65K cache on CPU.
    args=(torch.empty(6,2048,256),torch.empty(6,65536,256),torch.empty(6,65536,256),torch.arange(2048))
    graph=make_fx(lambda q,k,v,p:cached_prefill_attention(q,k,v,p,256**-0.5),tracing_mode='fake')(*args)
    score_shapes=[tuple(n.meta['val'].shape) for n in graph.graph.nodes if 'val' in n.meta and isinstance(n.meta['val'],torch.Tensor) and n.meta['val'].ndim==3 and n.meta['val'].shape[-1]==65536]
    assert score_shapes
    assert all(shape[-2]<=256 for shape in score_shapes)
