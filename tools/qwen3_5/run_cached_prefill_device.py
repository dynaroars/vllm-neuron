#!/usr/bin/env python3
"""Numerical gate for cached D=256 attention on the installed Native backend."""
import argparse
import json
import time
import torch
import torch_neuronx
from vllm_neuron.model.qwen3_5.attention import cached_prefill_attention

p=argparse.ArgumentParser()
p.add_argument('--context',type=int,default=4096)
p.add_argument('--queries',type=int,default=2048)
p.add_argument('--output',required=True)
a=p.parse_args()
torch.manual_seed(123)
torch_neuronx.set_device(0)
q=torch.randn(6,a.queries,256,dtype=torch.bfloat16)
k=torch.randn(6,a.context,256,dtype=torch.bfloat16)
v=torch.randn_like(k)
positions=torch.arange(a.context-a.queries,a.context,dtype=torch.int32)
expected=cached_prefill_attention(q,k,v,positions,256**-0.5).float()
compiled=torch.compile(lambda q,k,v,p:cached_prefill_attention(q,k,v,p,256**-0.5),backend='neuron',fullgraph=True)
inputs=[x.to('neuron') for x in (q,k,v,positions)]
start=time.perf_counter()
actual=compiled(*inputs).float().cpu()
elapsed=time.perf_counter()-start
relative=((actual-expected).norm()/expected.norm()).item()
maximum=(actual-expected).abs().max().item()
result={'context':a.context,'queries':a.queries,'relative_l2_error':relative,'max_abs_error':maximum,'compile_and_run_s':elapsed,'finite':bool(torch.isfinite(actual).all()),'shape':list(actual.shape)}
from pathlib import Path
Path(a.output).write_text(json.dumps(result,indent=2))
print(json.dumps(result),flush=True)
assert result['finite'] and actual.shape==expected.shape and relative<0.025,result
