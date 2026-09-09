#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Profile real Qwen3.8-27B decode layers at TP=4.

This is deliberately a layer harness, not a collection of synthetic kernels.
It constructs the production ``Qwen3_5DecoderLayer`` objects, loads their real
rank shards from the deployed block-FP8 checkpoint, binds caches with the same
layout as serving, and compiles the complete layer run into one NEFF.

Examples::

  python tools/qwen3_5/profile_decode_layers.py --probe gdn --context 32768
  python tools/qwen3_5/profile_decode_layers.py --probe attention --context 2048
  python tools/qwen3_5/profile_decode_layers.py --probe stack --layers 16 --context 32768
  python tools/qwen3_5/profile_decode_layers.py --probe head-tail --context 32768
  python tools/qwen3_5/profile_decode_layers.py --probe decoder-head --layers 64 --context 32768
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

os.environ.setdefault("VLLM_NEURON_ENABLE_QWEN3_5", "1")
os.environ.setdefault("VLLM_TARGET_DEVICE", "neuron")
os.environ.setdefault("UNSAFE_FP8FNCAST", "1")
_FP8_HLO_FLAG = (
    "--internal-hlo2tensorizer-options="
    "--experimental-unsafe-fp8e4m3fn-as-fp8e4m3"
)
if "experimental-unsafe-fp8e4m3fn-as-fp8e4m3" not in os.environ.get(
    "NEURON_CC_FLAGS", ""
):
    os.environ["NEURON_CC_FLAGS"] = " ".join(
        part for part in (_FP8_HLO_FLAG, os.environ.get("NEURON_CC_FLAGS", "")) if part
    )

import torch
import torch.distributed as dist
from torch import nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.model.qwen3_5.attention import Qwen3_5RotaryEmbedding
from vllm_neuron.model.qwen3_5.config import Qwen3_5TextConfig
from vllm_neuron.model.qwen3_5.model import (
    Qwen3_5DecoderLayer,
    attention_layer_name,
    linear_layer_name,
)
import vllm_neuron.nn as neuron_nn
from vllm_neuron.model.qwen3_5.attention import Qwen3_5RMSNorm
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.model.qwen3_5.parallel import resolve_sharding, resolve_tp_context
from vllm_neuron.model.qwen3_5.quantization import read_quantization_spec
from vllm_neuron.model.qwen3_5.weight_loaders import (
    needs_plus_one_fold,
    norm_plus_one_loader,
    plain_loader,
    text_weight_mappings,
)
from vllm_neuron.model.qwen3_5.weight_loaders_fp8_checkpoint import (
    adapt_for_block_fp8_checkpoint,
)
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.executor import MPExecutor
from vllm_neuron.utils.weight_loader import set_weight_loader
from vllm_neuron.utils.weight_loader import sharding_weight_loader


CHECKPOINT = "/mnt/s3/fs2/weights/Qwen3.8-27B-FP8"
BLOCK_SIZE = 16
_OPTS: dict = {}


def _config(checkpoint: str) -> Qwen3_5TextConfig:
    raw = json.loads(Path(checkpoint, "config.json").read_text())
    hf = PretrainedConfig.from_dict(raw)
    nc = NeuronConfig(quantization="fp8", on_device_sampling_config=None)
    cfg = Qwen3_5TextConfig.from_configs(hf, nc)
    cfg.quant_spec = read_quantization_spec(hf)
    return cfg


class LayerProbe(nn.Module):
    """One or more consecutive production decoder layers."""

    def __init__(self, cfg: Qwen3_5TextConfig, layer_ids: list[int], context: int,
                 *, embedding: bool = False, head: bool = False):
        super().__init__()
        self.cfg = cfg
        self.layer_ids = layer_ids
        self.context = context
        self.has_embedding = embedding
        self.has_head = head
        policy = resolve_sharding(cfg, dist.get_world_size())
        tp = resolve_tp_context()

        # Preserve production parameter names so the production checkpoint
        # mappings and FP8 adapters can be reused without a second convention.
        self.model = nn.Module()
        self.model.embed_tokens = (
            VocabDimShardedEmbedding(
                vocab_size=cfg.vocab_size,
                embed_dim=cfg.hidden_size,
                dtype=cfg.torch_dtype,
                tp_group=tp.device_group,
            ) if embedding else None
        )
        if self.model.embed_tokens is not None:
            set_weight_loader(
                self.model.embed_tokens.weight,
                sharding_weight_loader(
                    shard_dim=0,
                    shard_size=self.model.embed_tokens.vocab_size_per_rank,
                    num_shards=dist.get_world_size(),
                    is_storage_transposed=False,
                    pad_shard=True,
                ),
            )
        self.model.layers = nn.ModuleDict(
            {str(i): Qwen3_5DecoderLayer(cfg, policy, i) for i in layer_ids}
        )
        self.rotary = Qwen3_5RotaryEmbedding(cfg)
        self.model.norm = (
            Qwen3_5RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, cfg.torch_dtype)
            if head else None
        )
        self.lm_head = (
            neuron_nn.ColumnParallelLinear(
                cfg.hidden_size,
                cfg.vocab_size,
                bias=False,
                dtype=cfg.torch_dtype,
                gather_output=True,
                tp_group=tp.device_group,
            ) if head else None
        )
        if self.lm_head is not None:
            set_weight_loader(
                self.lm_head.weight,
                sharding_weight_loader(
                    shard_dim=0,
                    shard_size=cfg.vocab_size // dist.get_world_size(),
                    num_shards=dist.get_world_size(),
                    is_storage_transposed=False,
                ),
            )

        for name, param in self.named_parameters():
            if name.endswith("linear_attn.norm.weight"):
                continue
            if name.endswith("norm.weight") or name.endswith("layernorm.weight"):
                set_weight_loader(
                    param,
                    norm_plus_one_loader() if needs_plus_one_fold(name) else plain_loader(),
                )

        blocks = (context + BLOCK_SIZE - 1) // BLOCK_SIZE
        dev = torch.device("neuron")
        for i in layer_ids:
            layer = self.model.layers[str(i)]
            if layer.is_linear:
                layer.linear_attn.conv_state_cache = torch.zeros(
                    1,
                    policy.conv_dim_per_rank,
                    cfg.linear_conv_kernel_dim - 1,
                    dtype=cfg.state_dtype,
                    device=dev,
                )
                layer.linear_attn.recurrent_state_cache = torch.zeros(
                    1,
                    policy.v_heads_per_rank,
                    cfg.linear_key_head_dim,
                    policy.v_dim_per_rank,
                    dtype=cfg.state_dtype,
                    device=dev,
                )
            else:
                shape = (blocks, policy.kv_heads_per_rank, BLOCK_SIZE, cfg.head_dim)
                layer.self_attn.k_cache = torch.zeros(shape, dtype=cfg.torch_dtype, device=dev)
                layer.self_attn.v_cache = torch.zeros(shape, dtype=cfg.torch_dtype, device=dev)

    def load_real_weights(self, checkpoint: str) -> None:
        mappings = text_weight_mappings(self.cfg)
        mappings = {n: mappings[n] for n, _ in self.named_parameters() if n in mappings}
        # Derived ROW scales read the same checkpoint tensors as their weights.
        for name, _ in self.named_parameters():
            if name.endswith("_weight_scale"):
                base = name[: -len("_scale")]
                mappings[name] = mappings[base]
        mappings = adapt_for_block_fp8_checkpoint(self, mappings)
        result = SafetensorsCheckpoint(checkpoint, None).load_sharded_pipelined(
            dist.get_rank(), dist.get_world_size(), self, mappings, torch.device("neuron")
        )
        self.load_state_dict(result.state_dict, strict=False, assign=True)
        self.rotary.inv_freq = self.rotary.inv_freq.to("neuron")

    def forward(self, input_ids, hidden, positions, slot_mapping, cached_seq_len,
                sampling_positions):
        if self.has_embedding:
            # The module was constructed inside the TP worker and therefore
            # already owns the rank-specific vocabulary bounds. Passing a
            # Python rank here would enter the dynamic tensor-rank path used
            # by the serving runner and introduce a Dynamo graph break.
            hidden = self.model.embed_tokens(input_ids, scatter_tokens=False, rank=None)
        pos_emb = self.rotary(positions, device=hidden.device, dtype=hidden.dtype)
        blocks = (self.context + BLOCK_SIZE - 1) // BLOCK_SIZE
        attention_meta = {
            "block_table_tensor": torch.arange(
                blocks, dtype=torch.int32, device=hidden.device
            ).view(1, -1),
            "slot_mapping": slot_mapping,
            "max_query_len": 1,
            "block_size": BLOCK_SIZE,
            "max_blocks_per_seq": blocks,
            "decode_token_threshold": 1,
            "cached_seq_len": cached_seq_len,
            "kv_segment_size": 0,
        }
        state_meta = {
            "block_table_tensor": torch.zeros(
                1, 1, dtype=torch.int32, device=hidden.device
            ),
            "cached_seq_len": cached_seq_len,
        }
        metadata = {}
        for i in self.layer_ids:
            layer = self.model.layers[str(i)]
            metadata[
                linear_layer_name(i) if layer.is_linear else attention_layer_name(i)
            ] = state_meta if layer.is_linear else attention_meta
        # All layers also use a full-attention entry to determine decode mode.
        metadata.setdefault(attention_layer_name(3), attention_meta)

        for i in self.layer_ids:
            hidden = self.model.layers[str(i)](hidden, positions, pos_emb, metadata)
        if self.has_head:
            hidden = self.model.norm(hidden)
            hidden = torch.index_select(hidden, dim=0, index=sampling_positions)
            hidden = self.lm_head(hidden)
        return hidden


def load_probe():
    cfg = _config(_OPTS["checkpoint"])
    ids = {
        "gdn": [0],
        "attention": [3],
        "stack": list(range(_OPTS["layers"])),
        "decoder": list(range(_OPTS["layers"])),
        "head-tail": [],
        "decoder-head": list(range(_OPTS["layers"])),
    }[_OPTS["probe"]]
    model = LayerProbe(
        cfg, ids, _OPTS["context"],
        embedding=_OPTS["probe"] == "head-tail",
        head=_OPTS["probe"] in ("head-tail", "decoder-head"),
    )
    model.load_real_weights(_OPTS["checkpoint"])
    model.eval()
    return torch.compile(model, backend="neuron", fullgraph=True, dynamic=False)


def inputs(context: int, seed: int = 7):
    gen = torch.Generator().manual_seed(seed)
    hidden = torch.randn(1, 5120, dtype=torch.bfloat16, generator=gen)
    positions = torch.tensor([context - 1], dtype=torch.int32)
    slot = torch.tensor([context - 1], dtype=torch.int64)
    cached = torch.tensor([[context - 1]], dtype=torch.int32)
    input_ids = torch.tensor([17], dtype=torch.int32)
    sampling_positions = torch.tensor([0], dtype=torch.int32)
    return input_ids, hidden, positions, slot, cached, sampling_positions


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--probe",
        choices=("gdn", "attention", "stack", "decoder", "head-tail", "decoder-head"),
        required=True,
    )
    ap.add_argument("--context", type=int, choices=(2048, 32768), required=True)
    ap.add_argument("--layers", type=int, choices=(4, 8, 16, 32, 64), default=4)
    ap.add_argument("--checkpoint", default=CHECKPOINT)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--steps", type=int, default=32)
    args = ap.parse_args()
    if args.probe == "gdn" and args.context != 32768:
        ap.error("GDN state shape is context-independent; profile it once at 32768")
    if args.probe in ("stack", "decoder", "decoder-head") and args.layers % 4:
        ap.error("stack probes must end on a complete 3-GDN/1-attention block")

    global _OPTS
    _OPTS = vars(args).copy()
    out = args.output or Path(
        f"/mnt/s3/fs2/data/qwen38-layer-probes/{args.probe}-{args.context}"
    )
    out.mkdir(parents=True, exist_ok=True)

    # Resolve the platform before MPExecutor forks.  Otherwise each child can
    # inherit vLLM's plugin registry before it has selected the Neuron plugin,
    # and DeviceConfig construction in parallel-state bootstrap sees an
    # unresolved platform.
    import vllm.platforms
    from vllm.config import DeviceConfig
    from vllm_neuron.vllm.platform import NeuronPlatform
    vllm.platforms._current_platform = NeuronPlatform()
    DeviceConfig(device="neuron")

    try:
        executor = MPExecutor(world_size=4, model_load=load_probe)
    except BaseException:
        # MPExecutor construction can fail after some ranks have initialized
        # (for example when another core becomes occupied during launch). Its
        # instance then never exists for the normal finally block to close.
        from vllm_neuron.utils.executor import _worker_pool
        _worker_pool.shutdown_all()
        raise
    call = inputs(args.context)
    records = []
    try:
        first = None
        for step in range(args.warmup):
            executor.dispatch(*call)
            values = executor.collect(timeout=600)
            if first is None:
                first = values
        # Every TP rank receives the all-reduced residual stream. Rank agreement
        # catches a missing/mis-sharded collective without assuming GDN state is
        # immutable across calls (it is intentionally recurrent).
        rank_max = max((values[r] - values[0]).abs().max().item() for r in range(1, 4))

        # This installed runtime exposes profiling through NRT inspect env vars;
        # torch.classes.neuron.Runtime is unavailable. The launch sets a ring
        # buffer so these final warmed steps replace setup events.
        for step in range(args.steps):
            t0 = time.perf_counter_ns()
            executor.dispatch(*call)
            values = executor.collect(timeout=600)
            t1 = time.perf_counter_ns()
            records.append({"step": step, "start_ns": t0, "end_ns": t1,
                            "latency_ms": (t1 - t0) / 1e6})
        lats = [r["latency_ms"] for r in records]
        result = {
            "probe": args.probe,
            "context": args.context,
            "layers": {
                "gdn": [0],
                "attention": [3],
                "stack": list(range(args.layers)),
                "decoder": list(range(args.layers)),
                "head-tail": [],
                "decoder-head": list(range(args.layers)),
            }[args.probe],
            "input_rows": 1,
            "lm_head_rows": 1 if args.probe in ("head-tail", "decoder-head") else 0,
            "vocab_size": 248320,
            "tp": 4,
            "batch": 1,
            "warmup": args.warmup,
            "steps": args.steps,
            "mean_ms": statistics.mean(lats),
            "median_ms": statistics.median(lats),
            "min_ms": min(lats),
            "max_ms": max(lats),
            "cross_rank_max_abs": rank_max,
            "finite": all(torch.isfinite(v).all().item() for v in values),
            "rank_output_norms": [v.float().norm().item() for v in values],
            "steps_detail": records,
        }
        (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2), flush=True)
        return 0 if result["finite"] else 1
    finally:
        executor.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
