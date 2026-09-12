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

``--backend cpu`` runs the *same* probe objects through the repository's CPU
fallbacks (``VLLM_NEURON_CPU_MODE=1``): torch attention and MLP instead of NKI
kernels, one process instead of four, and no tensor parallelism -- so a CPU
probe computes the whole layer where each Neuron rank computes a quarter of
it. That is the honest wall-clock comparison for one component; it is not a
per-FLOP comparison. FP8 weights are dequantized to bf16 by
``NF.mlp``'s reference path, because CPU has no fp8 matmul::

  python tools/qwen3_5/profile_decode_layers.py --backend cpu --probe gdn --context 32768
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

# Profile the checkout this script lives in, not whichever ``vllm_neuron`` the
# editable install happens to point at. Without this a worktree run silently
# measures the main checkout's kernels.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

def _backend_from_argv() -> str:
    """Read --backend before importing, so CPU mode is set before vllm_neuron.

    ``vllm_neuron.envs`` reads the environment lazily, but the NKI/HOP imports
    and the Neuron platform selection below happen at import time, so the
    decision cannot wait for argparse.
    """
    import sys

    for i, arg in enumerate(sys.argv):
        if arg == "--backend" and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if arg.startswith("--backend="):
            return arg.split("=", 1)[1]
    return "neuron"


BACKEND = _backend_from_argv()
CPU = BACKEND == "cpu"
if CPU:
    os.environ["VLLM_NEURON_CPU_MODE"] = "1"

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

DEVICE = torch.device("cpu" if CPU else "neuron")


def _world() -> int:
    """TP degree. The CPU backend runs unsharded in a single process."""
    return dist.get_world_size() if dist.is_initialized() else 1


def _rank() -> int:
    return dist.get_rank() if dist.is_initialized() else 0


def _config(checkpoint: str, quantization: str | None = "fp8") -> Qwen3_5TextConfig:
    raw = json.loads(Path(checkpoint, "config.json").read_text())
    hf = PretrainedConfig.from_dict(raw)
    nc = NeuronConfig(quantization=quantization, on_device_sampling_config=None)
    cfg = Qwen3_5TextConfig.from_configs(hf, nc)
    if quantization == "fp8":
        cfg.quant_spec = read_quantization_spec(hf)
    return cfg


class LayerProbe(nn.Module):
    """One or more consecutive production decoder layers."""

    def __init__(self, cfg: Qwen3_5TextConfig, layer_ids: list[int], context: int,
                 *, embedding: bool = False, head: bool = False,
                 batch: int = 1, capacity_rows: int = 8,
                 reduce_output: bool = False):
        super().__init__()
        self.cfg = cfg
        self.layer_ids = layer_ids
        self.context = context
        # ``batch`` is how many rows are *active*; ``capacity_rows`` is how many
        # the caches are sized for. Keeping capacity fixed while batch varies is
        # the whole point: it holds KV pool size, block count and state-cache
        # shape identical across a batch-1/batch-8 pair, so a difference in cost
        # cannot be a difference in cache capacity.
        self.batch = batch
        self.capacity_rows = capacity_rows
        if batch > capacity_rows:
            raise ValueError(f"batch {batch} exceeds capacity {capacity_rows}")
        self.has_embedding = embedding
        self.has_head = head
        #: Reduce the logits to one value per row before returning them, so a
        #: head probe measures the head rather than the cost of moving its
        #: output back through the executor. See ``forward``.
        self.reduce_output = reduce_output
        policy = resolve_sharding(cfg, _world())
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
                    num_shards=_world(),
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
                    shard_size=cfg.vocab_size // _world(),
                    num_shards=_world(),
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

        self.blocks_per_seq = (context + BLOCK_SIZE - 1) // BLOCK_SIZE
        blocks = self.blocks_per_seq * capacity_rows
        dev = DEVICE
        for i in layer_ids:
            layer = self.model.layers[str(i)]
            if layer.is_linear:
                layer.linear_attn.conv_state_cache = torch.zeros(
                    capacity_rows,
                    policy.conv_dim_per_rank,
                    cfg.linear_conv_kernel_dim - 1,
                    dtype=cfg.state_dtype,
                    device=dev,
                )
                layer.linear_attn.recurrent_state_cache = torch.zeros(
                    capacity_rows,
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
        if _OPTS.get("quantization", "fp8") == "fp8":
            # Derived ROW scales read the same checkpoint tensors as their weights.
            for name, _ in self.named_parameters():
                if name.endswith("_weight_scale"):
                    base = name[: -len("_scale")]
                    mappings[name] = mappings[base]
            mappings = adapt_for_block_fp8_checkpoint(self, mappings)
        result = SafetensorsCheckpoint(checkpoint, None).load_sharded_pipelined(
            _rank(), _world(), self, mappings, DEVICE
        )
        self.load_state_dict(result.state_dict, strict=False, assign=True)
        self.rotary.inv_freq = self.rotary.inv_freq.to(DEVICE)

    def forward(self, input_ids, hidden, positions, slot_mapping, cached_seq_len,
                sampling_positions):
        if self.has_embedding:
            # The module was constructed inside the TP worker and therefore
            # already owns the rank-specific vocabulary bounds. Passing a
            # Python rank here would enter the dynamic tensor-rank path used
            # by the serving runner and introduce a Dynamo graph break.
            hidden = self.model.embed_tokens(input_ids, scatter_tokens=False, rank=None)
        pos_emb = self.rotary(positions, device=hidden.device, dtype=hidden.dtype)
        bps = self.blocks_per_seq
        # Row b owns blocks [b*bps, (b+1)*bps). The pool is allocated for
        # ``capacity_rows`` regardless of how many rows are active, so the
        # table is a view of the same pool in both the batch-1 and batch-8 run.
        attention_meta = {
            "block_table_tensor": torch.arange(
                self.batch * bps, dtype=torch.int32, device=hidden.device
            ).view(self.batch, bps),
            "slot_mapping": slot_mapping,
            "max_query_len": 1,
            "block_size": BLOCK_SIZE,
            "max_blocks_per_seq": bps,
            "decode_token_threshold": self.batch,
            "cached_seq_len": cached_seq_len,
            "kv_segment_size": 0,
        }
        state_meta = {
            # One state slot per active row, addressed by column 0.
            "block_table_tensor": torch.arange(
                self.batch, dtype=torch.int32, device=hidden.device
            ).view(self.batch, 1),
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
            if self.reduce_output:
                # The logits are [batch, 248320] and every rank returns its
                # own copy, so collecting them ships ~32 MB through the
                # executor's pipes at batch 8 against 4 MB at batch 1. Measured
                # 2026-09-12: that alone made the head probe read 45.7 ms at
                # batch 8 against 9.0 ms at batch 1 -- 9.7x for 8x the rows on
                # an operation whose weights take under a millisecond to
                # stream. The probe was timing its own IPC.
                #
                # amax over the vocabulary is the reduction to use. It is what
                # greedy sampling does, it returns [batch], and -- unlike a
                # sum, which the compiler can rewrite as x @ W.sum(0) -- it
                # cannot be satisfied without computing every logit.
                hidden = hidden.amax(dim=-1)
        return hidden


def load_probe():
    cfg = _config(_OPTS["checkpoint"], _OPTS.get("quantization", "fp8"))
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
        batch=_OPTS.get("batch", 1),
        capacity_rows=_OPTS.get("capacity_rows", 8),
        reduce_output=_OPTS.get("reduce_output", False),
    )
    model.load_real_weights(_OPTS["checkpoint"])
    model.eval()
    if CPU:
        # Eager. ``torch.compile`` here would measure inductor, not the layer,
        # and the Neuron backend is exactly what this run is the control for.
        return model
    return torch.compile(model, backend="neuron", fullgraph=True, dynamic=False)


def inputs(context: int, batch: int = 1, seed: int = 7):
    gen = torch.Generator().manual_seed(seed)
    hidden = torch.randn(batch, 5120, dtype=torch.bfloat16, generator=gen)
    positions = torch.full((batch,), context - 1, dtype=torch.int32)
    bps = (context + BLOCK_SIZE - 1) // BLOCK_SIZE
    # Each row writes into its own block range, as the serving allocator would.
    slot = torch.tensor(
        [b * bps * BLOCK_SIZE + (context - 1) for b in range(batch)],
        dtype=torch.int64,
    )
    cached = torch.full((batch, 1), context - 1, dtype=torch.int32)
    input_ids = torch.full((batch,), 17, dtype=torch.int32)
    sampling_positions = torch.arange(batch, dtype=torch.int32)
    return input_ids, hidden, positions, slot, cached, sampling_positions


def _timed(step_fn, warmup: int, steps: int):
    """Warm up, then time ``steps`` calls of ``step_fn`` on the wall clock."""
    last = None
    for _ in range(warmup):
        last = step_fn()
    records = []
    for step in range(steps):
        t0 = time.perf_counter_ns()
        last = step_fn()
        t1 = time.perf_counter_ns()
        records.append({"step": step, "start_ns": t0, "end_ns": t1,
                        "latency_ms": (t1 - t0) / 1e6})
    return records, last


def _run_neuron(args):
    """TP=4 across four NeuronCores, one compiled NEFF per probe."""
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
    call = inputs(args.context, args.batch)

    def step():
        executor.dispatch(*call)
        return executor.collect(timeout=600)

    try:
        records, values = _timed(step, args.warmup, args.steps)
        # Every TP rank receives the all-reduced residual stream. Rank agreement
        # catches a missing/mis-sharded collective without assuming GDN state is
        # immutable across calls (it is intentionally recurrent).
        rank_max = max((values[r] - values[0]).abs().max().item() for r in range(1, 4))
        return records, values, rank_max
    finally:
        executor.shutdown()


def _run_cpu(args):
    """TP=1 in this process, eager, torch fallbacks for every NKI kernel.

    There is no executor and no second rank, so the cross-rank check that the
    device path uses does not apply; it reports 0.0 rather than pretending to
    have compared anything.
    """
    # The checkpoint loader broadcasts through the default store even when it
    # is the only rank, so a group must exist. gloo, world 1: no collective
    # actually crosses a wire, and ``_world()`` then reports the TP degree the
    # sharding policy should use (1, unsharded).
    if not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29591")
        dist.init_process_group(backend="gloo", rank=0, world_size=1)
    model = load_probe()
    call = tuple(t.to(DEVICE) for t in inputs(args.context, args.batch))
    with torch.inference_mode():
        records, value = _timed(lambda: model(*call), args.warmup, args.steps)
        if args.profile_ops:
            _dump_op_profile(model, call, args)
    return records, [value], 0.0


def _dump_op_profile(model, call, args) -> None:
    """Print the operators one warmed step spends its time in.

    Self CPU time, not total: a breakdown that double-counts parents tells you
    nothing about where the seconds went.
    """
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU], record_shapes=False) as prof:
        model(*call)
    print(
        prof.key_averages().table(
            sort_by="self_cpu_time_total", row_limit=18
        ),
        flush=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--probe",
        choices=("gdn", "attention", "stack", "decoder", "head-tail", "decoder-head"),
        required=True,
    )
    ap.add_argument(
        "--context",
        type=int,
        required=True,
        help="Compiled/attended window in tokens. The device backend needs a "
        "warmed bucket; CPU accepts any value.",
    )
    ap.add_argument("--layers", type=int, choices=(4, 8, 16, 32, 64), default=4)
    ap.add_argument(
        "--backend",
        choices=("neuron", "cpu"),
        default="neuron",
        help="neuron: TP=4 across 4 NeuronCores, compiled. "
        "cpu: TP=1 in this process, eager, torch fallback kernels.",
    )
    ap.add_argument(
        "--batch",
        type=int,
        default=1,
        help="Active decode rows. Caches are still sized for --capacity-rows, "
        "so a batch-1/batch-8 pair differs only in active rows.",
    )
    ap.add_argument(
        "--capacity-rows",
        type=int,
        default=8,
        help="Rows the KV pool and GDN state caches are sized for. Hold this "
        "fixed across a batch sweep or the comparison confounds batch with "
        "cache capacity.",
    )
    ap.add_argument(
        "--quantization",
        choices=("fp8", "none"),
        default="fp8",
        help="fp8 reads the block-FP8 checkpoint. none reads a BF16 "
        "checkpoint and does no runtime dequantization -- the regime a CPU "
        "serving stack (e.g. transformers) actually runs in.",
    )
    ap.add_argument(
        "--threads",
        type=int,
        help="torch CPU threads. Defaults to torch's own choice (physical "
        "cores); a CPU serving baseline may well use more.",
    )
    ap.add_argument(
        "--profile-ops",
        action="store_true",
        help="Also capture a torch operator profile of one timed step.",
    )
    ap.add_argument(
        "--reduce-output",
        action="store_true",
        help="Head probes only: return one value per row (amax over the "
        "vocabulary) instead of the full logits. Without this the probe also "
        "times shipping ~32 MB of logits back through the executor at batch "
        "8, which dwarfs the head itself.",
    )
    ap.add_argument("--checkpoint", default=CHECKPOINT)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--steps", type=int, default=32)
    args = ap.parse_args()
    if args.probe in ("stack", "decoder", "decoder-head") and args.layers % 4:
        ap.error("stack probes must end on a complete 3-GDN/1-attention block")

    if args.quantization == "none":
        args.quantization = None
    if args.threads:
        torch.set_num_threads(args.threads)

    global _OPTS
    _OPTS = vars(args).copy()
    suffix = "" if args.backend == "neuron" else f"-{args.backend}"
    out = args.output or Path(
        f"/mnt/s3/fs2/data/qwen38-layer-probes/{args.probe}-{args.context}{suffix}"
    )
    out.mkdir(parents=True, exist_ok=True)

    if args.backend == "cpu":
        records, values, rank_max = _run_cpu(args)
    else:
        records, values, rank_max = _run_neuron(args)

    lats = [r["latency_ms"] for r in records]
    result = {
        "probe": args.probe,
        "backend": args.backend,
        "context": args.context,
        "layers": {
            "gdn": [0],
            "attention": [3],
            "stack": list(range(args.layers)),
            "decoder": list(range(args.layers)),
            "head-tail": [],
            "decoder-head": list(range(args.layers)),
        }[args.probe],
        "input_rows": args.batch,
        "capacity_rows": args.capacity_rows,
        "lm_head_rows": args.batch if args.probe in ("head-tail", "decoder-head") else 0,
        "vocab_size": 248320,
        "tp": 1 if args.backend == "cpu" else 4,
        "quantization": args.quantization,
        "checkpoint": args.checkpoint,
        # A CPU probe's cost depends on how many cores torch was allowed to
        # use, so record it rather than leaving the reader to guess.
        "cpu_threads": torch.get_num_threads() if args.backend == "cpu" else None,
        "batch": args.batch,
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


if __name__ == "__main__":
    raise SystemExit(main())
