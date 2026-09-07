#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Loader gate: read the *official* block-scaled FP8 checkpoint, for real.

Runs the block-dequantize -> shard -> requantize-to-ROW path over actual
tensors from ``Qwen/Qwen3.8-27B-FP8`` and checks the things a unit test with
synthetic tiles cannot: that the real key names pair up, that the real scale
grids match the real weight shapes, and that a real shard reconstructs.

No Neuron device needed -- this is loader arithmetic. Point ``--checkpoint`` at
a local snapshot directory containing ``model.safetensors.index.json``.

What the real checkpoint turned out to contain, which is worth knowing before
reading the numbers below:

* Scales are stored **BF16**, not fp32. Anything that assumes fp32 either
  errors on the dtype or, worse, reads the bytes as something else.
* The GatedDeltaNet projections ``in_proj_qkv``, ``in_proj_z`` and
  ``out_proj`` are quantized too. The BF16 bring-up assumed GDN was
  unquantized throughout, which is true of a BF16 checkpoint and not of this
  one. They have no kernel quantization path, so they must be *dequantized*
  to BF16 -- not requantized, and certainly not read raw.
* ``in_proj_a``/``in_proj_b``, every norm, and the embedding are genuinely
  unquantized and carry no scale.
"""

import argparse
import json
import math
import os
import sys

import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from vllm_neuron.model.qwen3_5.weight_loaders_fp8 import FP8_DTYPE  # noqa: E402
from vllm_neuron.model.qwen3_5.weight_loaders_fp8_checkpoint import (  # noqa: E402
    SCALE_INV_SUFFIX,
    _BlockDequantSlice,
    bf16_from_block_fp8_loader,
    block_fp8_scale_loader,
    block_fp8_weight_loader,
    dequantize_fp8_blocks,
    is_block_quantized_key,
)
from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader  # noqa: E402

DEFAULT_CKPT = "/mnt/s3/fs2/weights/Qwen3.8-27B-FP8"
LANG = "model.language_model."


class Checkpoint:
    def __init__(self, root):
        self.root = root
        self.map = json.load(open(os.path.join(root, "model.safetensors.index.json")))[
            "weight_map"
        ]

    def has(self, key):
        return key in self.map

    def slice(self, key):
        f = safe_open(os.path.join(self.root, self.map[key]), framework="pt")
        return f.get_slice(key)

    def pair(self, key):
        """The ``(weight, weight_scale_inv)`` slices for a quantized key."""
        return self.slice(key), self.slice(key.replace(".weight", ".weight_scale_inv"))


def shard_dim0(size):
    return SafetensorsWeightLoader(
        transform=lambda sl, rank: sl[0][rank * size : (rank + 1) * size, :]
    )


def shard_dim1(size):
    return SafetensorsWeightLoader(
        transform=lambda sl, rank: sl[0][:, rank * size : (rank + 1) * size]
    )


def check_quantized(ck, key, tp, shard_on_out, fails):
    """Dequantize -> shard -> requantize, and compare against the shard."""
    w, s = ck.pair(key)
    rows, cols = w.get_shape()
    grid = s.get_shape()
    expect = [math.ceil(rows / 128), math.ceil(cols / 128)]
    dim = 0 if shard_on_out else 1
    size = (rows if shard_on_out else cols) // tp
    base = shard_dim0(size) if shard_on_out else shard_dim1(size)

    codes = block_fp8_weight_loader(base).transform([w, s], 1)
    scale = block_fp8_scale_loader(base).transform([w, s], 1)
    want = base.transform([_BlockDequantSlice(w, s)], 1).float()
    # row_scale reduces over dim 0 and returns one scale per column, so the
    # reconstruction broadcasts along dim 0 whichever dim was sharded.
    recon = codes.float() * scale[0].reshape(1, -1)
    rel = ((recon - want).norm() / want.norm().clamp_min(1e-9)).item()
    ok = grid == expect and codes.dtype is FP8_DTYPE and rel < 0.06
    ok = ok and codes.float().abs().max() <= 240.0
    print(
        f"  {key.replace(LANG, ''):<46} {str([rows, cols]):<15} "
        f"grid={str(grid):<11} shard=dim{dim} rel={rel:.3%} "
        f"{'OK' if ok else 'FAIL'}"
    )
    if not ok:
        fails.append(key)


def check_dequant_only(ck, key, fails):
    """GDN and friends: must come back BF16 and reconstruct."""
    w, s = ck.pair(key)
    rows, cols = w.get_shape()
    ident = SafetensorsWeightLoader(transform=lambda sl, rank: sl[0][:])
    got = bf16_from_block_fp8_loader(ident).transform([w, s], 0)
    raw = w[:].to(torch.bfloat16).float()
    direct = dequantize_fp8_blocks(w[:], s[:]).float()
    rel = ((got.float() - direct).norm() / direct.norm()).item()
    # And confirm reading it raw really would have been wrong.
    raw_rel = ((raw - direct).norm() / direct.norm()).item()
    ok = got.dtype is torch.bfloat16 and rel < 1e-6 and raw_rel > 0.5
    print(
        f"  {key.replace(LANG, ''):<46} {str([rows, cols]):<15} "
        f"-> {got.dtype}  rel={rel:.2e}  raw_would_be={raw_rel:.1%} "
        f"{'OK' if ok else 'FAIL'}"
    )
    if not ok:
        fails.append(key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=DEFAULT_CKPT)
    ap.add_argument("--tp", type=int, default=4)
    args = ap.parse_args()

    ck = Checkpoint(args.checkpoint)
    fails = []
    print(f"checkpoint: {args.checkpoint}  (TP={args.tp})")
    print(f"keys: {len(ck.map)}, scale keys: "
          f"{sum(1 for k in ck.map if k.endswith('weight_scale_inv'))}")

    print("\n== MLP and full attention: dequantize, shard, requantize to ROW ==")
    # gate/up and qkv are sharded on the output dim; down/o_proj on contraction.
    for key, on_out in [
        ("layers.3.mlp.gate_proj.weight", True),
        ("layers.3.mlp.up_proj.weight", True),
        ("layers.3.mlp.down_proj.weight", False),
        ("layers.3.self_attn.q_proj.weight", True),
        ("layers.3.self_attn.k_proj.weight", True),
        ("layers.3.self_attn.v_proj.weight", True),
        ("layers.3.self_attn.o_proj.weight", False),
    ]:
        full = LANG + key
        if ck.has(full):
            check_quantized(ck, full, args.tp, on_out, fails)
        else:
            print(f"  {key:<46} MISSING")
            fails.append(key)

    print("\n== GatedDeltaNet: quantized in this checkpoint, must land BF16 ==")
    for key in [
        "layers.0.linear_attn.in_proj_qkv.weight",
        "layers.0.linear_attn.in_proj_z.weight",
        "layers.0.linear_attn.out_proj.weight",
    ]:
        full = LANG + key
        if ck.has(full):
            check_dequant_only(ck, full, fails)
        else:
            print(f"  {key:<46} MISSING")
            fails.append(key)

    print("\n== genuinely unquantized keys must carry no scale ==")
    for key in [
        "layers.0.linear_attn.in_proj_a.weight",
        "layers.0.input_layernorm.weight",
        "embed_tokens.weight",
    ]:
        full = LANG + key
        sk = full.replace(".weight", ".weight_scale_inv")
        w = ck.slice(full)
        ok = ck.has(full) and not ck.has(sk)
        print(
            f"  {key:<46} {str(w.get_shape()):<15} {w.get_dtype():<8} "
            f"no_scale={not ck.has(sk)} {'OK' if ok else 'FAIL'}"
        )
        if not ok:
            fails.append(key)

    check_suffix_set_matches_checkpoint(ck, fails)
    check_model_wiring(ck, args.checkpoint, fails)

    print(f"\nRESULT: {'ALL PASS' if not fails else 'FAILURES: ' + ', '.join(fails)}")
    return 1 if fails else 0


def check_model_wiring(ck, root, fails):
    """Build the real 27B on ``meta`` and check every mapped key exists.

    This is the end of the chain that unit tests cannot reach: the real config
    (64 layers, 16 of them full-attention), the real parameter names, the real
    mapping rewrite, checked against the real checkpoint's key list. No
    allocation -- the meta device means the 54 GiB of weights are never
    materialized -- so it costs a second and still catches every naming error
    at once.
    """
    print("\n== model wiring: every mapped checkpoint key must exist ==")
    import json as _json

    import torch as _torch
    from transformers import PretrainedConfig

    from vllm_neuron.model.neuron_config import NeuronConfig
    from vllm_neuron.model.qwen3_5.config import Qwen3_5TextConfig
    from vllm_neuron.model.qwen3_5.model import Qwen3_5TextForCausalLM
    from vllm_neuron.model.qwen3_5.quantization import read_quantization_spec
    from vllm_neuron.model.qwen3_5.weight_loaders import text_weight_mappings
    from vllm_neuron.model.qwen3_5.weight_loaders_fp8_checkpoint import (
        adapt_for_block_fp8_checkpoint,
        mapping_reads_block_scales,
    )

    raw = _json.load(open(os.path.join(root, "config.json")))
    hf = PretrainedConfig.from_dict(raw)
    nc = NeuronConfig(quantization="fp8", on_device_sampling_config=None)
    config = Qwen3_5TextConfig.from_configs(hf, nc)
    config.quant_spec = read_quantization_spec(hf)
    print(
        f"  config: {config.num_hidden_layers} layers, hidden "
        f"{config.hidden_size}, spec {config.quant_spec.weight_format.value}"
    )

    with _torch.device("meta"):
        model = Qwen3_5TextForCausalLM.from_configs(config, nc)

    mappings = text_weight_mappings(config)
    mappings.update(model._fp8_scale_mappings(mappings))
    mappings = adapt_for_block_fp8_checkpoint(model, mappings)

    params = dict(model.named_parameters())
    mapped = {n: k for n, k in mappings.items() if n in params}
    missing = []
    for name, keys in mapped.items():
        for key in [keys] if isinstance(keys, str) else keys:
            if not ck.has(key):
                missing.append((name, key))

    with_scales = [n for n, k in mapped.items() if mapping_reads_block_scales(k)]
    print(f"  model parameters         : {len(params)}")
    print(f"  mapped parameters        : {len(mapped)}")
    print(f"  reading block scales     : {len(with_scales)}")
    print(f"  mapped keys not in ckpt  : {len(missing)}")
    for n, k in missing[:8]:
        print(f"      MISSING {n} -> {k}")
    if missing:
        fails.append("model-wiring")

    # Every FP8 weight and every derived ROW scale must be among them, or a
    # quantized projection is silently reading codes as magnitudes.
    fp8_params = [
        n
        for n, p in params.items()
        if p.dtype is FP8_DTYPE or n.endswith("_weight_scale")
    ]
    unwired = sorted(set(fp8_params) - set(with_scales))
    print(f"  FP8 params + ROW scales  : {len(fp8_params)}")
    print(f"  of those, not wired      : {len(unwired)}")
    for n in unwired[:8]:
        print(f"      UNWIRED {n}")
    if unwired:
        fails.append("fp8-params-unwired")


def check_suffix_set_matches_checkpoint(ck, fails):
    """The load-bearing check: FP8_QUANTIZED_SUFFIXES vs. reality, both ways.

    A key that the checkpoint quantizes but the suffix list misses would have
    its scale dropped and its codes cast to bf16 -- silently. A key the list
    claims but the checkpoint does not quantize would be looked up under a
    scale name that does not exist, which at least fails loudly. Both are
    checked, over the whole text decoder rather than a sample.
    """
    print("\n== FP8_QUANTIZED_SUFFIXES vs. the real checkpoint (all keys) ==")
    # Only ".weight" tensors can carry a block scale, and a scale key is not
    # itself a candidate. Without both filters every non-".weight" key (A_log,
    # dt_bias) maps to itself and looks like it has a scale.
    text = [
        k
        for k in ck.map
        if (k.startswith(LANG) or k == "lm_head.weight")
        and k.endswith(".weight")
        and not k.endswith(SCALE_INV_SUFFIX)
    ]
    has_scale = {k for k in text if ck.has(scale_key_for_safe(k))}
    claimed = {k for k in text if is_block_quantized_key(k)}

    missed = sorted(has_scale - claimed)
    overclaimed = sorted(claimed - has_scale)
    print(f"  text-decoder keys        : {len(text)}")
    print(f"  quantized in checkpoint  : {len(has_scale)}")
    print(f"  claimed by suffix list   : {len(claimed)}")
    print(f"  quantized but not claimed: {len(missed)}  <- would lose scales")
    print(f"  claimed but not quantized: {len(overclaimed)}")
    for k in missed[:5]:
        print(f"      MISSED {k}")
    for k in overclaimed[:5]:
        print(f"      OVERCLAIMED {k}")
    if missed or overclaimed:
        fails.append("suffix-set")


def scale_key_for_safe(key):
    return (
        key[: -len(".weight")] + SCALE_INV_SUFFIX if key.endswith(".weight") else key
    )


if __name__ == "__main__":
    sys.exit(main())
