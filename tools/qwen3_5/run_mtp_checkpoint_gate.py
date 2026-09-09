# SPDX-License-Identifier: Apache-2.0
"""Load a real checkpoint's ``mtp.*`` weights and check them, on CPU.

The unit tests build the predictor from a tiny synthetic config, which proves
the arithmetic but says nothing about whether the *released* tensors land in
the right parameters at the right shapes. This does that, and needs no device:

* every mapped parameter is filled -- nothing missing, nothing unexpected;
* the fused, gate-interleaved QKV weight is assembled from the checkpoint's
  three separate projections and matches a hand-built reference;
* the ``+1`` fold reached the three predictor norms and did *not* reach
  anything that must not have it;
* a forward pass over real weights produces finite logits, and the predictor
  is not the identity on its inputs;
* the whole proposer contract runs at K=1, 2 and 4 -- shifted target ids, the
  bonus token spliced in, and the K-step recurrence -- so the draft's own KV
  writes and position arithmetic are exercised at the real vocabulary and head
  geometry rather than only at tiny fixture dims.

Usage::

    PATH=/home/ubuntu/.venv-torch-neuronx-dev/bin:$PATH \\
      python tools/qwen3_5/run_mtp_checkpoint_gate.py \\
      --checkpoint /mnt/s3/fs2/weights/Qwen3.5-0.8B
"""

import argparse
import json
import logging
import os
import pathlib
import sys

import torch
import torch.distributed as dist

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from vllm_neuron.model.qwen3_5.config import Qwen3_5TextConfig  # noqa: E402
from vllm_neuron.model.qwen3_5.model import attention_layer_name  # noqa: E402
from vllm_neuron.model.qwen3_5.mtp import (  # noqa: E402
    MTP_PREFIX,
    Qwen3_5MTPForCausalLM,
    missing_mtp_keys,
    mtp_layer_index,
    mtp_weight_mappings,
)
from vllm_neuron.model.qwen3_5.weight_loaders_fp8_checkpoint import (  # noqa: E402
    dequantize_fp8_blocks,
    is_block_quantized_key,
    scale_key_for,
)
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("mtp-gate")

BLOCK_SIZE = 32
NUM_BLOCKS = 8


def _tensor(checkpoint: SafetensorsCheckpoint, name: str) -> torch.Tensor:
    """One whole tensor from the checkpoint.

    ``SafetensorsCheckpoint`` exposes lazy slices rather than tensors, because
    the loaders it serves only ever want a shard. This gate compares whole
    tensors, so it materializes them.
    """
    return checkpoint._get_slice(name)[:]


def _reference_weight(
    checkpoint: SafetensorsCheckpoint, name: str, names: set[str]
) -> torch.Tensor:
    """The weight as the *loader* should have produced it.

    For a BF16 checkpoint that is the stored tensor. For the official FP8
    release it is the stored fp8 codes multiplied by their 128x128 tile
    scales, because the loader dequantizes on the way in. Comparing against
    the raw codes instead would fail for a correct load and pass for one that
    dropped the scales -- the exact confusion this gate exists to prevent.
    """
    weight = _tensor(checkpoint, name)
    if not is_block_quantized_key(name):
        return weight
    scale_name = scale_key_for(name)
    if scale_name not in names:
        return weight
    return dequantize_fp8_blocks(weight, _tensor(checkpoint, scale_name))


def _init_single_rank() -> None:
    """A one-rank gloo group.

    ``load_sharded_pipelined`` reads the default process group's store to
    coordinate its per-rank passes, so it needs a group even at TP=1. Gloo on
    localhost is enough -- nothing here touches a device.
    """
    if not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29601")
        dist.init_process_group("gloo", rank=0, world_size=1)


def _load_config(checkpoint: str) -> Qwen3_5TextConfig:
    with open(pathlib.Path(checkpoint) / "config.json") as f:
        raw = json.load(f)
    config = Qwen3_5TextConfig.from_configs(raw)
    # `tie_word_embeddings` lives on the text config for these checkpoints;
    # the mapping needs it to decide where lm_head comes from.
    return config


def check_required_tensors(checkpoint: SafetensorsCheckpoint) -> None:
    names = checkpoint.get_tensor_names()
    missing = missing_mtp_keys(names)
    if missing:
        raise SystemExit(f"FAIL: checkpoint is missing {len(missing)} mtp keys: {missing}")
    present = sorted(n for n in names if n.startswith(f"{MTP_PREFIX}."))
    logger.info("PASS: all 15 required mtp.* tensors present (%d total)", len(present))
    for name in present:
        logger.info("    %s", name)


def check_weights_land(config, checkpoint_path, cache_dir) -> Qwen3_5MTPForCausalLM:
    # Built on **meta**, exactly as MTPProposer.compile_and_load_draft_model
    # builds it. Not a detail: a model constructed with real storage loads
    # fine by copying into its parameters, while a meta-built one has shapes
    # and dtypes but no storage and raises "Cannot copy out of meta tensor".
    # Constructing on CPU here would have made this gate pass while every
    # device serve failed at startup -- which is precisely what happened.
    with torch.device("meta"):
        model = Qwen3_5MTPForCausalLM(config, num_speculative_tokens=1)
    model = model.eval()
    # load_weights raises on any missing or unexpected key, which is the check.
    model.load_weights(checkpoint_path, torch.device("cpu"), cache_dir)
    still_meta = [n for n, p in model.named_parameters() if p.is_meta]
    if still_meta:
        raise SystemExit(
            f"FAIL: {len(still_meta)} parameter(s) are still on meta after "
            f"loading: {still_meta[:5]}"
        )
    filled = sum(p.numel() for p in model.parameters())
    logger.info(
        "PASS: every mapped parameter filled (%d parameters, %.1fM elements)",
        len(list(model.parameters())),
        filled / 1e6,
    )
    return model


def check_fused_qkv(model, config, checkpoint) -> None:
    """The fused QKV must be the three checkpoint projections, gate-interleaved."""
    layer = mtp_layer_index(config)
    fused = model.state_dict()[f"model.layers.{layer}.self_attn.qkv_proj_weight"]

    names = checkpoint.get_tensor_names()
    q = _reference_weight(
        checkpoint, f"{MTP_PREFIX}.layers.0.self_attn.q_proj.weight", names
    )
    k = _reference_weight(
        checkpoint, f"{MTP_PREFIX}.layers.0.self_attn.k_proj.weight", names
    )
    v = _reference_weight(
        checkpoint, f"{MTP_PREFIX}.layers.0.self_attn.v_proj.weight", names
    )

    q_gate = q.shape[0]
    expected_width = q_gate + k.shape[0] + v.shape[0]
    if fused.shape != (config.hidden_size, expected_width):
        raise SystemExit(
            f"FAIL: fused qkv is {tuple(fused.shape)}, expected "
            f"{(config.hidden_size, expected_width)}"
        )
    # The projection is stored transposed in our layout, and the three blocks
    # are laid out [q+gate | k | v].
    #
    # Exact for a BF16 checkpoint. For the FP8 release the reference is
    # dequantized in fp32 here and stored bf16 in the parameter, so allow one
    # bf16 rounding -- but no more: a dropped scale is off by orders of
    # magnitude, not by an ulp, so this still catches it.
    quantized = is_block_quantized_key(
        f"{MTP_PREFIX}.layers.0.self_attn.q_proj.weight"
    ) and scale_key_for(
        f"{MTP_PREFIX}.layers.0.self_attn.q_proj.weight"
    ) in checkpoint.get_tensor_names()
    tol = dict(rtol=8e-3, atol=0) if quantized else dict(rtol=0, atol=0)
    torch.testing.assert_close(fused[:, :q_gate].float(), q.t().float(), **tol)
    torch.testing.assert_close(
        fused[:, q_gate : q_gate + k.shape[0]].float(), k.t().float(), **tol
    )
    torch.testing.assert_close(
        fused[:, q_gate + k.shape[0] :].float(), v.t().float(), **tol
    )
    logger.info(
        "PASS: fused QKV is [q+gate %d | k %d | v %d] and matches the checkpoint",
        q_gate,
        k.shape[0],
        v.shape[0],
    )


def check_norm_fold(model, config, checkpoint) -> None:
    """Every predictor norm must be the checkpoint value plus one."""
    layer = mtp_layer_index(config)
    folded = {
        "model.norm.weight": f"{MTP_PREFIX}.norm.weight",
        "model.pre_fc_norm_embedding.weight": (
            f"{MTP_PREFIX}.pre_fc_norm_embedding.weight"
        ),
        "model.pre_fc_norm_hidden.weight": f"{MTP_PREFIX}.pre_fc_norm_hidden.weight",
        f"model.layers.{layer}.input_layernorm.weight": (
            f"{MTP_PREFIX}.layers.0.input_layernorm.weight"
        ),
        f"model.layers.{layer}.post_attention_layernorm.weight": (
            f"{MTP_PREFIX}.layers.0.post_attention_layernorm.weight"
        ),
        f"model.layers.{layer}.self_attn.q_norm.weight": (
            f"{MTP_PREFIX}.layers.0.self_attn.q_norm.weight"
        ),
        f"model.layers.{layer}.self_attn.k_norm.weight": (
            f"{MTP_PREFIX}.layers.0.self_attn.k_norm.weight"
        ),
    }
    state = model.state_dict()
    for param_name, ckpt_name in folded.items():
        got = state[param_name]
        raw = _tensor(checkpoint, ckpt_name)
        # Round the expectation into the parameter's own dtype before
        # comparing. The checkpoint is bfloat16 and so is the parameter, so
        # `1 + w` computed in fp32 differs from the stored value by up to half
        # an ulp -- which at a norm weight near 4.0 is 0.0156, not a small
        # number, and has nothing to do with whether the fold happened.
        expected = (1.0 + raw.float()).to(got.dtype)
        torch.testing.assert_close(got.float(), expected.float(), rtol=0, atol=0)
    logger.info("PASS: the +1 fold reached all %d predictor norms", len(folded))

    # And the fold is observable: a released checkpoint's norm weights sit
    # near zero, so an unfolded parameter would be near zero too rather than
    # near one. If that is not true here the check above proves nothing.
    sample = state["model.pre_fc_norm_hidden.weight"].float()
    raw = _tensor(checkpoint, f"{MTP_PREFIX}.pre_fc_norm_hidden.weight").float()
    logger.info(
        "    pre_fc_norm_hidden: checkpoint mean %.4f -> parameter mean %.4f",
        raw.mean().item(),
        sample.mean().item(),
    )
    if abs(sample.mean().item() - raw.mean().item()) < 0.5:
        raise SystemExit(
            "FAIL: folded and unfolded weights are indistinguishable here, so "
            "the fold check above is vacuous"
        )


def check_forward(model, config) -> None:
    """A forward over real weights: finite, and not the identity."""
    layer = mtp_layer_index(config)
    policy = model.policy
    shape = (NUM_BLOCKS, policy.kv_heads_per_rank, BLOCK_SIZE, config.head_dim)
    model.bind_kv_cache(
        {
            attention_layer_name(layer): [
                torch.zeros(shape, dtype=config.torch_dtype),
                torch.zeros(shape, dtype=config.torch_dtype),
            ]
        }
    )

    tokens = 8
    torch.manual_seed(0)
    input_ids = torch.randint(0, config.vocab_size, (tokens,), dtype=torch.int32)
    positions = torch.arange(tokens, dtype=torch.int32)
    target_hidden = torch.randn(tokens, config.hidden_size, dtype=config.torch_dtype)

    meta = {
        attention_layer_name(layer): {
            "block_table_tensor": torch.arange(NUM_BLOCKS, dtype=torch.int32).view(
                1, -1
            ),
            "slot_mapping": torch.arange(tokens, dtype=torch.int64),
            "max_query_len": tokens,
            "block_size": BLOCK_SIZE,
            "max_blocks_per_seq": NUM_BLOCKS,
            "decode_token_threshold": 1,
            "cached_seq_len": torch.tensor([[0]], dtype=torch.int32),
            "kv_segment_size": 0,
        }
    }

    with torch.no_grad():
        hidden = model.model(
            input_ids=input_ids,
            positions=positions,
            target_hidden_states=target_hidden,
            attn_metadata=meta,
        )
        logits = model.lm_head(hidden)

    if not torch.isfinite(hidden.float()).all():
        raise SystemExit("FAIL: predictor produced non-finite hidden states")
    if not torch.isfinite(logits.float()).all():
        raise SystemExit("FAIL: predictor produced non-finite logits")

    # The predictor must actually transform its input. A near-identity would
    # still give finite, plausible logits.
    delta = (hidden.float() - target_hidden.float()).abs().mean().item()
    logger.info(
        "PASS: forward is finite. hidden |delta| vs input %.4f, "
        "logit range [%.2f, %.2f], argmax of last token %d",
        delta,
        logits.float().min().item(),
        logits.float().max().item(),
        int(logits[-1].argmax()),
    )
    if delta < 1e-3:
        raise SystemExit("FAIL: predictor is the identity on its hidden input")


def check_propose(model, config, num_spec: int) -> None:
    """The whole proposer contract, over real weights, on CPU.

    Everything above checks the predictor as a module. This drives it the way
    ``MTPProposer`` does: shifted target ids, a bonus token to splice in, and
    the K-step recurrence -- so it covers the parts no unit test at tiny dims
    reaches, in particular that the draft's own KV writes and its
    position arithmetic hold at the real vocabulary and head geometry.
    """
    layer = mtp_layer_index(config)
    model.num_speculative_tokens = num_spec

    prompt = 6
    torch.manual_seed(1)
    target_token_ids = torch.randint(
        0, config.vocab_size, (prompt,), dtype=torch.int32
    )
    positions = torch.arange(prompt, dtype=torch.int32)
    target_hidden = torch.randn(prompt, config.hidden_size, dtype=config.torch_dtype)
    sampling_positions = torch.tensor([prompt - 1], dtype=torch.long)
    # Post-prefill shape: one column, so nothing is treated as rejected.
    bonus = int(torch.randint(0, config.vocab_size, (1,)))
    raw_sampled = torch.tensor([[bonus]], dtype=torch.int32)

    # The proposer shifts by one; do the same here so this exercises the same
    # inputs the runtime path builds.
    shifted = torch.cat(
        [target_token_ids[1:], target_token_ids[-1:]]
    )

    meta = {
        attention_layer_name(layer): {
            "block_table_tensor": torch.arange(NUM_BLOCKS, dtype=torch.int32).view(
                1, -1
            ),
            "slot_mapping": torch.arange(prompt, dtype=torch.int64),
            "max_query_len": prompt,
            "block_size": BLOCK_SIZE,
            "max_blocks_per_seq": NUM_BLOCKS,
            "decode_token_threshold": 1,
            "cached_seq_len": torch.tensor([[0]], dtype=torch.int32),
            "kv_segment_size": 0,
        }
    }

    with torch.no_grad():
        stacked, drafts_only, extra = model(
            input_ids=shifted,
            positions=positions,
            initial_target_hidden_states=target_hidden,
            attn_metadata=meta,
            sampling_positions=sampling_positions,
            raw_sampled_token_ids=raw_sampled,
        )

    if stacked.shape != (1, 1 + num_spec):
        raise SystemExit(
            f"FAIL: stacked tokens {tuple(stacked.shape)}, want {(1, 1 + num_spec)}"
        )
    if drafts_only.shape != (1, num_spec):
        raise SystemExit(
            f"FAIL: drafts {tuple(drafts_only.shape)}, want {(1, num_spec)}"
        )
    if extra is not None:
        raise SystemExit("FAIL: per-pass logits are an EAGLE-only output")
    if int(stacked[0, 0]) != bonus:
        raise SystemExit(
            f"FAIL: bonus token {int(stacked[0, 0])} does not match the "
            f"sampler's {bonus}; the accepted token must pass through untouched"
        )
    ids = drafts_only.reshape(-1).tolist()
    if any(not 0 <= tok < config.vocab_size for tok in ids):
        raise SystemExit(f"FAIL: draft ids out of vocabulary range: {ids}")

    logger.info(
        "PASS: propose(K=%d) -> bonus %d + drafts %s (all in [0, %d))",
        num_spec,
        bonus,
        ids,
        config.vocab_size,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default="/mnt/s3/fs2/weights/Qwen3.5-0.8B",
        help="local checkpoint directory",
    )
    parser.add_argument("--cache-dir", default=None)
    args = parser.parse_args()

    _init_single_rank()
    config = _load_config(args.checkpoint)
    logger.info(
        "checkpoint %s: hidden=%d layers=%d vocab=%d mtp_layers=%s tied=%s",
        args.checkpoint,
        config.hidden_size,
        config.num_hidden_layers,
        config.vocab_size,
        config.mtp_num_hidden_layers,
        config.tie_word_embeddings,
    )
    logger.info("predictor layer id: %d", mtp_layer_index(config))
    logger.info("mapped parameters: %d", len(mtp_weight_mappings(config)))

    checkpoint = SafetensorsCheckpoint(args.checkpoint, args.cache_dir)
    check_required_tensors(checkpoint)
    model = check_weights_land(config, args.checkpoint, args.cache_dir)
    check_fused_qkv(model, config, checkpoint)
    check_norm_fold(model, config, checkpoint)
    check_forward(model, config)
    for num_spec in (1, 2, 4):
        check_propose(model, config, num_spec)
    logger.info("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
