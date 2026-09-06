# SPDX-License-Identifier: Apache-2.0
"""A tiny, deterministic GPT-OSS BF16 checkpoint, written to disk.

Pipeline parallelism has to be checked against a *real* model run, not a stand-in:
the questions it raises -- does stage 2 load stage 2's weights, does a stage
starting on an odd global layer still slide the window on the even ones, does the
KV cache vLLM allocated line up with the layers the stage actually built -- are
all questions about the production load-and-run path. A published GPT-OSS
checkpoint is far too large to compile for a test, so this builds the smallest
one that still has every structural feature that matters:

* more than one decoder layer, so there is somewhere to cut;
* alternating sliding-window and full attention, so a cut on an odd boundary
  changes which mask each stage's first layer needs;
* grouped-query attention with fewer KV heads than Q heads;
* a real MoE block with a router, expert biases, and attention sinks.

The tensor names and layouts are HuggingFace's, because the loader under test is
the production one in ``model_bf16.py``; anything else would test a fiction.
Weights are drawn from a fixed seed, so two runs of the generator produce
byte-identical files and any two runs of the model are comparable.

Note the checkpoint is written at the model's *unpadded* sizes. GPT-OSS on Neuron
pads hidden and intermediate to 3072 at load time, so a 128-wide checkpoint still
produces 3072-wide runtime tensors -- which is why "tiny" here means tiny on
disk, not tiny in HBM.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

#: Deliberately small, but never degenerate. Eight layers divide evenly by
#: 1, 2 and 4 stages, and divide *unevenly* by 3 -- so the same checkpoint
#: exercises both the even partition and the remainder-to-the-front rule.
TINY_CONFIG = dict(
    vocab_size=512,
    hidden_size=128,
    intermediate_size=128,
    num_hidden_layers=8,
    num_attention_heads=8,
    num_key_value_heads=2,
    # 64, not something smaller. The decode attention kernel validates
    # d_head in {64, 128} (NCC_INKI016), and it only reaches that validation on
    # the fused-RoPE path a tensor-parallel rank takes -- so a narrower head
    # would run fine at TP=1 and fail the moment a stage had TP>1 inside it.
    # Costs nothing at runtime: hidden is padded to 3072 either way.
    head_dim=64,
    # More experts than the router picks, mirroring real GPT-OSS (32 experts,
    # top-4). Equal counts would route every token to every expert, and the
    # decode MoE then takes its "all experts loaded" branch -- a different
    # kernel path from the one a real deployment runs.
    num_local_experts=4,
    num_experts_per_tok=2,
    sliding_window=32,
    max_position_embeddings=512,
    rms_norm_eps=1e-6,
    attention_bias=True,
    tie_word_embeddings=False,
    hidden_act="silu",
    initializer_range=0.02,
    # Real GPT-OSS uses YaRN. transformers validates the full key set, and the
    # Neuron rotary embedding reads factor / beta_fast / beta_slow /
    # original_max_position_embeddings, so all of them are spelled out.
    rope_parameters={
        "rope_type": "yarn",
        "rope_theta": 10000.0,
        "factor": 4.0,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "original_max_position_embeddings": 128,
        "truncate": False,
    },
    pad_token_id=0,
    bos_token_id=1,
    eos_token_id=2,
)


def _rand(gen: torch.Generator, *shape: int, scale: float = 0.05) -> torch.Tensor:
    """Small-magnitude bf16 weights.

    The scale matters: at bf16's ~3 decimal digits, a badly conditioned random
    stack saturates into all-same-argmax logits within a couple of layers, and
    a comparison between two runs would then pass no matter what the pipeline
    did. Keeping activations near unit scale keeps the logits discriminating.
    """
    return (torch.randn(*shape, generator=gen, dtype=torch.float32) * scale).to(
        torch.bfloat16
    )


def build_tiny_gpt_oss_state_dict(seed: int = 0) -> dict[str, torch.Tensor]:
    """Return the HuggingFace-named tensors of a tiny GPT-OSS BF16 model."""
    cfg = TINY_CONFIG
    gen = torch.Generator().manual_seed(seed)

    hidden = cfg["hidden_size"]
    inter = cfg["intermediate_size"]
    experts = cfg["num_local_experts"]
    head_dim = cfg["head_dim"]
    q_dim = cfg["num_attention_heads"] * head_dim
    kv_dim = cfg["num_key_value_heads"] * head_dim

    state: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": _rand(gen, cfg["vocab_size"], hidden),
        "model.norm.weight": torch.ones(hidden, dtype=torch.bfloat16),
        "lm_head.weight": _rand(gen, cfg["vocab_size"], hidden),
    }

    for i in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{i}"
        # Norms start at 1.0 plus a small perturbation: a norm weight drawn
        # from N(0, 0.05) would scale activations to nearly nothing.
        state[f"{p}.input_layernorm.weight"] = (
            torch.ones(hidden, dtype=torch.bfloat16) + _rand(gen, hidden, scale=0.01)
        )
        state[f"{p}.post_attention_layernorm.weight"] = (
            torch.ones(hidden, dtype=torch.bfloat16) + _rand(gen, hidden, scale=0.01)
        )

        # Attention: HF stores [out_features, in_features].
        state[f"{p}.self_attn.q_proj.weight"] = _rand(gen, q_dim, hidden)
        state[f"{p}.self_attn.k_proj.weight"] = _rand(gen, kv_dim, hidden)
        state[f"{p}.self_attn.v_proj.weight"] = _rand(gen, kv_dim, hidden)
        state[f"{p}.self_attn.q_proj.bias"] = _rand(gen, q_dim)
        state[f"{p}.self_attn.k_proj.bias"] = _rand(gen, kv_dim)
        state[f"{p}.self_attn.v_proj.bias"] = _rand(gen, kv_dim)
        # o_proj is stored [hidden, out] and sharded on dim 1 by the loader.
        state[f"{p}.self_attn.o_proj.weight"] = _rand(gen, hidden, q_dim)
        state[f"{p}.self_attn.o_proj.bias"] = _rand(gen, hidden)
        # Sinks are per Q head and read as float32.
        state[f"{p}.self_attn.sinks"] = torch.randn(
            cfg["num_attention_heads"], generator=gen, dtype=torch.float32
        )

        # MoE. gate_up is interleaved [gate0, up0, gate1, up1, ...] on the last
        # dim, which is the layout the production loader de-interleaves.
        state[f"{p}.mlp.router.weight"] = _rand(gen, experts, hidden)
        state[f"{p}.mlp.router.bias"] = _rand(gen, experts)
        state[f"{p}.mlp.experts.gate_up_proj"] = _rand(gen, experts, hidden, inter * 2)
        state[f"{p}.mlp.experts.gate_up_proj_bias"] = _rand(gen, experts, inter * 2)
        state[f"{p}.mlp.experts.down_proj"] = _rand(gen, experts, inter, hidden)
        state[f"{p}.mlp.experts.down_proj_bias"] = _rand(gen, experts, hidden)

    return state


def write_tiny_gpt_oss_checkpoint(path: str | Path, seed: int = 0) -> Path:
    """Write config.json + model.safetensors for a tiny GPT-OSS BF16 model.

    Returns the directory, ready to be passed as a vLLM ``model=``.
    """
    from safetensors.torch import save_file

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)

    config = dict(TINY_CONFIG)
    config["architectures"] = ["GptOssForCausalLM"]
    config["model_type"] = "gpt_oss"
    config["dtype"] = "bfloat16"
    # GPT-OSS alternates sliding-window and full attention starting at layer 0.
    # Spelling it out keeps the fixture honest about the property the pipeline
    # boundary tests depend on.
    config["layer_types"] = [
        "sliding_attention" if i % 2 == 0 else "full_attention"
        for i in range(config["num_hidden_layers"])
    ]
    (path / "config.json").write_text(json.dumps(config, indent=2))

    state = build_tiny_gpt_oss_state_dict(seed)
    save_file(state, str(path / "model.safetensors"), metadata={"format": "pt"})

    # A tokenizer the engine can load without reaching the network. The model
    # is fed token IDs directly, so the vocabulary only has to exist and be the
    # right size.
    _write_stub_tokenizer(path, config["vocab_size"])
    return path


def _write_stub_tokenizer(path: Path, vocab_size: int) -> None:
    """Write a minimal byte-level BPE tokenizer with no merges.

    Enough for the engine to construct; generation in these tests is driven by
    explicit prompt token IDs, never by text, so the mapping itself is
    irrelevant as long as the size matches the model's embedding table.
    """
    vocab = {f"<{i}>": i for i in range(vocab_size)}
    tokenizer = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [],
        "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": None,
        "decoder": None,
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": "<0>",
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "vocab": vocab,
            "merges": [],
        },
    }
    (path / "tokenizer.json").write_text(json.dumps(tokenizer))
    (path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "bos_token": "<1>",
                "eos_token": "<2>",
                "pad_token": "<0>",
                "model_max_length": TINY_CONFIG["max_position_embeddings"],
            }
        )
    )


if __name__ == "__main__":  # pragma: no cover - developer convenience
    import sys

    target = sys.argv[1] if len(sys.argv) > 1 else "/tmp/tiny-gpt-oss"
    print(write_tiny_gpt_oss_checkpoint(target))
