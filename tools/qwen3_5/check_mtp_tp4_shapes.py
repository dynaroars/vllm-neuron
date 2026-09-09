# SPDX-License-Identifier: Apache-2.0
"""Does the MTP predictor shard at TP=4? Answered without a device.

A TP=4 serve costs a cold compile to find out, and the two ways it can fail
are both resolvable on paper: an indivisible head count, or a fused projection
width the kernel refuses (the 27B's QKV at TP=4 was exactly that -- 3584 did
not fit SBUF, and 3072 compiled and returned garbage).

Run before spending a compile:

    PATH=/home/ubuntu/.venv-torch-neuronx-dev/bin:$PATH \\
      python tools/qwen3_5/check_mtp_tp4_shapes.py \\
      --checkpoint /mnt/s3/fs2/weights/Qwen3.5-0.8B --tp 4
"""

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from vllm_neuron.model.qwen3_5.config import Qwen3_5TextConfig  # noqa: E402
from vllm_neuron.model.qwen3_5.model import _MAX_FUSED_QKV_WIDTH, _qkv_chunks  # noqa: E402
from vllm_neuron.model.qwen3_5.mtp import mtp_layer_index  # noqa: E402
from vllm_neuron.model.qwen3_5.parallel import resolve_sharding  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="/mnt/s3/fs2/weights/Qwen3.5-0.8B")
    parser.add_argument("--tp", type=int, default=4)
    args = parser.parse_args()

    with open(pathlib.Path(args.checkpoint) / "config.json") as f:
        config = Qwen3_5TextConfig.from_configs(json.load(f))

    print(f"checkpoint {args.checkpoint}")
    print(
        f"  hidden={config.hidden_size} heads={config.num_attention_heads} "
        f"kv_heads={config.num_key_value_heads} head_dim={config.head_dim}"
    )
    print(
        f"  gdn key_heads={config.linear_num_key_heads} "
        f"value_heads={config.linear_num_value_heads} conv_dim={config.conv_dim}"
    )

    # vLLM's own gate runs before anything here, so state it.
    if config.num_attention_heads % args.tp:
        raise SystemExit(
            f"FAIL: vLLM requires num_attention_heads ({config.num_attention_heads}) "
            f"% tp ({args.tp}) == 0"
        )
    print(f"PASS: {config.num_attention_heads} attention heads divide tp={args.tp}")

    policy = resolve_sharding(config, args.tp)
    print(
        f"PASS: sharding resolves -- q/rank={policy.q_heads_per_rank} "
        f"kv/rank={policy.kv_heads_per_rank} kv_replicas={policy.num_kv_replicas} "
        f"v_heads/rank={policy.v_heads_per_rank} v_dim/rank={policy.v_dim_per_rank} "
        f"conv_dim/rank={policy.conv_dim_per_rank}"
    )

    # The predictor's layer is an ordinary full-attention layer, so its fused
    # QKV width is the target's -- and the 27B at TP=4 is precisely where that
    # width stopped compiling.
    q_gate = policy.q_heads_per_rank * 2 * config.head_dim
    kv = policy.kv_heads_per_rank * config.head_dim
    fused = q_gate + 2 * kv
    chunks = _qkv_chunks(fused)
    print(
        f"PASS: MTP layer {mtp_layer_index(config)} fused QKV width {fused} "
        f"(q+gate {q_gate} | k {kv} | v {kv}) -> {len(chunks)} call(s) {chunks}"
    )
    if fused > _MAX_FUSED_QKV_WIDTH and len(chunks) == 1:
        raise SystemExit(
            f"FAIL: width {fused} exceeds the verified {_MAX_FUSED_QKV_WIDTH} "
            "but was not split"
        )
    for start, stop in chunks:
        width = stop - start
        if width > _MAX_FUSED_QKV_WIDTH:
            raise SystemExit(
                f"FAIL: chunk width {width} exceeds the verified "
                f"{_MAX_FUSED_QKV_WIDTH}"
            )

    # The fusion projection is the one MTP-specific sharded weight.
    if config.hidden_size % args.tp:
        raise SystemExit(
            f"FAIL: mtp.fc shards its output over tp, and hidden_size "
            f"{config.hidden_size} % {args.tp} != 0"
        )
    print(
        f"PASS: mtp.fc [{config.hidden_size}, {2 * config.hidden_size}] shards to "
        f"[{config.hidden_size // args.tp}, {2 * config.hidden_size}] per rank"
    )

    if config.vocab_size % args.tp:
        raise SystemExit(
            f"FAIL: lm_head shards its vocabulary, and {config.vocab_size} "
            f"% {args.tp} != 0"
        )
    print(
        f"PASS: lm_head vocabulary {config.vocab_size} shards to "
        f"{config.vocab_size // args.tp} per rank"
    )
    print(f"ALL CHECKS PASSED for tp={args.tp}")


if __name__ == "__main__":
    main()
