#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Coherence smoke check for Qwen2.5 on Neuron, with a token-level readout.

**This is not the accuracy gate.** Use ``run_logit_validation.py`` for that.

Greedy token agreement is the wrong pass/fail criterion, and an earlier version
of this script got it wrong. Per docs/model-dev/accuracy-debugging-guide.md,
BF16 arithmetic can legitimately flip a greedy top-1 token, so a shorter
matching prefix is the classic false alarm rather than evidence of a bug. On
Qwen2.5-0.5B the token prefixes diverge after 1-8 tokens while the *logit*
error ratio is ~1.0 -- numerical noise -- so a token-prefix gate would reject a
correct implementation.

What this script is still good for: confirming the model loads, compiles and
emits coherent, on-topic text on device, and showing the token-level picture
next to both HuggingFace references. It prints; it does not judge.

Greedy token IDs are shown rather than only text, because two different token
sequences can detokenize to the same string.

Usage:
    NEURON_VISIBLE_DEVICES=0,1 python run_device_gate.py \\
        --model /mnt/s3/fs2/weights/Qwen2.5-0.5B-Instruct --tp 2
"""

from __future__ import annotations

import argparse
import json
import os

import torch

# TorchNeuron Native must register its PrivateUse1 device before vLLM resolves
# the active platform.
import vllm_neuron  # noqa: F401
import vllm.platforms as _vllm_platforms

if not _vllm_platforms.current_platform.device_type:
    _vllm_platforms._current_platform = None

from vllm import LLM, SamplingParams  # noqa: E402

PROMPTS = [
    "The capital of France is",
    "Write one sentence about the ocean:",
    "Q: What is 12 times 12?\nA:",
    "Once upon a time, in a small village by the sea,",
]


def hf_greedy(model_path: str, prompts, max_tokens: int, dtype: torch.dtype):
    """Greedy continuation token IDs from HuggingFace on CPU."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype).eval()

    out = []
    for prompt in prompts:
        ids = tokenizer(prompt, return_tensors="pt").input_ids
        with torch.no_grad():
            generated = model.generate(
                ids,
                max_new_tokens=max_tokens,
                do_sample=False,
                num_beams=1,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )
        out.append(generated[0, ids.shape[1] :].tolist())
    del model
    return out


def neuron_greedy(model_path: str, prompts, max_tokens: int, tp: int, ctx: int):
    """Greedy continuation token IDs from the real vLLM engine on Neuron."""
    blocks = (ctx + 31) // 32 + 1
    llm = LLM(
        model=model_path,
        tensor_parallel_size=tp,
        max_model_len=ctx,
        max_num_seqs=1,
        max_num_batched_tokens=ctx,
        block_size=32,
        num_gpu_blocks_override=blocks,
        gpu_memory_utilization=0.45,
        enable_prefix_caching=False,
        # Async scheduling requires on-device sampling; this gate samples on
        # the host so the token IDs are comparable with HuggingFace's.
        async_scheduling=False,
        additional_config={
            "neuron_config": {
                "quantization": "bf16",
                "on_device_sampling_config": None,
                "num_batched_tokens_buckets": [ctx],
                "num_seqs_buckets": [1],
            }
        },
    )
    sampling = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    results = llm.generate(prompts, sampling)
    return (
        [list(r.outputs[0].token_ids) for r in results],
        [r.outputs[0].text for r in results],
    )


def agreement(a, b):
    """Length of the matching prefix, and the reference length, per prompt."""
    rows = []
    for x, y in zip(a, b):
        common = 0
        for i, j in zip(x, y):
            if i != j:
                break
            common += 1
        rows.append((common, min(len(x), len(y))))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--ctx", type=int, default=4096)
    parser.add_argument("--max-tokens", type=int, default=24)
    parser.add_argument("--out", default=None, help="write the report as JSON")
    args = parser.parse_args()

    if not os.environ.get("NEURON_VISIBLE_DEVICES"):
        parser.error(
            "set NEURON_VISIBLE_DEVICES to the logical core IDs to use "
            f"(exactly {args.tp} of them), so this cannot wander onto a core "
            "that is already serving a model"
        )

    print("== HuggingFace FP32 ==", flush=True)
    fp32 = hf_greedy(args.model, PROMPTS, args.max_tokens, torch.float32)
    print("== HuggingFace BF16 ==", flush=True)
    bf16 = hf_greedy(args.model, PROMPTS, args.max_tokens, torch.bfloat16)
    print("== Neuron BF16 ==", flush=True)
    neuron, texts = neuron_greedy(
        args.model, PROMPTS, args.max_tokens, args.tp, args.ctx
    )

    report = {
        "model": args.model,
        "tp": args.tp,
        "max_tokens": args.max_tokens,
        "prompts": [],
    }
    for i, prompt in enumerate(PROMPTS):
        vs_bf16 = agreement([neuron[i]], [bf16[i]])[0]
        vs_fp32 = agreement([neuron[i]], [fp32[i]])[0]
        ref_gap = agreement([bf16[i]], [fp32[i]])[0]
        report["prompts"].append(
            {
                "prompt": prompt,
                "neuron_text": texts[i],
                "neuron_vs_hf_bf16_prefix": vs_bf16,
                "neuron_vs_hf_fp32_prefix": vs_fp32,
                "hf_bf16_vs_hf_fp32_prefix": ref_gap,
                "neuron_tokens": neuron[i],
                "hf_bf16_tokens": bf16[i],
                "hf_fp32_tokens": fp32[i],
            }
        )
        print(
            f"[{i}] {prompt!r}\n"
            f"    neuron  : {texts[i]!r}\n"
            f"    match vs HF-BF16 {vs_bf16[0]}/{vs_bf16[1]} tokens, "
            f"vs HF-FP32 {vs_fp32[0]}/{vs_fp32[1]}; "
            f"HF-BF16 vs HF-FP32 {ref_gap[0]}/{ref_gap[1]}",
            flush=True,
        )

    if args.out:
        with open(args.out, "w") as handle:
            json.dump(report, handle, indent=2)
        print(f"wrote {args.out}")

    # Deliberately no pass/fail on token agreement -- see the module docstring.
    # Divergence here is expected under BF16 and is not, on its own, a defect.
    print(
        "\nInformational only. Shorter matching prefixes are expected under "
        "BF16 and are not a failure; run tools/qwen2/run_logit_validation.py "
        "for the accuracy gate."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
