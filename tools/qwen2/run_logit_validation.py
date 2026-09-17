#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Three-way logit validation for Qwen2.5: FP32 baseline / BF16 expected / Neuron.

This is ``examples/vllm_neuron/accuracy/run_logit_validation_offline.py`` with
one change: **host sampling** (``on_device_sampling_config: None``) instead of
on-device sampling.

Why: with on-device sampling the sampler reaches
``vllm_neuron/functional/topk.py::_can_use_nki_topk``, which calls
``torch_to_nki_dtype`` without importing it, and graph extraction dies with
"failed to find name `torch_to_nki_dtype` in frame's builtins". That is a
pre-existing defect in shared sampling code, unrelated to Qwen2 -- fixing it is
outside this change's scope. Host sampling returns the same raw logits and
avoids the path entirely.

Comparing tokens is the wrong instrument here: per
docs/model-dev/accuracy-debugging-guide.md, BF16 arithmetic can legitimately
flip a greedy top-1 token, so token divergence alone is the classic false
alarm. The question is the *ratio* -- is the Neuron-vs-FP32 error comparable to
the BF16-vs-FP32 error (numerical noise), or much larger (a real bug)?

Usage:
    NEURON_VISIBLE_DEVICES=0 python run_logit_validation.py \\
        --model /mnt/s3/fs2/weights/Qwen2.5-0.5B-Instruct --tp-size 1
"""

import argparse
import gc
import os
from typing import List

import torch

# Import vllm BEFORE transformers to avoid Neuron class double-registration.
from vllm import LLM, SamplingParams  # noqa: E402

from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from vllm_neuron.accuracy.logit_validation import (  # noqa: E402
    multi_prompt_logit_validation,
)

SEQUENCE_LENGTH = 16
TARGET_DTYPE = torch.bfloat16

PROMPTS = [
    "I am gonna keep counting forever, 1 2 3 4 5",
    "The capital of France is",
    "In machine learning, a neural network",
]


def compute_goldens(model_checkpoint, target_dtype, output_length, prompts):
    """FP32 baseline (autoregressive) + BF16 expected (teacher-forced) on CPU."""
    tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    input_ids_list = []
    fp32_logits_list = []
    dtype_logits_list = []

    fp32_model = AutoModelForCausalLM.from_pretrained(
        model_checkpoint, dtype=torch.float32, device_map="cpu"
    ).eval()

    for prompt in prompts:
        input_ids = tokenizer([prompt], return_tensors="pt", padding=True)["input_ids"]
        input_ids_list.append(input_ids.tolist())

        all_logits = []
        current = input_ids.clone()
        with torch.inference_mode():
            for _ in range(output_length):
                next_logits = fp32_model(current, return_dict=True).logits[:, -1, :]
                all_logits.append(next_logits)
                current = torch.cat(
                    [current, torch.argmax(next_logits, dim=-1, keepdim=True)], dim=1
                )
        fp32_logits_list.append(torch.stack(all_logits, dim=0))

    del fp32_model
    gc.collect()

    dtype_model = AutoModelForCausalLM.from_pretrained(
        model_checkpoint, dtype=target_dtype, device_map="cpu"
    ).eval()

    for i, prompt in enumerate(prompts):
        input_ids = tokenizer([prompt], return_tensors="pt", padding=True)["input_ids"]
        teacher_seq = fp32_logits_list[i].argmax(dim=2)

        all_logits = []
        current = input_ids.clone()
        with torch.inference_mode():
            for step in range(teacher_seq.shape[0]):
                all_logits.append(
                    dtype_model(current, return_dict=True).logits[:, -1, :].float()
                )
                current = torch.cat([current, teacher_seq[step].unsqueeze(1)], dim=1)
        dtype_logits_list.append(torch.stack(all_logits, dim=0))

    del dtype_model
    gc.collect()

    return {
        "input_ids": input_ids_list,
        "fp32_logits": fp32_logits_list,
        "dtype_logits": dtype_logits_list,
    }


def create_generate_fn(llm: LLM, output_length: int):
    model_vocab_size = llm.get_tokenizer().vocab_size

    def generate_fn(input_ids: List[List[int]]) -> torch.Tensor:
        sampling_params = SamplingParams(
            temperature=0,
            max_tokens=output_length,
            logprobs=model_vocab_size,
            detokenize=False,
        )
        prompts = [{"prompt_token_ids": ids} for ids in input_ids]
        outputs = llm.generate(prompts, sampling_params)

        batch_logits = []
        for output in outputs:
            sequence_logits = []
            for completion in output.outputs:
                if not completion.logprobs:
                    continue
                for logprob_dict in completion.logprobs:
                    actual_max_id = max(logprob_dict.keys())
                    token_tensor = torch.full(
                        (max(model_vocab_size, actual_max_id + 1),), -float("inf")
                    )
                    for tid, lp in logprob_dict.items():
                        token_tensor[tid] = lp.logprob
                    sequence_logits.append(token_tensor)
            if sequence_logits:
                batch_logits.append(torch.stack(sequence_logits, dim=0))

        return torch.stack(batch_logits, dim=1)

    return generate_fn


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--num-batched-tokens", type=int, default=2048)
    parser.add_argument("--max-num-seqs", type=int, default=1)
    args = parser.parse_args()

    if not os.environ.get("NEURON_VISIBLE_DEVICES"):
        parser.error("set NEURON_VISIBLE_DEVICES to the logical core IDs to use")

    print("=" * 60)
    print("QWEN2.5 THREE-WAY LOGIT VALIDATION (offline, host sampling)")
    print("=" * 60)

    goldens = compute_goldens(args.model, TARGET_DTYPE, SEQUENCE_LENGTH, PROMPTS)

    blocks = (args.max_model_len + 31) // 32 * args.max_num_seqs + 1
    llm = LLM(
        model=args.model,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.num_batched_tokens,
        tensor_parallel_size=args.tp_size,
        max_num_seqs=args.max_num_seqs,
        block_size=32,
        num_gpu_blocks_override=blocks,
        gpu_memory_utilization=0.45,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        enable_prefix_caching=False,
        async_scheduling=False,
        additional_config={
            "neuron_config": {
                "quantization": "bf16",
                # Host sampling -- see the module docstring.
                "on_device_sampling_config": None,
                "num_batched_tokens_buckets": [args.num_batched_tokens],
                "num_seqs_buckets": [args.max_num_seqs],
            }
        },
    )

    generate_fn = create_generate_fn(llm, SEQUENCE_LENGTH)
    prompts_input_ids = [
        [list(ids) for ids in prompt] for prompt in goldens["input_ids"]
    ]

    result = multi_prompt_logit_validation(
        prompts_input_ids=prompts_input_ids,
        generate_fn=generate_fn,
        prompts_expected_logits=goldens["dtype_logits"],
        prompts_baseline_logits=goldens["fp32_logits"],
        colorize=True,
    )

    print(f"\nMulti-prompt validation: {'PASSED' if result.passed else 'FAILED'}")
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
