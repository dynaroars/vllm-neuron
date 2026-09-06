# SPDX-License-Identifier: Apache-2.0
"""Run the tiny GPT-OSS model at one pipeline degree and record what it emits.

A separate module, not a test, because each configuration has to run in its own
process: vLLM's parallel state, the Neuron runtime and the pipeline stage
descriptor are all process-wide and installed once. The test spawns this twice
and compares the two JSON files.

Also runnable by hand while developing:

    python -m test.vllm_neuron.pipeline_equivalence_case \\
        --model /tmp/tiny-gpt-oss --pp 4 --out /tmp/pp4.json
"""

from __future__ import annotations

import argparse
import json
import sys

#: Fixed prompt token IDs. The comparison is about the model's arithmetic, so
#: the requests are fed as IDs and never touch the tokenizer. Two of them, of
#: the same length, so a single prefill bucket covers both and the batch has
#: more than one row to keep in order.
PROMPTS = [
    [1, 17, 42, 99, 7, 250, 13, 64],
    [1, 5, 5, 5, 200, 201, 202, 203],
]

MAX_TOKENS = 8

#: Small enough that the pool is a handful of megabytes, and identical for
#: every pipeline degree.
#:
#: Left to the memory heuristic the two configurations would not be comparable:
#: a PP stage holds fewer layers per KV group, so the same byte budget turns
#: into far more blocks concentrated in far fewer tensors. Pinning the count
#: makes PP=1 and PP=N allocate the same pool, which is what a numerical
#: comparison needs, and keeps the run within a single device's HBM.
NUM_GPU_BLOCKS = 512


def run_case(
    model: str,
    pipeline_parallel_size: int,
    tensor_parallel_size: int = 1,
    layer_counts: list[int] | None = None,
    max_tokens: int = MAX_TOKENS,
    on_device_sampling: bool = False,
) -> dict:
    """Generate greedily from the fixed prompts and return the token IDs.

    ``on_device_sampling`` selects which of the two sampling paths runs. The
    default is host sampling, so a comparison is about the logits the pipeline
    produced and nothing else; the on-device sampler is the plugin's own
    default and lives only on the last stage, so it is worth comparing too.
    """
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    neuron_config: dict = {"quantization": "bf16"}
    if on_device_sampling:
        # all_greedy so the device sampler is deterministic and comparable to
        # the host path's temperature-0 argmax.
        neuron_config["on_device_sampling_config"] = {"all_greedy": True}
    else:
        neuron_config["on_device_sampling_config"] = None
    if layer_counts:
        neuron_config["pipeline_layer_counts"] = layer_counts

    llm = LLM(
        model=model,
        tokenizer=model,
        tensor_parallel_size=tensor_parallel_size,
        pipeline_parallel_size=pipeline_parallel_size,
        max_model_len=256,
        max_num_seqs=1,
        max_num_batched_tokens=256,
        block_size=32,
        async_scheduling=False,
        enable_prefix_caching=False,
        num_gpu_blocks_override=NUM_GPU_BLOCKS,
        additional_config={"neuron_config": neuron_config},
    )

    outputs = llm.generate(
        [TokensPrompt(prompt_token_ids=list(p)) for p in PROMPTS],
        SamplingParams(temperature=0.0, max_tokens=max_tokens, seed=0),
    )
    return {
        "pp": pipeline_parallel_size,
        "tp": tensor_parallel_size,
        "layer_counts": layer_counts,
        "on_device_sampling": on_device_sampling,
        "prompts": [list(o.prompt_token_ids) for o in outputs],
        "generations": [list(o.outputs[0].token_ids) for o in outputs],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--pp", type=int, default=1)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument(
        "--layer-counts",
        default="",
        help="comma-separated explicit partition, e.g. '3,2,2,1'",
    )
    parser.add_argument(
        "--on-device-sampling",
        action="store_true",
        help="sample on the Neuron device instead of on the host",
    )
    args = parser.parse_args(argv)

    layer_counts = (
        [int(x) for x in args.layer_counts.split(",")] if args.layer_counts else None
    )
    result = run_case(
        model=args.model,
        pipeline_parallel_size=args.pp,
        tensor_parallel_size=args.tp,
        layer_counts=layer_counts,
        max_tokens=args.max_tokens,
        on_device_sampling=args.on_device_sampling,
    )
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print("PIPELINE_CASE_OK", json.dumps(result["generations"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
