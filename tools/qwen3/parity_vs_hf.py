# SPDX-License-Identifier: Apache-2.0
"""Token-level parity for the Qwen3 dense model against HuggingFace.

Upstream vLLM's ``qwen3.py`` cannot be the reference here: it is built from
vLLM's CUDA-side layer abstractions, and its CPU engine needs ``vllm._C``,
which the Neuron install does not ship. HuggingFace's own ``Qwen3ForCausalLM``
is the definition upstream implements against, so it is the reference used.

Two things matter for reading the result:

*Compare teacher-forced, not free-running.* In free generation a single
near-tie sends the two runs down different continuations and every token after
it is incomparable -- one tie reads as 22 "wrong" tokens. Teacher forcing pins
both sides to the same sequence and asks what each would pick at every
position.

*Compare against the noise floor, not against 100%.* bf16 argmax depends on
summation order, so the reference disagrees with *itself* when the same
position is computed from a full-sequence forward versus from its own prefix.
Measure that first; it is what parity should be judged against.

Usage (CPU mode, no device needed)::

    export VLLM_NEURON_SRC=$PWD            # test this checkout
    export VLLM_NEURON_CPU_MODE=1 VLLM_ENABLE_V1_MULTIPROCESSING=0
    python tools/qwen3/parity_vs_hf.py hf-full   out/hf_full.json
    python tools/qwen3/parity_vs_hf.py hf-prefix out/hf_prefix.json
    python tools/qwen3/parity_vs_hf.py neuron    out/neuron.json
    python tools/qwen3/parity_vs_hf.py compare   out/hf_full.json \\
        out/hf_prefix.json out/neuron.json
"""

import json
import os
import sys

# Import vllm_neuron from the checkout under test rather than whatever the
# editable install points at; this script may run from outside the repo.
_SRC = os.environ.get("VLLM_NEURON_SRC")
if _SRC and _SRC not in sys.path:
    sys.path.insert(0, _SRC)

MODEL = os.environ.get("QWEN3_CHECKPOINT", "/mnt/s3/fs2/weights/Qwen3-0.6B")
MAX_MODEL_LEN = 512

TEXT = (
    "The capital of France is Paris, and the capital of Germany is Berlin. "
    "In mathematics, the sum of two and two is four, while the product of "
    "three and three is nine. Python is a programming language created by "
    "Guido van Rossum. A function that computes the nth Fibonacci number can "
    "be written recursively, though an iterative version is faster. "
    "Once upon a time, in a small village by the sea, there was a young girl "
    "who loved to read books about distant lands and the people who lived "
    "there. Every morning she would walk along the shore, collecting shells "
    "and watching the fishing boats return with their catch. The weather in "
    "the mountains changes quickly, so hikers should carry warm clothing "
    "even in summer months when the valleys are hot and dry."
)


def _token_ids():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL)(TEXT).input_ids


def _hf_model():
    import torch
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).eval()


def hf_full(ids):
    """Every position from one forward over the whole sequence."""
    import torch

    model = _hf_model()
    with torch.no_grad():
        logits = model(torch.tensor([ids])).logits[0]
    # Position i predicts token i+1; shift so index i is the pick *at* i.
    return [None] + logits.argmax(dim=-1).tolist()[:-1]


def hf_prefix(ids):
    """Every position from its own prefix -- the path the engine takes."""
    import torch

    model = _hf_model()
    picks = [None]
    with torch.no_grad():
        for i in range(1, len(ids)):
            picks.append(int(model(torch.tensor([ids[:i]])).logits[0, -1].argmax()))
    return picks


def neuron(ids):
    """Every position from its own prefix, through the production engine."""
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    if os.environ.get("VLLM_NEURON_CPU_MODE") == "1":
        # CPU mode still asks for the "cpu:gloo,neuron:neuron" collective
        # backend, and building the neuron half calls torch_neuronx._lazy_init
        # -> NRT init, which fails outright when the device is busy. There are
        # no Neuron collectives to make on CPU.
        import vllm_neuron.envs as vn_envs

        vn_envs.get_dist_backend = lambda: "gloo"

    max_seqs = 4
    extra = {}
    if os.environ.get("VLLM_NEURON_CPU_MODE") == "1":
        # Run eagerly instead of through neuronx-cc, and cap the block pool,
        # which CPU mode otherwise sizes for the whole 96 GB device.
        extra = {"enforce_eager": True, "num_gpu_blocks_override": 256}

    llm = LLM(
        model=MODEL,
        enable_prefix_caching=False,
        max_model_len=MAX_MODEL_LEN,
        max_num_seqs=max_seqs,
        tensor_parallel_size=int(os.environ.get("QWEN3_TP", "1")),
        additional_config={
            "neuron_config": {
                "on_device_sampling_config": {"all_greedy": "true"},
                "num_batched_tokens_buckets": [MAX_MODEL_LEN],
                "num_seqs_buckets": [max_seqs],
            }
        },
        **extra,
    )
    prompts = [TokensPrompt(prompt_token_ids=ids[:i]) for i in range(1, len(ids))]
    outs = llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0.0))
    return [None] + [out.outputs[0].token_ids[0] for out in outs]


def _agree(a, b, ids, label, tok):
    compared = agree = 0
    diffs = []
    for i in range(1, min(len(a), len(b))):
        if a[i] is None or b[i] is None:
            continue
        compared += 1
        if a[i] == b[i]:
            agree += 1
        else:
            diffs.append(i)
    print(f"{label:<44} {agree}/{compared}  ({100.0 * agree / compared:.2f}%)")
    for i in diffs:
        print(
            f"      pos {i:>3}: after {tok.decode(ids[max(0, i - 6) : i])!r}"
            f"  -> {tok.decode([a[i]])!r} vs {tok.decode([b[i]])!r}"
        )
    return agree, compared


def compare(full_path, prefix_path, neuron_path):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    full = json.load(open(full_path))
    pre = json.load(open(prefix_path))
    neu = json.load(open(neuron_path))
    ids = full["token_ids"]
    assert ids == pre["token_ids"] == neu["token_ids"], "runs saw different tokens"

    print(f"{MODEL}, bf16, {len(ids) - 1} teacher-forced positions\n")
    print("NOISE FLOOR -- the reference against itself, computed two ways:")
    _, n = _agree(full["argmax"], pre["argmax"], ids, "  HF full-sequence vs HF per-prefix", tok)
    print("\nUNDER TEST -- both sides computed per-prefix:")
    hit, _ = _agree(pre["argmax"], neu["argmax"], ids, "  HF per-prefix vs vllm-neuron", tok)
    print(
        "\nParity is 'at or above the noise floor', not '100%': a bf16 argmax "
        "is decided\nby summation order wherever the top two logits sit within "
        "a rounding step."
    )
    return 0


def main(argv):
    mode = argv[1]
    if mode == "compare":
        return compare(argv[2], argv[3], argv[4])

    ids = _token_ids()
    fn = {"hf-full": hf_full, "hf-prefix": hf_prefix, "neuron": neuron}[mode]
    picks = fn(ids)
    os.makedirs(os.path.dirname(os.path.abspath(argv[2])), exist_ok=True)
    json.dump({"side": mode, "token_ids": ids, "argmax": picks}, open(argv[2], "w"))
    print(f"wrote {argv[2]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
