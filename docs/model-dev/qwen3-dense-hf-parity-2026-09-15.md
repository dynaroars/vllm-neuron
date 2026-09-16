# Qwen3 dense: token parity against HuggingFace (2026-09-15)

Checkpoint `Qwen/Qwen3-0.6B` (dense, 28 layers, 16Q/8KV, head_dim 128,
`tie_word_embeddings: true`), bf16, greedy, TP=1. Run both in CPU mode and on
device (`trn2.3xlarge` `ip-10-0-2-18`, compiled NKI kernels, LNC=2).
Reproduce with `tools/qwen3/parity_vs_hf.py`.

## Result

| comparison | agreement |
| --- | --- |
| HF full-sequence vs HF per-prefix (**noise floor**) | 148/150 (98.67%) |
| HF per-prefix vs vllm-neuron, CPU mode | 148/150 (98.67%) |
| HF per-prefix vs vllm-neuron, **on device** | 148/150 (98.67%) |

The implementation agrees with the reference exactly as often as the reference
agrees with itself, and the compiled kernels agree exactly as well as the torch
path does. There is no measurable functional difference.

The device's two disagreements are not the same two as CPU mode's, which is
itself the point: at position 115 the device picks what HF's *full-sequence*
pass picks and CPU mode picks what HF's *per-prefix* pass picks -- a position
where the reference cannot agree with itself. The other (position 149) has a
top-2 gap of exactly one bf16 ULP.

## Why the reference is HuggingFace, not vLLM's CPU engine

vLLM's own CPU engine cannot run here: the working venv has no `vllm._C`, and
without the Neuron plugin the platform resolves to `UnspecifiedPlatform`. The
packaged `/opt` venv does ship the extensions, but they are a CUDA build on a
GPU-less host. HuggingFace's `Qwen3ForCausalLM` is the definition upstream
vLLM's `qwen3.py` implements against, so it is the reference used.

## Why teacher-forced, and why a noise floor

Free-running generation is a misleading metric here. Generating 32 tokens from
four prompts gave 3/4 prompts token-identical and one diverging at token 10 --
which reads as 22 wrong tokens but is one disagreement, after which the two
runs are simply writing different stories. At that position ' lived' and ' was'
both score **exactly 19.75** in bf16: a literal tie, broken by summation order.

So compare teacher-forced (same sequence pinned on both sides, argmax at every
position), and compare against the reference's disagreement with *itself*
rather than against 100%. HF scores a position differently depending on
whether it comes from a full-sequence forward or from that position's own
prefix -- 2/150 positions, purely reduction order. Both remaining
neuron-vs-HF disagreements have a top-2 gap of exactly one bf16 ULP (0.125 at
that magnitude), the smallest non-zero difference bf16 can represent.

## What this did and did not exercise

Exercised: weight loading and key mapping, QK-norm placement, RoPE, the paged
KV cache read/write path, prefill, and greedy on-device sampling, through the
real `vllm.LLM()` engine.

Exercised on device as well: the compiled NKI kernels, via a second host
(`ip-10-0-2-18`) whose device was idle -- this host's four cores were held by
another vLLM server throughout. Device and CPU mode give the same agreement
rate against the same reference.

Not exercised: TP > 1, and any bucket geometry other than the 256/512 prefill
buckets used here. Free-running generation on device diverged earlier than CPU
mode did (prompt 2, token 2: `'\n\n'` vs `'\n'`) -- that pair is also one bf16
ULP apart, which is why free-running is reported here only as an illustration
and never as the metric.

## Tied lm_head: a correction

An earlier commit (d03da0f) claimed that a tied checkpoint without an
`lm_head.weight` tensor would load silently and emit noise. That is wrong, and
was asserted from reading rather than measurement. Measured, on a copy of
Qwen3-0.6B with the key removed:

- **without** the mapping, the model **refuses to load**:
  `RuntimeError: Checkpoint key(s) not found for parameter 'lm_head.weight'`.
  `load_sharded_pipelined` is strict.
- **with** it, the model loads and generates tokens identical to the untouched
  checkpoint (4/4 prompts, 128/128 tokens).

Also worth recording: `Qwen3-0.6B` sets `tie_word_embeddings: true` *and*
still ships `lm_head.weight`, bit-identical to the embedding. So the flag does
not predict whether the tensor is present; keying off the flag is correct for
both shapes, but on this checkpoint the mapping is a provable no-op.

## Incidental findings, not fixed

1. **`dtype` is ignored.** `LLM(dtype="float32")` produces byte-identical
   output to the bf16 run: `Qwen3Config.from_configs` takes `torch_dtype` from
   the checkpoint and never consults vLLM's `model_config.dtype`.
2. **CPU mode still needs the device.** `get_dist_backend()` returns
   `"cpu:gloo,neuron:neuron"` unconditionally; building the neuron half calls
   `torch_neuronx._lazy_init()`, so CPU mode fails outright when the device is
   busy. The tool pins gloo to work around it.
3. **`prompt_logprobs` is not populated** by the Neuron backend -- it returns a
   single `None`. Hence one prefill per position instead.
4. **Importing `vllm_neuron` before vLLM resolves its platform** leaves the
   plugin unregistered (`UnspecifiedPlatform`, empty `device_type`).
