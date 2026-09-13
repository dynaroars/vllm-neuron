# Qwen2.5 dense text support

BF16 support for the Qwen2.5 dense text family on Trainium2, implemented as
`vllm_neuron/model/qwen2` and registered under the `Qwen2ForCausalLM`
architecture. Base, Instruct, Coder and Math checkpoints all declare that
architecture, so one entry covers the family; there is no separate
`Qwen2_5ForCausalLM` to register.

## What the architecture needs that Qwen3 did not

The implementation is this repo's Qwen3 model with four changes. Everything
else — TP/SP execution, paged KV caches, the functional kernels, sampling — is
reused unchanged.

| Area | Qwen2.5 | Qwen3 (our model) |
| --- | --- | --- |
| Q/K/V projections | **Biases, always** | No biases |
| Per-head Q/K RMSNorm | **Absent** | Applied before RoPE |
| Head dimension | **Derived**: `hidden_size // num_attention_heads` | Config field, defaults to 128 |
| Embedding / LM-head tying | **Checkpoint-dependent** | Always separate |
| Backbone, MLP, RoPE | Dense, SiLU-gated, standard RoPE | Same |

### Fused QKV bias

The three checkpoint bias vectors are fused into one `qkv_proj_bias` parameter
per layer and passed to the kernels as `[1, local_qkv_width]` — `bias=` for
prefill's `NF.qkv_proj`, `bias_qkv=` for decode's `NF.attention_decode`. Decode
additionally sets `rmsnorm_QK_pre_rope_enabled=False`, since there is no QK
norm to apply.

The shared `fused_qkv_weight_loader` cannot load them: it asserts
two-dimensional slices. `vllm_neuron/model/qwen2/weight_loaders.py` supplies a
one-dimensional counterpart whose rank arithmetic is deliberately identical —
query biases shard by TP rank, KV biases replicate or shard exactly like the KV
weights. A divergence between the two would misalign bias and weight on the
same rank, which compiles cleanly and produces wrong logits.
`test_qwen2_tp_equivalence.py::test_qkv_bias_shards_track_the_weight_shards`
reads the head indices straight out of a structured bias fill and compares them
against the heads the weight loader put on the same rank.

### Tied embeddings

`tie_word_embeddings` is honoured: the column-parallel LM head is pointed at
the embedding's parameter object rather than given its own. The trap is
`load_state_dict(assign=True)`, which rebinds `model.embed_tokens.weight` to a
freshly loaded tensor and leaves the LM head on the old, uninitialized one — so
`load_weights` re-establishes the tie *after* the assign. `vocab_size` must be
divisible by the TP degree for this (the embedding pads its shard, the LM head
does not), and that is validated up front.

### Strict loading

`load_state_dict` runs with `strict=False` because the state dict is
rank-sharded, so torch will not catch a parameter that never received
checkpoint data. `_assert_fully_loaded` checks explicitly and raises. The
one-dimensional biases are exactly the kind of tensor a mapping bug drops, and
an uninitialized bias reads as zeros — a plausible, silently wrong model.

## Rejections

These are refused before anything is compiled, so a bad configuration costs
seconds rather than a cold compile:

- quantized checkpoints (BF16 only for now);
- **active** sliding-window attention (`use_sliding_window=True`);
- scaled RoPE (YaRN and friends), in either the legacy `rope_scaling` field or
  the Transformers 5 `rope_parameters` dict;
- head geometry where `num_attention_heads * head_dim != hidden_size`, or a KV
  head count that does not divide the query heads;
- TP layouts that would shard a fractional head, an indivisible MLP, or an
  indivisible vocabulary;
- TP degrees that would select the fused decode kernel on a checkpoint whose
  `hidden_size` is not a multiple of 256 (see below);
- TP degrees between 2 and the KV-head count, which shard the KV heads and
  produce wrong decode output on device (see below).

A **populated but inactive** `sliding_window` is not a rejection. Every shipped
Qwen2.5 checkpoint carries `sliding_window` alongside `use_sliding_window:
false`; rejecting on the field alone would reject the whole family.

The config accepts both the legacy checkpoint spelling (`rope_theta`,
`torch_dtype`) and the normalized Transformers 5 spelling (`rope_parameters`,
`dtype`), because which one arrives depends on whether the caller passes raw
JSON or a parsed `PretrainedConfig`.

## Architectural compatibility vs. validated configurations

These are different claims and are listed separately on purpose.

### Architecturally compatible TP degrees

TP must divide the query-head count, and must either divide the KV-head count
or be a whole multiple of it (KV heads are then replicated).

A second constraint comes from the kernels rather than the weights. The fused
decode megakernel (`nkilib` `attention_block_tkg`) shards the hidden dimension
across an **LNC-2 grid** and asserts `(hidden_size / 128) % 2 == 0` — that is,
`hidden_size` must be a multiple of 256. The `num_shards` in that assertion is
the LNC split, *not* the TP degree, so raising TP does not satisfy it. The
kernel is selected exactly when a rank holds one KV head, i.e. when
`TP >= num_key_value_heads`; below that, decode takes the PyTorch fallback,
which has no such constraint.

Qwen2.5-0.5B is the one shipped checkpoint this excludes: `hidden_size = 896 =
7 x 128`, and 7 is odd. It therefore runs at **TP=1 only**. Every other family
member has a hidden size divisible by 256.

A third constraint comes from a **measured defect**, described in its own
section below: a TP degree above 1 but below the KV-head count shards the KV
heads across ranks and produces wrong decode output on device. Those degrees
are refused.

| Checkpoint | Q / KV heads | hidden | head_dim | Tied | Accepted TP |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-0.5B | 14 / 2 | 896 | 64 | yes | **1 only** (hidden not a multiple of 256) |
| Qwen2.5-1.5B | 12 / 2 | 1536 | 128 | yes | 1, 2, 4, 6, 12 |
| Qwen2.5-3B | 16 / 2 | 2048 | 128 | yes | 1, 2, 4, 8, 16 |
| Qwen2.5-7B(-Instruct) | 28 / 4 | 3584 | 128 | no | 1, 4, 7, 14, 28 (**not 2**) |
| Qwen2.5-14B, -32B | 40 / 8 | 5120 | 128 | no | 1, 8, 10, 20, 40 (**not 2 or 4**) |

(TP must also divide `intermediate_size` and `vocab_size`, which trims some of
the larger degrees per checkpoint — `validate_parallelism` reports which rule a
rejected layout broke.)

### Validated on device

Run on a `trn2.3xlarge` (1 device, 4 cores, 96 GB) on 2026-09-13, BF16
weights and KV cache, 4,096-token context, one scheduler slot.

| Checkpoint | TP | Loads + compiles | Logit validation | Notes |
| --- | --- | --- | --- | --- |
| Qwen2.5-0.5B-Instruct | 1 | yes | **PASSED** | Tied embeddings, head_dim 64. Decode takes the torch fallback (2 local KV heads). |
| Qwen2.5-0.5B-Instruct | 2 | **rejected up front** | n/a | Found on device: the fused decode kernel fails to compile with `NCC_INKI016` because hidden 896 is not a multiple of 256. Now a config-time error. |
| Qwen2.5-7B-Instruct | 4 | yes | **marginal — not a pass** | Untied, head_dim 128, fused decode kernel. sigma ratio 1.0413 vs ≤1.0; all per-prompt thresholds pass at 2.0x and the max-error aggregates at 1.5x; absolute errors 0.005–0.04. |
| Qwen2.5-7B-Instruct | 2 | yes | **FAILED (7.70)** | Wrong decode output; see the open defect above. Now refused at config time. |

At TP=1 on the 0.5B, per-generation-token error ratios ranged 0.52×–1.37×
(L-inf) and 0.64×–1.23× (L2) against the BF16 reference's own error, with a
cross-prompt sigma ratio of 0.8945 — squarely in the "BF16 noise" band. All
three prompts passed every per-prompt threshold at 2.0×.

Any size or TP degree not listed above is **untested**, not unsupported.

## Open defect: KV-head sharding at TP>1 gives wrong decode output

**Status: unresolved. The affected TP degrees are refused at config time.**

Qwen2.5-7B-Instruct at TP=2 — 4 KV heads sharded onto 2 ranks, two per rank —
diverges badly from HuggingFace during decode. Three-way logit validation gave
a cross-prompt sigma ratio of **7.70** (≤1.0 passes) with every per-prompt
threshold failing 0/3, against **1.04** for the same checkpoint at TP=4 and
**0.89** for Qwen2.5-0.5B at TP=1.

What the evidence says:

- **Prefill is fine.** Generation token 0 — the one prefill produces — is clean
  in all three prompts (ratio 0.85×–1.17×). The error appears from token 1 on
  and spikes to 45×. That points at decode steps reading a cache prefill wrote,
  not at prefill's logits.
- **The decoder layer's arithmetic is not the cause.**
  `test_qwen2_tp_equivalence.py` reproduces the exact geometry on CPU (8 Q / 4
  KV heads at TP=2, so two local KV heads per rank), including
  prefill-then-decode continuity across ranks, and matches TP=1. The torch math
  and the loaders are correct at this sharding.
- So the fault is **device-specific** and sits outside the layer's torch code —
  a Neuron lowering difference, or cache/block handling at this geometry. It is
  not root-caused.

Unaffected: TP=1 (no collectives), and any TP at or above the KV-head count
(one KV head per rank). Those are the configurations the accepted-TP table
lists.

The reproduction is `tools/qwen2/run_logit_validation.py --tp-size 2` against a
7B checkpoint, with the guard in `Qwen2Config.validate_parallelism` removed.

## Known performance limitation: multi-KV-head decode

When a rank holds more than one local KV head — that is, when TP is below the
checkpoint's KV-head count, e.g. 7B at TP=1 — the decode path falls back to the
PyTorch implementation with Qwen3's two-dimensional block tables rather than
the fused megakernel, which wants a single KV head per rank. It is correct but
slower. Running at TP equal to or above the KV-head count (7B at TP=4) keeps
decode on the kernel.

Note this only remains reachable at TP=1; the TP>1 cases that would hit it are
refused by the defect guard above.

Optimizing the multi-KV-head decode route is deliberately out of scope for this
change; it is shared infrastructure, not Qwen2-specific.

## Deferred

Quantized weights and KV cache, Qwen2-VL, YaRN long-context scaling, pipeline
parallelism (PP=1 only), LoRA, and dedicated pooling support.

## Serving

```bash
MODEL=/path/to/Qwen2.5-7B-Instruct tools/qwen2/serve_qwen25_bf16.sh 4 8300
```

Defaults to a 4,096-token context and one scheduler slot; `CTX`, `SEQS`,
`BLOCK_SIZE`, `BLOCKS` and `GMU` are environment overrides.

### Repetition penalty crashes the server

The recipe passes `--generation-config vllm`, and it must. Most Qwen2.5
checkpoints set `repetition_penalty` in `generation_config.json` (1.05 on
Qwen2.5-7B-Instruct, 1.1 on Kimina-Autoformalizer-7B), and on the OpenAI server
path vLLM adopts that as the per-request default. Penalties are broken on this
backend: `apply_repetition_penalties_torch` in `vllm/_custom_ops.py` evaluates

```python
torch.where(prompt_mask | output_mask, repetition_penalties, 1.0)
```

with the masks on CPU and the logits on `neuron`, raising *"Expected all tensors
to be on the same device ... neuron:0 and cpu"*. That kills the engine core,
which takes the whole server down — on the **first** request, not just that one.

`--generation-config vllm` avoids it by ignoring the checkpoint's sampling
defaults, at the cost of not honouring the model author's intended temperature
and top-p. A client that explicitly sends `repetition_penalty`,
`presence_penalty` or `frequency_penalty` still crashes the server. The device
placement bug is in shared sampling code, not in the Qwen2 model.

Note this does **not** affect offline `LLM.generate` with an explicitly
constructed `SamplingParams`, which is why the accuracy runs above never hit
it. The KV block pool
is sized to what the configuration can actually address rather than to free
HBM — an oversized pool is not free, because decode cost tracks the pool size
rather than its occupancy.

## Accuracy gate

```bash
NEURON_VISIBLE_DEVICES=0 python tools/qwen2/run_logit_validation.py \
    --model /path/to/Qwen2.5-0.5B-Instruct --tp-size 1
```

Three-way **logit** validation via the repo's own
`vllm_neuron.accuracy.logit_validation`: an FP32 autoregressive baseline, a
teacher-forced BF16 expectation, and the Neuron run. The criterion is the error
*ratio* — Neuron-vs-FP32 error against BF16-vs-FP32 error. A ratio near 1.0
means BF16 numerical noise; a ratio much greater than 1.0 means a
Neuron-specific bug. See
[the accuracy debugging guide](accuracy-debugging-guide.md).

**Do not gate on greedy token agreement.** BF16 arithmetic can legitimately
flip a top-1 token, so a shorter matching prefix is the classic false alarm. On
Qwen2.5-0.5B the greedy token prefixes diverge from HuggingFace-BF16 after 1–8
tokens while the logit error ratio is ~1.0 — a token-prefix gate rejects a
correct implementation. `tools/qwen2/run_device_gate.py` prints that token-level
picture for eyeballing, but deliberately returns no verdict.

### Deviation from the shipped example

`examples/vllm_neuron/accuracy/run_logit_validation_offline.py` enables
**on-device** sampling, which cannot currently run: the sampler reaches
`vllm_neuron/functional/topk.py::_can_use_nki_topk`, which calls
`torch_to_nki_dtype` without importing it, and graph extraction fails with
``failed to find name `torch_to_nki_dtype` in frame's builtins``. That is a
pre-existing defect in shared sampling code, not a Qwen2 one, and fixing it is
outside this change's scope. `tools/qwen2/run_logit_validation.py` is the same
tool with **host** sampling, which returns the same raw logits and avoids the
path.

## Tests

| File | Covers |
| --- | --- |
| `test/unit/model/qwen2/test_config.py` | Config normalization for the shipped 0.5B/3B/7B shapes, derived head_dim, Transformers 5 fields, every rejection |
| `test/vllm_neuron/test_qwen2_model_parity.py` | Prefill, KV cache contents, teacher-forced decode and chunked prefill against `transformers` Qwen2, head_dim 64 and 128 |
| `test/vllm_neuron/test_qwen2_tp_equivalence.py` | TP 2/4/8 vs TP=1 with collectives that really rendezvous; bias shards vs weight shards |
| `test/vllm_neuron/test_qwen2_checkpoint_loading.py` | Real safetensors load: biases, tied embeddings after `assign=True`, missing tensors |
| `test/vllm_neuron/test_qwen2_registration.py` | Registry entry, factory rejections, KV spec |
