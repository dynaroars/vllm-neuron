# Qwen3.5 cached prefill and MTP serving -- implementation plan

Tracking document for the work on branch `feat/qwen3-5-cached-prefill-mtp`
(branched from `qwen3.5-on-0.24` at `a111c21`).

Status legend: `[ ]` not started, `[~]` in progress, `[x]` done,
`[!]` blocked or deliberately not done (reason recorded inline).

## Summary

Complete the existing cached-prefill foundation, add cross-request prefix
reuse, and implement the checkpoint's lightweight MTP predictor with correct
speculative verification. The installed vLLM 0.24 implementation is the
behavioral reference.

Target: dense, text-only Qwen3.5-family models, tensor parallelism, existing
BF16/FP8 support. Pipeline parallelism is excluded.

**EAGLE3 is out of scope entirely.** The existing EAGLE3 proposer and draft
model are neither extended nor preserved as a compatibility target, and
EAGLE3 regressions are not part of acceptance. Where EAGLE-only dispatch
assumptions sit in shared code, they are replaced with explicit proposer
capabilities because MTP needs a different dispatch -- not in order to keep
EAGLE3 working.

**Validation is MTP versus no-MTP.** Every correctness claim about
speculation is made by comparing a run with
`speculative_config={"method": "mtp", ...}` against the same run with
speculation disabled on the same checkpoint, prompts and sampling
parameters. Greedy decoding must produce identical tokens; MTP is a
throughput optimization and any output difference is a bug.

## 1. Cached and chunked prefill

- [x] 1.1 Retain and validate the existing `head_dim=256` cached-attention
  implementation. Select cached attention whenever a request has prior
  context, including prefix hits -- do **not** rely solely on
  `kv_segment_size` to select it.
  *Done:* `Qwen3_5TextConfig.has_cached_prefill_context` (static, resolved at
  construction) is read once into `Qwen3_5Attention.reads_cache_on_prefill`.
  The engine's `enable_prefix_caching` now reaches the config through the
  factory. Validated by `test_qwen3_5_chunked_prefill_e2e.py` (11 tests)
  against HuggingFace, and confirmed to *fail* under the old
  `kv_segment_size`-only selection.
- [x] 1.2 Carry absolute positions, valid token counts and cache lengths
  through every chunk. Padding must leave both convolution and GatedDeltaNet
  recurrent state unchanged.
  *Verified already in place, not rewritten:* the runner computes
  `positions_np = num_computed_tokens + arange` (absolute), redirects padding
  writes to the reserved null block, and passes `num_valid_tokens`;
  `_trailing_window` ends the conv window at the last real token and
  `mask_padding` zeroes both `beta` and `g`. The chunk-invariance tests cover
  the combination.
- [!] 1.3 Aligned (`mamba_cache_mode="align"`) state pages -- **dropped on
  request**, and prefix caching is now refused at startup instead.
  The investigation that led there is worth keeping: prefix caching is not
  merely unhelpful for this model today, it is *wrong*. `cached_seq_len > 0`
  is what tells `forward_paged` to keep the state page it was handed, so a
  request inheriting another's prefix resumes the recurrence from a page never
  advanced over that prefix, while attention correctly reads the shared KV.
  16 of the 27B's 64 layers then see the whole prefix and the other 48 behave
  as though the sequence just started, with nothing raised.
  On this hardware (one Trainium2 device, 4 cores, 96 GB) the block pool is
  small enough that retaining prefixes would rarely pay for the work anyway.
- [!] 1.4 Prefix reuse at a snapshot boundary -- **dropped with 1.3**.
  Nothing can share a snapshot while 1.3 is unimplemented, so eviction,
  preemption, cancellation and slot reuse of shared state have no subject.
- [x] 1.5 Keep the existing scheduler contract: one prefill request per
  batch, decode batches scheduled separately. Mixed prefill/decode batches
  are out of scope.
  *Confirmed, not changed:* `get_decode_padded_batch_size` returns `num_reqs`
  unchanged once the query length exceeds the decode threshold, so prefill is
  never padded up to a `num_seqs` bucket and the single-row block table is the
  contract rather than an assumption. The error message now says so.

## 2. MTP and speculative verification

- [x] 2.1 Register a Qwen3.5 MTP draft architecture; support
  `speculative_config={"method": "mtp", "num_speculative_tokens": K}` using
  the target checkpoint.
  *Done:* `Qwen3_5MTP` / `Qwen3_5MTPForCausalLM` registered under the existing
  `VLLM_NEURON_ENABLE_QWEN3_5` gate. `from_configs` takes the *target's*
  config, since for `method="mtp"` the draft checkpoint is the target.
- [x] 2.2 Build the predictor from its dedicated `mtp.*` decoder layer,
  fusion projection and norms. Use target embedding/head weights, sharing
  device parameters where compatible. Preserve checkpoint precision rules;
  fail clearly when required MTP weights are missing.
  *Done:* `vllm_neuron/model/qwen3_5/mtp.py`. 15 parameters, exactly matching
  `mtp_weight_mappings`; embedding and head read the target's keys (tied for
  0.8B). `REQUIRED_MTP_KEYS`/`missing_mtp_keys` name what is absent rather
  than drafting from an untrained layer. Validated against the real 0.8B by
  `tools/qwen3_5/run_mtp_checkpoint_gate.py`.
- [x] 2.3 Match upstream token/hidden-state alignment and normalization
  exactly. Invoke the predictor repeatedly to propose multiple tokens; never
  load a second full target model.
  *Done and independently checked:* numerical parity against an oracle built
  from HF's own `Qwen3_5DecoderLayer`/`Qwen3_5RMSNorm` composed in upstream's
  order, with negative controls for the concat order and the `+1` fold. The
  K-step recurrence is asserted to feed each step the token it drafted and
  *its own* previous output.
- [x] 2.4 Add an MTP proposer on the existing draft compilation, cache
  allocation and rejection-sampling infrastructure. Replace EAGLE-only
  dispatch assumptions with explicit proposer capabilities.
  *Done:* `vllm/spec_decode/capabilities.py` turns the eight `method ==
  "eagle3"` comparisons into named fields, and `vllm/spec_decode/mtp.py`
  holds `MTPProposer` as a sibling of `EagleProposer` (not a subclass -- they
  share shape, not content). The runner's three
  `isinstance(self.drafter, EagleProposer)` asserts are now
  `self.drafter is not None`. `is_eagle3_spec` survives, meaning only what it
  says: the aux-layer protocol and the async-spec prologue.
- [~] 2.5 Extend the target forward contract to return verification logits
  and MTP input hidden states. Compile verification buckets for K+1 input
  positions; maintain separate draft KV caches.
  *Hidden-state contract done:* `set_return_target_hidden_states()` on
  `Qwen3_5TextForCausalLM`, off by default and never inferred, returning the
  post-final-norm state at every scheduled position. A test re-derives the
  logits from the returned rows to prove they are the tensor `lm_head`
  consumes. *Separate draft KV cache done:* the predictor's layer is numbered
  `num_hidden_layers`, so its cache is its own group. *Verification bucket
  compilation not yet exercised on device.*
- [x] 2.6 During verification, retain convolution and recurrent state after
  each candidate input in bounded scratch storage. Select the state matching
  the accepted input prefix after rejection sampling.
  *Done:* `_PrefixStates` holds the conv `[state | tokens]` window -- every
  candidate's conv state is a slice of that one buffer, so nothing is
  duplicated -- plus `[B, T, H, Dk, Dv]` recurrent accumulators, which *do*
  have to be kept because the delta rule is not invertible. Capture is off
  unless a speculative method asks for it, and a single-token step captures
  nothing.
- [x] 2.7 Implement the runner's currently empty state-update hook. Apply
  state selection before another forward or prefix-cache publication, keyed
  by the rows the verification forward wrote.
  *Done:* `_update_states_after_model_execute` now has a body. Its parameter
  order was also the reverse of its single call site's -- harmless while the
  body was `pass`, and corrected here. Rows are captured alongside the states
  so a batch reordering between forward and verdict cannot misdirect the
  write. *Not done:* masking rejected KV positions and realigning draft
  history, which the paged cache does not need (the causal mask hides a
  rejected slot until it is overwritten) but the draft's own KV may.
- [x] 2.8 Support synchronous scheduling and reject asynchronous MTP
  explicitly until its state-commit ordering is implemented and tested.
  *Done:* `MTPProposer._reject_unsupported_scheduling` raises at
  construction, and `MTP.supports_async_scheduling=False` records why. The
  Qwen3.5 target has no on-device rejection sampler, so
  `emits_on_device_rejection=False` routes the verdict through the runner's
  host-side `RejectionSampler` and fixes the target's output arity
  accordingly.
- [!] 2.9 MTP together with aligned prefix caching -- **unreachable**, since
  prefix caching is refused at startup (1.3). Not a configuration a user can
  construct.

## 3. Validation and acceptance

- [~] 3.1 Component parity: chunked attention and recurrent state vs full
  prefill; MTP weights, intermediate activations and logits vs installed
  upstream. Cover TP sharding and FP8 checkpoint loading.
  *Done:* chunked attention and recurrent state vs full prefill through the
  whole stack against HuggingFace (`test_qwen3_5_chunked_prefill_e2e.py`); MTP
  activations against an HF-composed transcription of upstream's formula, with
  negative controls (`test_qwen3_5_mtp_parity.py`); real-checkpoint weight
  landing, fused QKV, norm fold and the K=1/2/4 propose contract
  (`tools/qwen3_5/run_mtp_checkpoint_gate.py`). *Not done:* TP>1 sharding of
  the predictor and FP8-checkpoint MTP loading -- both by construction
  (existing loaders, existing policy) but neither measured.
- [~] 3.2 State lifecycle: partial/exact prefix hits, divergent
  continuations sharing a prefix, noncontiguous blocks, padding, eviction,
  preemption, cancellation, batch reordering.
  *Covered:* prefix hits, divergent continuations and padding by
  `test_qwen3_5_chunked_prefill_e2e.py`; batch-order safety, per-request
  verdicts, verdict padding and capture lifecycle by
  `test_qwen3_5_spec_state_commit.py`. *Not covered:* eviction, preemption
  and cancellation, which need the aligned-state work (1.3/1.4) to have
  anything to evict.
- [ ] 3.3 Speculation, always as MTP-vs-no-MTP on the same checkpoint and
  inputs: K=1,2,4; zero/partial/full acceptance; EOS; context limits;
  changing batch membership. After each rejection, compare committed state
  and subsequent logits against the no-MTP run of the same prompt.
- [ ] 3.4 Combined serving: cold prompts, chunked prompts and shared
  prefixes, each run twice -- MTP enabled and MTP disabled -- and compared.
  Greedy decoding must be token-identical between the two; probabilistic
  rejection is validated separately (distributional, not token-identical).
- [~] 3.5 Device ladder: `/home/ubuntu/.venv-torch-neuronx-dev`, isolated
  compile caches, component checks before full-model runs. 0.8B checkpoint
  first, then the existing 27B FP8 configuration at TP=4; TP=8 when hardware
  is available.
  *Rungs so far:* `check_mtp_tp4_shapes.py` answers whether TP=4 can work
  without spending a compile (both checkpoints pass); the checkpoint gate runs
  on both the 0.8B (BF16) and the 27B (FP8, dequantized) and now builds on
  **meta** as the proposer does -- which is what a CPU-constructed gate could
  not catch, and it let a startup failure through on the first device attempt.
  `serve_mtp_tp4.sh` + `compare_mtp_runs.py` drive the MTP/no-MTP pair.
  TP=8 remains unreachable: this host has one device with 4 cores.
- [!] 3.6 Record compile time, peak memory, TTFT, inter-token latency,
  throughput and MTP acceptance rate against a no-MTP counterpart.
  **Blocked on device, not written.** The harness exists and is smoke-tested
  (`run_mtp_benchmark.sh` drives both runs, `compare_mtp_runs.py` reports the
  deltas and exits non-zero if the greedy token streams differ), but no
  numbers have been produced: the *target's* decode graph fails to extract
  under the speculative shape. See `qwen3-5-mtp-device-bringup.md` for how
  far it gets and the narrowed suspects. Prefix-cache hits are moot -- prefix
  caching is refused (1.3).
- [x] 3.7 Run the existing Qwen state/cache/parity tests. Update serving
  examples and the stale known-issues document with measured support and
  remaining restrictions. EAGLE3 regressions are explicitly not run.
  *Done:* `test/unit` 786 passed / 6 skipped; `test/vllm_neuron -k qwen3_5`
  232 passed / 26 skipped. The whole-directory run additionally shows the 12
  pre-existing DeepSeek-V4 failures and a 13th, order-dependent
  `test_upstream_compat.py` failure that persists with all four new test files
  `--ignore`d -- both pre-existing, neither caused here. Known-issues doc
  rewritten: the "chunked prefill is unavailable" and "MTP is not
  implemented" entries moved to Resolved, and two honest new coverage gaps
  added (no device measurements; unaligned recurrent state pages).
  `tools/qwen3_5/serve_08b_mtp.sh` added as the first device rung.

## 4. Delivery and defaults

Reviewable commits, in order:

1. [x] chunked-prefill completion -- `908ba72`
2. [ ] aligned prefix state
3. [x] MTP model and loading
4. [ ] verification and state commit
5. [!] combined serving validation -- blocked on the device decode graph;
   see `qwen3-5-mtp-device-bringup.md`

Defaults and interpretations:

- Cross-request prefix reuse was included as the default reading of "cached
  prefill", then **dropped on request** and replaced by an explicit startup
  refusal -- see 1.3 for why it is a correctness matter and not only a
  performance one. "Cached prefill" now means chunked prefill: a request
  resuming from its *own* prior chunks, which is supported and tested.
- Support aligned caching only; reject `mamba_cache_mode="all"` with MTP,
  matching the installed upstream restriction.
- MTP stays opt-in; ordinary decoding remains available without allocating
  speculative state buffers. That no-MTP path is also the validation
  reference, so it has to stay exercised.
- EAGLE3 is ignored: not extended, not preserved, not regression-tested.

## Findings from the survey (2026-09-09)

Recorded here so the implementation does not re-derive them.

- **Upstream reference is exact**: `vllm/model_executor/models/qwen3_5_mtp.py`
  in the installed 0.24. `Qwen3_5MultiTokenPredictor` = shared
  `embed_tokens`, `fc: 2H -> H` (ColumnParallel, `gather_output=True`, no
  bias), one `Qwen3_5DecoderLayer(layer_type="full_attention")`, plus
  `norm`, `pre_fc_norm_hidden`, `pre_fc_norm_embedding`. Forward is
  `fc(cat[pre_fc_norm_embedding(embed(ids)), pre_fc_norm_hidden(h)])` ->
  layer (residual `None`) -> `norm`. It is the module that raises on
  `mamba_cache_mode == "all"`.
- **The MTP layer is a full-attention layer, not GDN.** So the draft carries
  its own KV cache and *no* recurrent state -- which is why the hard part of
  2.6/2.7 is the *target's* GDN state, not the draft's.
- **Checkpoint has exactly the 15 tensors** the module wants
  (`mtp.fc`, `mtp.layers.0.*`, `mtp.norm`, `mtp.pre_fc_norm_{hidden,embedding}`),
  and they are shape-identical to a target full-attention layer:
  0.8B `q_proj [4096, 1024]` (8 heads x 2 for `attn_output_gate` x 256),
  `o_proj [1024, 2048]`, `fc [1024, 2048]`. `mtp_num_hidden_layers=1`,
  `mtp_use_dedicated_embeddings=false`, `tie_word_embeddings=true` -- so
  embed and head both come from the target.
- **Seams to change**: `vllm_neuron/vllm/spec_decode/eagle.py:43`
  (`assert self.method == "eagle3"`) and
  `vllm_neuron/vllm/worker/neuron_model_runner.py:8338`
  (`_update_states_after_model_execute`, a documented no-op whose docstring
  says "Neuron does not support hybrid models yet" -- that is the hook 2.7
  has to fill).
- **Existing cached-prefill foundation** landed in `31a3be1`:
  `attention.py::cached_prefill_attention` (tiled, masks by absolute
  position) selected in `model.py::forward_prefill` on
  `meta.get("kv_segment_size", 0) > 0` -- the selection condition 1.1 has to
  widen -- and requires `block_table_tensor.shape[0] == 1`.
- **`docs/model-dev/qwen3-5-known-issues.md` is stale** in two entries:
  "Chunked/segmented prefill is unavailable" and "Multi-token prediction
  (MTP) is not implemented". Both are this work's subject; 3.7 rewrites
  them.

## Progress log

Entries appended as work lands; newest last.

- 2026-09-09: branch created from `a111c21`; plan recorded.
- 2026-09-09: surveyed upstream reference, checkpoint tensors and the two
  code seams; findings above.
- 2026-09-09: scope narrowed on request -- EAGLE3 dropped entirely,
  validation restated as MTP vs no-MTP comparison.
- 2026-09-09: took MTP to hardware at TP=1 and TP=4. Four failures, three
  fixed: another tenant holding the single device's cores (reads as a driver
  fault), a meta-tensor copy in the draft loader (which a CPU-built gate
  could not catch, so the gate now builds on meta), and the state capture
  adding *explicit graph outputs* where this backend expects mutated inputs
  (silent worker death; fixed by moving to bound scratch buffers, which is
  what the plan asked for in the first place). The remaining blocker is the
  **target's** decode graph at `1+K` tokens per request -- the draft's decode
  graph is never even reached -- so it is the hybrid target's multi-token
  recurrence, not anything MTP-specific. Benchmark not produced.
- 2026-09-09: prefix caching **refused at startup** on request. Looking for
  the reason to write down turned up a correctness bug rather than a missing
  optimization: the two layer kinds disagree about how much history a prefix
  hit carries, silently. Chunked prefill is unaffected and the refusal message
  says so, because "prefix caching unsupported" otherwise reads as "long
  prompts do not work".
- 2026-09-09: **commit 3 (MTP model and loading) landed.** The predictor
  reuses `Qwen3_5DecoderLayer` unchanged -- `mtp.layers.0` is shape-identical
  to a target full-attention layer -- so what is new is the fusion, the
  norms, the K-step recurrence and the loading. The checkpoint gate earned
  its place immediately: it caught the two fusion norms loading *unfolded*,
  because they are named `pre_fc_norm_embedding`/`pre_fc_norm_hidden` and the
  `*norm.weight` filter copied from the target model reaches neither. That
  bug is invisible -- finite, fluent output at a lower acceptance rate -- and
  is now pinned by a test.
- 2026-09-09: **commit 1 landed.** Cached-attention selection made explicit
  and validated end-to-end through the hybrid stack. The notable finding is
  that the *plumbing* for chunking was already correct -- absolute positions,
  valid-token counts, null-block padding redirection, conv/recurrent padding
  masks -- and the only real defect was the selection condition, which is
  also the one with no symptom when it is wrong. 1.5 needed no change beyond
  a clearer error: prefill is never padded to a `num_seqs` bucket, so the
  one-row block table is the contract rather than an assumption.
