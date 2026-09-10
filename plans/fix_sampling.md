# Fix concurrent serving corruption

  ## Summary

  Restore correct eight-request serving for Qwen3.8-27B FP8 at PP4/
  TP4, with 65,536-token context. Every concurrent greedy
  continuation must match its serial control on the same compiled
  server.

  Inspection found a concrete cache-lifetime defect:
  _CompactKVBlockMapper releases mappings when blocks disappear from
  the current input batch, while the runner deliberately removes
  temporarily unscheduled requests from that batch. Their caches
  remain live. Prefilling another request can therefore recycle and
  overwrite storage needed by a paused decode request. This is the
  leading explanation; device validation must establish whether it
  accounts for the full failure.

  ## Implementation

  - Separate compact-cache ownership from batch membership in
    neuron_model_runner.py. Maintain per-request, per-group block
    ownership from scheduler updates, including temporarily
    unscheduled requests.

  - Release ownership on completion, cancellation, or explicit
    preemption. Replace ownership on resumed allocation; extend it
    when new blocks arrive. Handle completion and resubmission of the
    same request ID as separate lifetimes.

  - Change the mapper’s internal interface so synchronization
    receives all owned blocks; remapping the current batch must not
    release mappings. Preserve physical page identities throughout
    each allocation’s lifetime.

  - Apply lifecycle updates before preparing block tables and slot
    mappings on every pipeline stage. Use deterministic allocation
    order across ranks.

  - Reject unmapped live blocks and capacity overflow explicitly.
    Preserve reserved null-page behavior and ensure stale or padded
    batch rows cannot determine ownership.

  - Keep CPU sampling, prefill/decode separation, cache sizes, and
    public serving APIs unchanged. This fix requires no new request
    parameters.

  ## Regression and acceptance tests

  - Add a failing lifecycle regression: prefill A, temporarily remove
    A while prefilling B, then decode A and B together. Assert
    stable, distinct physical pages and preserved cache contents.

  - Cover eight successive admissions, batch reordering, partial
    batches, segmented prefill, completion/cancellation, preemption/
    resumption, and block/request-ID reuse. Exercise all hybrid cache
    groups and block-table/slot-mapping agreement.

  - Add runner-level coverage using scheduler outputs; existing
    mapper-only tests do not model temporarily unscheduled requests.

  - Extend serving acceptance tooling to compare integer token IDs by
    request across serial and concurrent runs, reporting the first
    divergent token and returning failure on missing IDs or
    mismatches.

  - Validate a small model first, then the recorded FP8 deployment:
    identical eight 1,024-token prompts, 64 generated greedy tokens,
    concurrency 1/2/4/8, plus staggered arrivals and slot reuse. Test
    prompts spanning the 4,096-token prefill boundary and repeat the
    65,000-token smoke test.

  - If token equality still fails, capture request-to-page mappings,
    sampling-row identities, and pre-sampling logits at the first
    divergence. Resolve remaining corruption before declaring
    acceptance; successful HTTP responses or plausible text are
    insufficient.

  ## Execution defaults and handoff

  - Use /home/ubuntu/.venv-torch-neuronx-dev; preserve existing
    untracked work and retained reproduction artifacts.

  - Keep prefix caching, asynchronous scheduling, and speculative
    decoding disabled for this fix’s acceptance configuration.

  - Reuse compatible compiled artifacts; isolate any cold
    measurements in new local caches.

  - Retain new correctness results and throughput/latency
    measurements separately. Update the serving report and remove the
    launcher’s experimental warning only after all correctness gates
    pass.
