# gpt-oss-120b BF16 across instances (pipeline parallelism)

One pipeline stage per host, tensor-parallel within each stage. Stages exchange
activations over TCP; no Neuron collective crosses a host boundary.

**Use this only when the model does not fit.** ~247 GiB of bf16 weights fit on
no single `trn2.3xlarge` (96 GB) at any tensor-parallel degree, so 120B needs
several hosts. gpt-oss-20b is ~47 GiB and fits on one — putting it in a
pipeline makes it slower, not larger. See `docs/design/parallelism/
pipeline-parallelism.md`.

## Run

Leader first, so its TCPStore is listening before the followers connect:

    ./launch_node.sh 0 4 <master_ip> 4    # leader, serves the API
    ./launch_node.sh 1 4 <master_ip> 4    # headless
    ./launch_node.sh 2 4 <master_ip> 4    # headless
    ./launch_node.sh 3 4 <master_ip> 4    # headless

Every node needs the same `nnodes` and `master_ip`, and the model must be
readable from all of them (a shared filesystem, or the same local path).
Arbitrary intra-VPC TCP must be open: vLLM's cross-node message queues bind
ephemeral ports, so opening only the master port is not enough.

Wait for `Application startup complete` on the leader, then:

    curl http://<master_ip>:8300/v1/completions -H 'Content-Type: application/json' \
      -d '{"model":"openai/gpt-oss-120b","prompt":"The capital of France is",
           "max_tokens":16,"temperature":0}'

## Measured

On four `trn2.3xlarge` (1 device / 4 logical cores / 96 GB each), PP=4 x TP=4,
36 layers partitioned `[9,9,9,9]`, one stage per host:

| | |
|---|---|
| startup | ~16 min (engine init 752.6 s, of which 745.9 s compile) |
| KV cache | 248,485 tokens (~1.1 GiB/rank) |
| weights | ~15.4 GiB per logical core (~62 GiB per host) |
| decode | 217 ms/token — 4.6 tok/s at batch 1 |
| TTFT | ~1.2 s on a short prompt (prefill traverses all four stages) |
| correctness | 7/7 greedy factual/arithmetic prompts |

Throughput is a batch-1 steady-state decode rate measured from streaming
inter-token gaps. End-to-end request throughput including TTFT is lower
(~4.3 tok/s over 64 tokens). Per-stage HBM residency and activation-transfer
cost were not measured.

## Constraints that bite

* **`--gpu-memory-utilization` reserves; it does not cap.** See the comment in
  `launch_node.sh`. Too high starves the decode NEFF and fails *after* the full
  compile with `NRT_RESOURCE`, which is an expensive way to find out.
* **`kv_segment_size_buckets` must equal `num_batched_tokens_buckets`** — the
  segmented kernel requires the prefill bucket to equal the segment size.
* **Host RAM, not just HBM.** Each host materializes its stage's bf16 weights
  in system memory during load (MXFP4 -> bf16 happens on the host). At PP=4
  that is ~62 GiB per host; size accordingly.
* **Do not set `NEURON_VISIBLE_DEVICES` to a shifted window.** Cores are
  addressed by stage-local rank, so each node's window must start at core 0.

## Known issue

The Neuron runtime logs warnings of the form `replica groups have device_id N
that is out of range` under PP with TP>1. These are untranslated *global*
ranks: `compile/stage_local.py` renumbers replica groups into stage-local ids,
but `fx_passes/collective_replica_groups_pass.py` covers only the five
`_c10d_functional` collectives, so something reaches the NEFF untranslated.
Output is correct — the runtime discards the out-of-range entries — but the gap
is real, and it cannot appear on a single host, where every global rank id is
in range.
