# Qwen3.8-27B deployed/reproduction NEFF comparison (2026-09-09)

## Scope

This compares the dominant deployed TP=4, PP=1, batch-one decode NEFF from the
230.59 ms TPOT run with the complete 64-layer decoder, final norm and LM-head
reproduction. Both use the real FP8 checkpoint, BF16 activations, a 32768-token
window, LNC2, and the same Trn2 compiler/runtime stack.

The deployed identity is NRT model ID `264086745783891`, UUID
`51fe02ba3952eb876127490b89c460af`, retained as
`neff_264086745783891_vnc_0.neff`. The 99.10 MB NEFF in the same capture is a
different graph and is not used in this comparison.

## Result

The dominant difference is cache tensor geometry at the compiled boundary.
The deployed graph receives and returns the allocator's full raw cache pools
for every decoder layer. The reproduction binds one layer-sized cache to each
layer. The deployed logits shape is correct: one row by the padded vocabulary,
`[1, 248320]` BF16.

| Measurement | Deployed main NEFF | 64 layers + head reproduction |
| --- | ---: | ---: |
| NEFF file size | 64.71 MB | 48.18 MB |
| VNC size / TPB count | 2 / 1 | 2 / 1 |
| Input tensors | 1124 | 1160 |
| Input bytes per rank | 14.18 GB | 9.30 GB |
| Alias outputs | 81 | 129 |
| Alias-output bytes per rank | 4.82 GB | 0.58 GB |
| GDN cache outputs | 48 x 75.37 MB | 48 x (0.03 + 0.79) MB |
| Attention cache outputs | 32 x 37.68 MB | 32 x 16.78 MB |
| Logits output | 1 x 0.50 MB | 1 x 0.50 MB |

The deployed cache pool was automatically sized to 92 blocks. Its runner log
reports 16 raw tensors of 75.37 MB each, shared by four layers before the
model's independent-cache handling. Because Qwen3.8 requests independent
cache tensors, the runner allocates `tensor.size` again for every layer sharing
that plan entry. Each supposedly independent layer therefore receives a full
75.37 MB allocator pool rather than storage sized to that layer's live cache.
The compiler's functional alias outputs preserve those full views.

The resulting outputs are:

- GDN: 48 FP32 raw views shaped `[18841600, 1]`, 75.37 MB each. A layer-sized
  GDN cache in the reproduction is a 30.72 KB convolution state plus a
  786.43 KB recurrent state.
- Full attention: 32 BF16 outputs shaped `[92, 204800]`, 37.68 MB each. These
  are the K and V outputs for 16 layers. The reproduction uses 16.78 MB per K
  or V cache at 32K.
- Head: both graphs return one `[1, 248320]` BF16 logits row. Padded hidden
  rows do not reach the LM head.

## Compiler partitioning and memory movement

Both NEFFs are LNC2 binaries with one TPB. They use the same compiler/runtime
versions and FP8 compatibility flag. The important partitioning difference is
visible in NRT's load-time ring and memory plans:

| LNC half | Deployed | Reproduction |
| --- | --- | --- |
| Model code | 78.29 / 94.12 MB | 64.48 / 64.67 MB |
| Per-NEFF runtime allocation | 179.30 / 278.95 MB | 148.48 / 149.16 MB |
| Shared scratchpad reservation | 0 / 256 MB | 0 / 64 MB |
| IO ring descriptors | 2.06M / 3.58M | 0.99M / 0.99M |
| IO ring encoded bytes | 3.95 / 14.55 GB | 2.14 / 2.14 GB |
| Spill ring descriptors (TX/RX) | 2.18M/2.34M and 5.89M/6.05M | about 2.15M/2.32M on both halves |
| Spill ring encoded bytes (TX/RX) | 0.087/0.087 GB and 17.91/17.91 GB | 0.025/0.025 and 0.027/0.026 GB |

The deployed partition is highly asymmetric. Its collective-bearing half has
256 MB of shared scratchpad, 3.6 times as many IO descriptors as either
reproduction half, and roughly 17.9 GB encoded into each direction of its
spill/reload ring. The reproduction partitions evenly and carries only
25--27 MB in each spill-ring direction. This is direct evidence that the
oversized cache aliases change compiler placement and spilling; the 114 ms gap
does not come from decoder arithmetic or the LM head.

## Standalone execution check

`neuron-explorer capture --disable-profile --io-from=neff` successfully loaded
and executed both retained binaries on the same Trn2 host. Subtracting a
one-execution process from a 40-execution process gives 242.1 ms/execution for
the deployed NEFF and 173.1 ms/execution for the reproduction. Absolute values
include explorer's collective-worker orchestration and are slower than the
model harness, but the deployed binary remains 69.0 ms slower without vLLM.
The performance defect is therefore compiled into the NEFF rather than caused
solely by serving host work.

## Fix target and validation

The next experiment should change independent-cache allocation so a layer does
not inherit the full allocator-pool extent merely because its plan tensor is
shared by several layers. The scheduler still uses allocator block IDs, so a
correct change must either retain valid indexing into the shared pool or remap
each layer's block table to its compact backing tensor. Simply slicing to the
currently active request would be unsafe without that remapping.

A lower-risk diagnostic is to cap `num_gpu_blocks_override` at the exact
batch-one addressable budget. The deployed log reports per-group maxima
`[1, 1, 1, 41]`, or 44 live blocks total, while auto-sizing allocated 92.
Block 0 is permanently reserved as vLLM's null block, so the safe diagnostic
pool is 45, not 44. Results and the compact allocation implementation are in
`qwen3-8-27b-fp8-compact-cache-2026-09-09.md`.

Acceptance criteria for the eventual fix:

1. Cache alias outputs retain correct shapes, dtypes and updates for all 48 GDN
   and 16 attention layers, including multi-step recurrent-state checks.
2. One logits row reaches the LM head at batch one.
3. The deployed NEFF IO manifest and LNC spill plan approach the reproduction;
   in particular, the 17.9 GB spill-ring plan disappears.
4. Warmed full-model TPOT improves and numerical token output matches the
   existing deterministic baseline.

## Artifacts

Comparison artifacts are under `/mnt/s3/fs2/data/qwen38-neff-comparison/`:

- `deployed-decode.neff`, `reproduction.neff`
- `deployed-neff-info.json`, `repro-neff-info.json`
- `deployed-io.txt`, `repro-io.txt`
- `deployed-info.log`, `repro-info.log`
- `deployed-{one,forty}.time`, `repro-{one,forty}.time`
