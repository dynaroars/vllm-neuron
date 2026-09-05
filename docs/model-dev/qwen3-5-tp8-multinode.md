# Qwen3.5 27B: TP=8 across two trn2.3xlarge does not work

Date: 2026-09-05. Cluster: four `trn2.3xlarge` (10.0.7.18, 10.0.9.198,
10.0.10.222, 10.0.2.18), one VPC subnet `10.0.0.0/20`, security group
`vllm-sg`, shared NFS at `/mnt/s3/fs2`. Checkpoint: `Qwen/Qwen3.8-27B`,
18 shards, 52 GB, at `/mnt/s3/fs2/weights/Qwen3.8-27B`.

## The question

`qwen3-5-real-checkpoint-bringup.md` records the 27B **running correctly on
device at TP=8** on a single `trn2.48xlarge`. That box is being replaced by
four `trn2.3xlarge` for cost. Each 3xlarge carries one Trainium2 device =
**4 logical cores** under `logical-neuroncore-config 2`, so TP=8 has to span
two instances, 4 ranks each.

The geometry is right: a logical core is 24 GiB on both instance types, so
per-rank memory is unchanged from the recorded run (6.79 GiB of weights,
17.21 GiB free). Everything above the runtime lines up.

## The answer

**Inter-node Neuron collectives do not work on `trn2.3xlarge`.** TP=8 across
two of these instances cannot be made to work by configuration, and the
blocker is below vLLM, below `vllm-neuron`, and below `torch-neuronx`. It is
in the Neuron collectives library.

The failure is always the same, whatever drives it:

```
CCOM WARN No matching NIC found for referred NIC BDF  of nec_dev_id 0
          on device with routing id 0. Number of available NICs: 1
ERROR ENC:ncclPreferredNcRidNic  failed neuronPreferredNcRidNic request to NCCL
ERROR ENC:register_hbm_mr        [nec_dev 0] failed to get preferred NIC
 WARN ENC:enc_setup_global_comm_internal [nec_dev 0] HBM MR registration
          failed, falling back to per-tensor MR
```

and then, about three minutes later, the connection to the peer times out:

```
CCOM WARN NET/OFI Request (cm) completed with error: err: 113,
  prov_errno: 15, strerror: Unreachable remote (never received a response)
  My   EFA addr: fi_addr_efa://[fe80::c3a:faff:fefd:c8f]:16395:513104714
  Peer EFA addr: fi_addr_efa://[fe80::c3a:faff:fefd:c8f]:16395:513104714
  Peer host id: N/A, len: 0
CCOM WARN No transport found between devices 0 and 0.
          Possible replica group misconfiguration
```

Read the peer line carefully: **`len: 0`**. No peer address was ever received,
so the log prints the local one in both fields. The ranks are not failing to
reach a known peer; they never learn where the peer is. That follows directly
from the first block -- a rank that could not bind a NIC has no reachable EFA
endpoint to publish.

`libnccom` keys its device-to-NIC table on the instance platform, and on this
one the entry is empty. Its own message says so:

```
No preferred NIC DBDF stored for nec_dev_id %u on device with routing id %u
on this platform
```

The only instance-size strings in `libnccom.so.2.34.10` are `48xlarge` and
`.2xlarge`. The `trn2` EFA table in `vllm_neuron/utils/hardware_config.py`
tells the same story from the other side: sixteen BDFs, one per device, which
is a 48xlarge's topology and not this one's.

### Three independent confirmations

The point of running all three is that each removes a layer of our own code
from suspicion.

| driver | ranks | result |
|---|---|---|
| `vllm serve` TP=8, `--nnodes 2` | 4+4 | fails at `_nrt_barrier` in `init_process_group` |
| bare `torch.distributed` all-reduce, no vLLM | 4+4 | fails identically |
| **`nccom-test`, AWS's own tool** | 4+4 | `4 errors found - test failed`, identical CCOM errors |

`nccom-test` is the decisive one. It is AWS's own collectives benchmark, it
launches itself over MPI with `FI_PROVIDER=efa FI_EFA_USE_DEVICE_RDMA=1
FI_EFA_FORK_SAFE=1`, and it fails the same way at every message size:

```
    size(B)    count(elems)    type    time:avg(us)  algbw(GB/s)  busbw(GB/s)
    1048576    Failure running neuron-bench - log file /tmp/nccom_test_log_*.log
    2097152    Failure running neuron-bench ...
    4194304    Failure running neuron-bench ...
    8388608    Failure running neuron-bench ...
```

Nothing in this repository is on that path.

### Intra-node collectives are fine

The same tools pass on a single instance, so the devices, the driver and the
runtime are healthy -- it is specifically the *inter-node* path that is dead:

```
$ nccom-test -r 4 -b 1M -e 8M -f 2 -n 5 all_reduce
    1048576   1048576  uint8   24.25   43.24   64.86
    8388608   8388608  uint8  108.86   77.06  115.58
Avg bus bandwidth:	91.7010GB/s
```

and the bare 4-rank all-reduce probe returns the exact expected sum on every
rank (`ok=True expected=10.0`).

### What was ruled out, with evidence

Each of these is a plausible cause of "Unreachable remote", and none of them
is the cause here. The runtime prints AWS's stock "check your security group"
banner, and that banner is misleading in this case.

- **Security group.** `sg-01f0060ecba7c55b5` already has the EFA-required rule:
  inbound `IpProtocol: -1` from **itself** (`UserIdGroupPairs` = the same
  group), outbound `-1` to `0.0.0.0/0`. Verified through `ec2
  describe-security-groups`. This is exactly what the EFA documentation asks
  for.
- **Subnet.** All four instances are inside `10.0.0.0/20` (`ip route` on the
  host: `10.0.0.0/20 dev enp39s0`), so EFA's non-routable traffic stays on one
  subnet. `.2`, `.7`, `.9` and `.10` third octets look like separate subnets
  and are not.
- **TCP reachability.** Ports 29500 (gloo), 61234 (CCOM) and 55555 all accept
  cross-node connections; ping succeeds both ways.
- **EFA presence.** Every node has a real EFA -- `1d0f:efa2` at
  `0000:32:00.0`, interface `rdmap50s0`, immediately adjacent to the
  Trainium2 at `0000:33:00.0` -- and `fi_info -p efa` reports the `efa` and
  `efa-direct` fabrics.
- **`MASTER_ADDR` / rendezvous.** Fixed and verified (below); the gloo world
  forms correctly at `tcp://10.0.7.18:29500` with all 8 ranks, and node 1's
  global ranks 4-7 map onto its own local cores 0-3. The failure is strictly
  after that.

`fi_pingpong` is **not** usable as a probe here: it times out on loopback on a
single host, so it says nothing about the fabric. An earlier reading of a
cross-node `fi_pingpong` timeout as evidence of a broken fabric would have
been wrong, which is why `nccom-test` is the tool this note relies on.

## What to do instead

**Serve the 27B at TP=4 on one `trn2.3xlarge` and run four independent
replicas behind a load balancer.** One instance is one Trainium2 = 4 logical
cores = 96 GiB, and TP=4 needs no inter-node collectives at all. The
head-count arithmetic works: 24 query heads / 4 = 6, 16 KV heads / 4 = 4, and
48 GDN value heads / 4 = 12 rows per rank, an even count, so the chunk-scan
kernel launches at grid 2 (see `qwen3-5-tp8-device-bringup.md` on why grid 1
is fatal).

The memory is the open question and it is the reason this is a
recommendation rather than a recorded result: at TP=8 the weights measured
6.79 GiB/rank, so TP=4 should be about 13.6 GiB/rank against a 24 GiB core,
leaving roughly 10 GiB for the KV/state pool and the compiled graph's arena.
The recorded 16K x 8-request configuration needed 2.18 GiB/rank of blocks, so
it ought to fit -- but `num_gpu_blocks_override` had to be tuned by running
the configuration on the 48xlarge, and it will have to be tuned again here.
Do not carry `344` over; it was derived for TP=8.

Four TP=4 replicas also buy something TP=8 did not: four times the
concurrency, and no cross-instance failure domain.

If TP=8 is genuinely required for a single request, the instance type has to
change -- a `trn2.48xlarge`, or whatever smaller trn2 size AWS confirms
supports inter-node collectives. That is a question for AWS support, and the
`nccom-test` output above is the artifact to send them.

## Fixes made along the way

These are real and independent of the multi-node question; four of the five
are needed for *any* Qwen3.5 serving run on this cluster, TP=4 included.

1. **EFA BDF map had no `trn2.3xlarge` entry** (`hardware_config.py`, code
   change). `get_instance_family()` mapped every `trn2*` to `"trn2"`, whose
   table is the 48xlarge's sixteen BDFs. On a 3xlarge, `/dev/neuron0` (minor
   0) resolved to `0000:c9:00.0`, which does not exist, and EFA affinity
   raised. Added a `trn2-3xl` family with the single real BDF
   `0000:32:00.0`, verified identical on all four nodes. Now every local rank
   resolves to `rdmap50s0`.

2. **`MASTER_ADDR` is never exported by vLLM's `mp` executor.** The Neuron
   CCOM bootstrap reads it (`neuron_worker.rendezvous_ccom_bootstrap`, and
   `torch_neuronx.distributed.backend._set_root_comm_id`) to build
   `NEURON_RT_ROOT_COMM_ID`, then broadcasts that address to every rank.
   Unset, it defaults to `localhost`, so node 1's ranks would dial their own
   loopback. `serve_multinode.sh` pins it to the head node. Required for any
   cross-node run; it is not what causes the failure above, but without it
   the failure would be a different and more confusing one.

3. **`$VENV/bin` must be on `PATH`.** The Neuron compiler is spawned by name,
   so invoking `$VENV/bin/vllm` directly is not enough. Without it the first
   NKI kernel compile dies with `COMPILATION FAILED: posix_spawn failed: No
   such file or directory`, which names no binary and reads like a missing
   source file.

4. **`VLLM_CACHE_ROOT` must be node-local.** The compile cache is keyed by
   `LOCAL_RANK` (`vllm_neuron/__init__.py`), which is 0-3 on *both* nodes, so
   a cache root on the shared NFS mount would have node 0 rank 0 and node 1
   rank 4 writing the same `rank_0` directory.

5. **`VLLM_NEURON_ENABLE_QWEN3_5=1` is required.** The family is gated out of
   the default registry (`vllm_neuron/model/registry.py`). Without it the
   worker falls back to vLLM's stock multimodal class and dies with
   `AttributeError: type object 'Qwen3_5ForConditionalGeneration' has no
   attribute 'from_configs'` -- which looks like the factory-signature bug
   that `qwen3-5-real-checkpoint-bringup.md` records as fixed, and is not.

Also, the venv on every node shipped **torch 2.12.1+cpu with torchvision
0.26.0** (built for torch 2.11, C extension will not load) and a **CUDA
torchaudio 2.11.0** (wants `libcudart.so.13`). `transformers` guards both
behind package-*presence* checks rather than importability, so `vllm serve`
died at import with `RuntimeError: operator torchvision::nms does not exist`
before reaching any Neuron code. Repaired on all four nodes with the matching
CPU builds (`torchvision==0.27.1+cpu`, `torchaudio==2.11.0+cpu`, `--no-deps`
so `torch` itself is untouched).

## Reproducing

Both scripts read the worktree and the checkpoint off the shared NFS mount,
so nothing needs copying to the peer.

```bash
# TP=8 across two nodes -- reproduces the failure above.
tools/qwen3_5/launch_multinode.sh \
  --head-ip 10.0.7.18 --worker-ip 10.0.9.198 \
  --model /mnt/s3/fs2/weights/Qwen3.8-27B --max-model-len 2048

# The platform question, without any of our code in the path.
NEURON_RT_ROOT_COMM_ID=10.0.7.18:44444 nccom-test \
  -r 8 -N 2 -s 10.0.7.18 10.0.9.198 -b 1M -e 8M -f 2 -n 5 all_reduce
```

`--max-model-len` must be at least 2048: `_resolve_vision_auto_config`
synthesizes a `vision_attention_block_size` of 2048 from the presence of
`vision_config` and rejects any smaller bucket, on every released Qwen3.5
checkpoint.

## Operational note

`pkill -f "VLLM::Worker"` **kills the shell running it**, because `pkill -f`
matches its own command line. The launcher uses `VLLM::Work[e]r`. The symptom
is a cleanup step that silently terminates the launch instead of the stale
workers, which is easy to misread as the launch having succeeded.
