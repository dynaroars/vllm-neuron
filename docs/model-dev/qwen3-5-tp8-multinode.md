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

## Is any of it fixable?

Splitting the layers, because they have very different answers.

**The five configuration blockers below are fixable and are fixed.** With
them, the 8-rank gloo world forms correctly across both instances and node
1's global ranks 4-7 land on its own local cores 0-3. That part works; it is
simply not sufficient.

**The collectives blocker is not fixable from this repository.** The
device-to-NIC table is inside `libnccom.so`, a closed AWS binary, and is keyed
on the instance platform. Three specific avenues were checked and closed:

- **No environment knob supplies a NIC.** The env-var strings exported by
  `libnccom` are `NCCL_TOPO_FILE`, `NCCL_SOCKET_IFNAME`,
  `NEURON_CCOM_SOCK_TIMEOUT`, `NEURON_RT_FAKE_INSTANCE_TYPE` and the usual
  `NCCL_*` logging set. None of them accepts a device-to-NIC BDF mapping.
- **`NEURON_RT_FAKE_INSTANCE_TYPE=trn2.48xlarge` makes things worse, and is
  informative about why.** It does not merely change NIC selection -- it
  changes device topology, and the run dies earlier and harder:
  `NMGR:kmgr_xu_get_compl_seq [Logical Core 0] Failed to find Neuron Core
  execution unit for Logical Core`. The platform identity drives real device
  enumeration, so it cannot be spoofed into lending its NIC table.
- **The SDK is already current.** `aws-neuronx-collectives 2.34.10.0` is the
  newest version in `apt.repos.neuron.amazonaws.com`; there is no upgrade to
  take. If AWS adds 3xlarge inter-node support it will be in a *future*
  release.

So the realistic paths are an AWS support ticket (send the `nccom-test`
output -- it establishes the defect with none of our code on the path, and
also answers whether this instance type is *meant* to do inter-node
collectives at all), a future Neuron release, or a different instance type.

### What AWS's documentation says

Two findings, and they line up with the measurements:

- **For Trn1 the exclusion is explicit.** The multi-node setup guide states:
  *"EFA is currently not available on the smaller instances sizes and they
  cannot be used for running multi-node jobs."* Only `trn1.32xlarge` /
  `trn1n.32xlarge` are documented for multi-node, with 8 and 16 EFA devices
  respectively.
- **For Trn2 the 3xlarge is not documented at all.** The Trn2 architecture
  page lists exactly three sizes -- `trn2.48xlarge`, `trn2u.48xlarge` and the
  Trn2 UltraServer. `trn2.3xlarge` does not appear, and the only inter-instance
  path described for Trn2 is NeuronLink-v3 between UltraServer members.

Be precise about the difference, because the Trn1 sentence does not transfer
verbatim: a `trn1.2xlarge` has **no** EFA, whereas our `trn2.3xlarge` **does**
(`1d0f:efa2`, one adapter). The hardware is present; what is missing is the
Neuron device-to-NIC mapping for it. The shape of the policy is the same --
small sizes are single-node -- but the mechanism here is a table entry, not an
absent adapter.

Searching for the runtime message itself (`No matching NIC found for referred
NIC BDF`) returns nothing, so this is not a publicly tracked bug with a known
workaround. That is a further reason to open a ticket rather than keep
hunting for a setting.

### Ray does not help, and the reason generalises

Ray replaces the executor -- how ranks are *started*. It does not carry
tensor-parallel activations: the per-layer all-reduce goes through the Neuron
runtime's CCOM/EFA path whatever launched the processes. Two facts settle it
without an experiment:

- The failure is inside `torch.distributed.init_process_group` ->
  `_nrt_barrier`, before any model, scheduler or RPC work exists. An executor
  swap cannot move a barrier that fires that early.
- **`nccom-test` already is a different launcher.** It runs over MPI, not
  vLLM's `mp` executor and not Ray, and fails identically. "Try another
  launcher" has therefore been tested.

The general shape: the **control plane is healthy** -- the gloo rendezvous
forms an 8-rank world across both instances over TCP every time. It is the
**data plane** that is dead. Anything that only changes process launching or
RPC leaves the data plane exactly where it is. (There is also no supported
mode that routes Neuron TP collectives over gloo/TCP instead, and a per-layer
all-reduce over TCP across 64 layers would not be a usable serving
configuration if there were.)

## The obvious fallback, TP=4, is blocked too -- for an unrelated reason

The natural workaround is to drop to **TP=4 on a single instance** and run
four independent replicas: one Trainium2 is 4 logical cores, so TP=4 needs no
inter-node collectives, and the head counts divide cleanly (24 query / 4 = 6,
16 KV / 4 = 4, 48 GDN value / 4 = 12 rows per rank -- an even count, so the
chunk-scan kernel launches at grid 2 rather than the fatal grid 1 of
`qwen3-5-tp8-device-bringup.md`).

It was tried on the real 27B and it does not compile. Two failures, in order:

1. **KV pool OOM**, fixed by bounding it. Without an override vLLM sized the
   pool to fill HBM and died at `allocated=24868881408 ... total_hbm=
   25769803776` while asking for one more `requested_size=444006400` pool.
   The unified page at TP=4 is **819,200 B** (`444006400 / 542`, where 542 is
   vLLM's own block count) across 16 pools, so bytes/rank = `blocks x 819200
   x 16`. Overriding to 16 or 160 blocks removes the OOM.

2. **SBUF overflow in the fused QKV kernel**, which is the real wall:

   ```
   [NCC_INKI016] Kernel validation exception: SBUF budget exceeded even after
   reducing weight buffers:
   sbuf_tile_space_non_buffered=229380, available=212984
   ```

   At TP=4 each rank holds twice the heads, so `qkv_weights` is
   `(5120, 3584)` instead of `(5120, 1792)`, and the kernel's tile space
   exceeds SBUF by **7.7%**. Identical at 16 and at 160 blocks, so it is not
   a KV-sizing artifact.

`NF.qkv_proj` *does* have a PyTorch fallback, but `_can_use_qkv_kernel`
tests structural constraints (layouts, dtypes, quantization) only. SBUF
capacity is not knowable until the compiler runs, so the fallback never
fires and the run dies instead of degrading.

**Unlike the collectives blocker, this one is ours and looks addressable** --
teach `_can_use_qkv_kernel` to fall back when the QKV tile space will not fit,
or tune the kernel's tiling (`sbm_upper_bound` / `use_auto_allocation`,
neither of which the Qwen3.5 call site currently passes) to claw back 7.7%.
Falling back to torch for QKV on all 64 layers would cost throughput, so
tuning the tiling is the better of the two. Neither was attempted here; this
note records the measurement, not a fix.

The consequence, stated plainly: **with today's kernels the 27B does not run
on a `trn2.3xlarge` at any tensor-parallel degree** -- TP=8 needs two
instances and the collectives do not cross, TP=4 fits on one instance but
overflows SBUF. Getting this model onto 3xlarges requires the SBUF work
above; there is no configuration that avoids it.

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
