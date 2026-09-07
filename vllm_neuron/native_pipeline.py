# SPDX-License-Identifier: Apache-2.0
"""Stage-local adapters for the installed TorchNeuron Native compiler.

Torch's process-group registry stays global for Gloo pipeline traffic. Only
Neuron's eager backend and Native collective legalization receive local ranks.
These are private toolchain hooks: installation checks their presence and the
submitted StableHLO is checked independently before crossing into C++.
"""
from __future__ import annotations

import functools
import hashlib
import json
import os
from pathlib import Path

_INSTALLED = None


def local_replica_groups(groups, *, stage_index: int, tp: int):
    """Select whole groups owned by this stage; never truncate a collective."""
    low, high = stage_index * tp, (stage_index + 1) * tp
    result = []
    for group in groups:
        if not group or any(type(r) is not int or r < 0 for r in group):
            raise RuntimeError(f"Invalid Native replica group: {group}")
        if len(set(group)) != len(group):
            raise RuntimeError(f"Duplicate ranks in Native replica group: {group}")
        if len({r // tp for r in group}) != 1:
            raise RuntimeError(f"Native collective crosses pipeline stages: {group}")
        if low <= group[0] < high:
            result.append([r - low for r in group])
    if not result:
        raise RuntimeError(f"Native replica groups do not belong to stage {stage_index}: {groups}")
    return result


def audit_native_bytecode(bytecode: bytes, tp: int) -> dict:
    """Inspect actual Native StableHLO, including all nested operations.

    Custom-call configs are retained with the bytecode for inspection. A config
    that explicitly names replica groups is refused: we cannot infer the schema
    or safely certify an opaque embedded collective.
    """
    from torch_mlir import ir

    count = 0
    custom_calls = []
    with ir.Context() as context:
        context.allow_unregistered_dialects = True
        module = ir.Module.parse(bytecode)

        def visit(op):
            nonlocal count
            if "replica_groups" in op.attributes:
                ranks = list(ir.DenseIntElementsAttr(op.attributes["replica_groups"]))
                if not ranks or any(r < 0 or r >= tp for r in ranks):
                    raise RuntimeError(f"Native {op.name} has nonlocal replica groups: {ranks}")
                count += 1
            if "custom_call" in op.name:
                attrs = {name: str(op.attributes[name]) for name in op.attributes}
                if any("replica_group" in value for value in attrs.values()):
                    raise RuntimeError("Native custom call embeds unaudited replica groups")
                custom_calls.append(attrs)
            for region in op.regions:
                for block in region.blocks:
                    for child in block.operations:
                        visit(child.operation)

        visit(module.operation)
    return {"collectives": count, "custom_calls": custom_calls}


def install_native_pipeline(*, tp: int, pp: int) -> None:
    """Install before the first Neuron process group is constructed."""
    global _INSTALLED
    if pp == 1:
        return
    import torch.distributed as dist
    import torch_neuronx
    from torch_neuronx.distributed import cpp_backend
    from torch_neuronx.python_ops.compilation import hlo_cache
    from torch_neuronx.neuron_dynamo_backend.fx.passes import collective_legalization

    rank = dist.get_rank()
    identity = (tp, pp, rank)
    if _INSTALLED is not None:
        if _INSTALLED != identity:
            raise RuntimeError("Native pipeline adapters cannot change topology in one worker")
        return
    if dist.get_world_size() != tp * pp:
        raise RuntimeError("Native pipeline requires world_size == TP * PP")
    stage_index = rank // tp
    # Keep old/global-group HLO artifacts out even when the caller reuses its
    # cache root. Native's serialized bytes supply the separate NEFF cache key.
    for name in ("TORCH_NEURONX_HLO_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
        if name in os.environ:
            os.environ[name] = str(Path(os.environ[name]) / f"pp_native_v1_tp{tp}_stage{stage_index}")

    if "TORCH_NEURONX_HLO_CACHE_DIR" in os.environ:
        hlo_cache.CACHE_DIR = os.environ["TORCH_NEURONX_HLO_CACHE_DIR"]
        Path(hlo_cache.CACHE_DIR).mkdir(parents=True, exist_ok=True)

    original_resolve = collective_legalization._get_process_group_ranks
    original_create = cpp_backend.create_neuron_cpp_backend
    original_compile = torch_neuronx._C.compile_graph

    @functools.wraps(original_resolve)
    def resolve(group_name):
        # Resolve strictly. Native's original helper falls back to WORLD when
        # resolution fails, which would turn a local reduction into a global one.
        pg = dist.distributed_c10d._resolve_process_group(group_name)
        ranks = dist.get_process_group_ranks(pg)
        return local_replica_groups([ranks], stage_index=stage_index, tp=tp)

    @functools.wraps(original_create)
    def create(store, options, group_rank, size, global_world_size):
        groups = local_replica_groups(
            [list(options.global_ranks_in_group)], stage_index=stage_index, tp=tp
        )
        # Only backend options change. The c10d PG and its Gloo backend retain
        # the original global rank identities.
        options.global_ranks_in_group = groups[0]
        return original_create(store, options, group_rank, size, tp)

    @functools.wraps(original_compile)
    def compile_graph(key, bytecode, has_collectives, *args, **kwargs):
        digest = hashlib.sha256(bytecode).hexdigest()
        root = Path(os.environ.get("TORCH_NEURONX_NEFF_CACHE_DIR", "/tmp/neuron_native"))
        root = root / f"pipeline_audit_stage{stage_index}_rank{rank}"
        root.mkdir(parents=True, exist_ok=True)
        # Preserve the exact submission even when the audit rejects it.
        (root / f"{digest}.mlirbc").write_bytes(bytecode)
        evidence = audit_native_bytecode(bytecode, tp)
        evidence.update(stage=stage_index, rank=rank, tp=tp, sha256=digest,
                        boundary="torch_neuronx._C.compile_graph")
        (root / f"{digest}.json").write_text(json.dumps(evidence, indent=2))
        return original_compile(key, bytecode, has_collectives, *args, **kwargs)

    collective_legalization._get_process_group_ranks = resolve
    cpp_backend.create_neuron_cpp_backend = create
    torch_neuronx._C.compile_graph = compile_graph
    _INSTALLED = identity
