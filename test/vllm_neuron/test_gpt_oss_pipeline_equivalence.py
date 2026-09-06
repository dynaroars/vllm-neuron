# SPDX-License-Identifier: Apache-2.0
"""Splitting the model across stages must not change what it says.

This is the acceptance gate for pipeline parallelism, and it runs on real
Neuron hardware: a tiny GPT-OSS BF16 model is served twice from the *same*
checkpoint with the same greedy sampling and the same prompts, once whole and
once cut into stages, and the two must emit the same token IDs.

Nothing here is a stand-in. The runs go through the production path end to end
-- config validation, layer partitioning, per-stage weight loading, per-stage KV
allocation, per-stage compilation and bootstrap, and the Gloo activation
transport between stages -- because every one of those is a place where a
partition can be subtly wrong in a way that still produces fluent output.

Each configuration runs in its own process: vLLM's parallel state, the Neuron
runtime and the pipeline stage descriptor are all installed once per process.

Gated on ``VLLM_NEURON_TEST_PIPELINE_E2E=1``: it needs as many free Neuron cores
as the largest pipeline degree, and it compiles every stage's graphs, which
takes minutes on a cold cache.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from .gpt_oss_tiny_checkpoint import (  # noqa: E402
    TINY_CONFIG,
    write_tiny_gpt_oss_checkpoint,
)
from .pipeline_equivalence_case import PROMPTS  # noqa: E402

pytestmark = pytest.mark.skipif(
    os.environ.get("VLLM_NEURON_TEST_PIPELINE_E2E") != "1",
    reason=(
        "requires Neuron cores and cold-cache compilation; "
        "set VLLM_NEURON_TEST_PIPELINE_E2E=1 to run"
    ),
)

NUM_LAYERS = TINY_CONFIG["num_hidden_layers"]

#: Cold compilation of four stages is minutes, not seconds.
CASE_TIMEOUT_S = 3600


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory) -> Path:
    """One tiny checkpoint, shared by every configuration under test.

    Shared deliberately: the whole point is that both runs read the same bytes,
    so a difference in output can only come from how the model was partitioned.
    """
    return write_tiny_gpt_oss_checkpoint(
        tmp_path_factory.mktemp("tiny-gpt-oss"), seed=0
    )


def run_case(checkpoint: Path, tmp_path: Path, tag: str, **kwargs) -> dict:
    """Serve the model once at the given pipeline degree, in a fresh process."""
    out = tmp_path / f"{tag}.json"
    cmd = [
        sys.executable,
        "-m",
        "test.vllm_neuron.pipeline_equivalence_case",
        "--model",
        str(checkpoint),
        "--out",
        str(out),
        "--pp",
        str(kwargs.get("pp", 1)),
        "--tp",
        str(kwargs.get("tp", 1)),
    ]
    if kwargs.get("layer_counts"):
        cmd += ["--layer-counts", ",".join(str(c) for c in kwargs["layer_counts"])]
    if kwargs.get("on_device_sampling"):
        cmd.append("--on-device-sampling")

    env = dict(os.environ)
    world = kwargs.get("pp", 1) * kwargs.get("tp", 1)
    env["NEURON_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(world))
    # A PP launch skips EFA discovery on its own; a PP=1 baseline on a host
    # without an EFA device needs to be told, or it fails before the model is
    # ever built. The comparison is unaffected either way -- EFA is a CPU
    # affinity optimization, and nothing on this path uses it.
    env.setdefault("NEURON_SKIP_EFA_AFFINITY", "1")

    proc = subprocess.run(
        cmd,
        cwd=Path(__file__).resolve().parents[2],
        env=env,
        capture_output=True,
        text=True,
        timeout=CASE_TIMEOUT_S,
    )
    if proc.returncode != 0 or not out.exists():
        pytest.fail(
            f"{tag} failed (exit {proc.returncode}).\n"
            f"--- stdout tail ---\n{proc.stdout[-4000:]}\n"
            f"--- stderr tail ---\n{proc.stderr[-8000:]}"
        )
    return json.loads(out.read_text())


@pytest.fixture(scope="module")
def baseline(checkpoint, tmp_path_factory) -> dict:
    """The whole model on one core: what the pipeline has to reproduce."""
    return run_case(
        checkpoint, tmp_path_factory.mktemp("pp1"), "pp1", pp=1, tp=1
    )


def test_the_baseline_actually_generates_something_to_compare(baseline):
    """A comparison against degenerate output would pass for the wrong reason.

    If the tiny model saturated into one repeated token, two runs would agree
    no matter what the pipeline did to the arithmetic. So the baseline has to
    be shown to discriminate before it is used as a reference.
    """
    generations = baseline["generations"]
    assert baseline["prompts"] == [list(p) for p in PROMPTS]
    assert len(generations) == len(PROMPTS)
    for tokens in generations:
        assert len(tokens) > 0
    assert generations[0] != generations[1], (
        "the two prompts produced identical output; the fixture has degenerated "
        f"into a constant and cannot detect a wrong partition: {generations}"
    )
    assert len(set(generations[0])) > 1 or len(set(generations[1])) > 1, (
        f"every generated token is the same: {generations}"
    )


@pytest.mark.parametrize("pp", [2, 4])
def test_pipeline_output_matches_the_single_stage_baseline(
    checkpoint, tmp_path_factory, baseline, pp
):
    """TP=1, PP=N must emit exactly the tokens TP=1, PP=1 emits.

    Exact equality, not a tolerance: with tensor parallelism at 1 the pipeline
    performs the identical sequence of layer applications on identical weights.
    The only things that change are where each layer lives and that the
    activations take a trip through host memory between stages -- and a bf16
    tensor copied to the host and back is bit-identical. Any difference at all
    means a layer ran in the wrong place, on the wrong weights, or under the
    wrong attention mask.
    """
    result = run_case(
        checkpoint, tmp_path_factory.mktemp(f"pp{pp}"), f"pp{pp}", pp=pp, tp=1
    )
    assert result["generations"] == baseline["generations"], (
        f"PP={pp} diverged from PP=1\n"
        f"  PP=1:  {baseline['generations']}\n"
        f"  PP={pp}: {result['generations']}"
    )


def test_tensor_parallelism_inside_the_stages_matches_too(
    checkpoint, tmp_path_factory
):
    """TP=2, PP=2 must reproduce TP=2, PP=1 -- the same TP, unsplit.

    This is the configuration where the stage-local numbering actually matters.
    With TP=1 a stage's communicator has one participant and every renumbering
    is trivially the identity; at TP=2, stage 1's ranks are global 2 and 3 and
    must present to the Neuron runtime as replicas 0 and 1 -- in the executable
    it loads, in the replica groups lowered into its HLO, and in its own CCOM
    bootstrap endpoint. It is also the only case that puts a *sequence-sharded*
    activation on the wire: with TP>1 prefill runs sequence-parallel, so each
    rank hands over ``[T/TP, H]`` rather than the full ``[T, H]``.

    The baseline here is deliberately TP=2, not the module-level TP=1 one.
    Changing the tensor-parallel degree reassociates the attention and MoE
    reductions, and in bf16 that shifts the low bits of the logits -- enough to
    flip a greedy argmax on a near-tie. That is a property of tensor
    parallelism, not of the pipeline, so holding TP fixed at 2 is what leaves
    the *split* as the only variable.

    Needs four Neuron cores, the same as the PP=4 case above.
    """
    base = run_case(
        checkpoint, tmp_path_factory.mktemp("tp2pp1"), "tp2_pp1", pp=1, tp=2
    )
    assert base["generations"][0] != base["generations"][1], (
        f"the TP=2 baseline is degenerate: {base['generations']}"
    )
    result = run_case(
        checkpoint, tmp_path_factory.mktemp("tp2pp2"), "tp2_pp2", pp=2, tp=2
    )
    assert result["generations"] == base["generations"], (
        "TP=2 PP=2 diverged from TP=2 PP=1\n"
        f"  TP=2 PP=1: {base['generations']}\n"
        f"  TP=2 PP=2: {result['generations']}"
    )


def test_on_device_sampling_matches_too(checkpoint, tmp_path_factory):
    """The plugin's *default* sampling path must also survive the split.

    Every other case here samples on the host so the comparison isolates the
    logits. That leaves the configuration an operator actually gets by default
    -- on-device sampling -- unexercised, and the sampler is one of the pieces
    that moves: it exists only on the last stage now. So this compares
    on-device PP=2 against on-device PP=1, its own baseline, rather than
    against the host-sampled one.
    """
    kwargs = dict(on_device_sampling=True)
    base = run_case(
        checkpoint,
        tmp_path_factory.mktemp("ods-pp1"),
        "ods_pp1",
        pp=1,
        tp=1,
        **kwargs,
    )
    result = run_case(
        checkpoint,
        tmp_path_factory.mktemp("ods-pp2"),
        "ods_pp2",
        pp=2,
        tp=1,
        **kwargs,
    )
    assert base["generations"][0] != base["generations"][1], (
        f"the on-device baseline is degenerate: {base['generations']}"
    )
    assert result["generations"] == base["generations"], (
        "on-device sampling diverged between PP=1 and PP=2\n"
        f"  PP=1: {base['generations']}\n"
        f"  PP=2: {result['generations']}"
    )


def test_an_uneven_partition_matches_too(checkpoint, tmp_path_factory, baseline):
    """Where the cuts fall must not matter, including on odd boundaries.

    ``[1, 5, 1, 1]`` puts stage 1 on layers 1..5 -- starting on an *odd* global
    index -- and gives stages 2 and 3 a single layer each, one even and one odd.
    A stage that renumbered its layers from zero would slide the attention
    window on the wrong ones, and a stage owning a single odd layer would look
    for a sliding-window mask it has no layer for.
    """
    layer_counts = [1, 5, 1, 1]
    assert sum(layer_counts) == NUM_LAYERS
    result = run_case(
        checkpoint,
        tmp_path_factory.mktemp("pp4-uneven"),
        "pp4_uneven",
        pp=4,
        tp=1,
        layer_counts=layer_counts,
    )
    assert result["generations"] == baseline["generations"], (
        f"the uneven partition {layer_counts} diverged from PP=1\n"
        f"  PP=1: {baseline['generations']}\n"
        f"  {layer_counts}: {result['generations']}"
    )
