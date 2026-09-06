# SPDX-License-Identifier: Apache-2.0
"""Pipeline-parallel stage descriptor and layer partitioning.

Pipeline parallelism on Neuron assigns a *contiguous* run of decoder layers to
each stage and keeps tensor parallelism inside the stage. This module owns the
two facts every other component needs to agree on:

* which global decoder-layer IDs a stage owns, and
* how a global rank maps onto its stage-local position.

Both are deliberately dependency-free (no torch.distributed, no vLLM) so the
partitioning rules can be tested on a bare interpreter, and so the descriptor
can be built once at worker start and read from the model, the runner, the
compile backend and the collective lowering without any of them re-deriving it.

Rank ordering is **stage-major**, matching vLLM's own layout
(``initialize_model_parallel`` reshapes the world as
``[..., PP, TP]`` with TP fastest-varying)::

    global_rank = pp_rank * tensor_parallel_size + tp_rank

so stage ``k`` owns the contiguous rank window
``[k * TP, (k + 1) * TP)`` and rank ``r``'s stage-local position is
``r % TP``. Every Neuron collective stays inside one such window; only
activations and control messages cross between windows, over Gloo/TCP.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "PipelineStage",
    "partition_layers",
    "get_pipeline_stage",
    "set_pipeline_stage",
    "reset_pipeline_stage",
    "pipeline_is_enabled",
    "pipeline_stage_or_none",
]


def partition_layers(
    num_layers: int,
    num_stages: int,
    layer_counts: list[int] | None = None,
) -> list[int]:
    """Return the per-stage decoder-layer counts for a contiguous partition.

    With ``layer_counts`` unset the layers are split as evenly as possible and
    the remainder goes to the *earlier* stages, so stage 0 is never lighter
    than stage N-1. That ordering matters: stage 0 additionally carries the
    token embedding and the last stage carries the final norm plus the LM head,
    and of those the LM head is by far the larger, so giving the remainder to
    the front keeps the two ends closer in footprint than the reverse would.

    Args:
        num_layers: Total decoder layers in the model.
        num_stages: Number of pipeline stages.
        layer_counts: Optional explicit per-stage counts. Must have one entry
            per stage, every entry positive, and sum to ``num_layers``.

    Returns:
        A list of ``num_stages`` positive layer counts summing to ``num_layers``.

    Raises:
        ValueError: If the request cannot be satisfied — including the case
            where ``num_stages`` exceeds ``num_layers``, which would leave a
            stage with no layers to run.
    """
    if not isinstance(num_layers, int) or num_layers < 1:
        raise ValueError(f"num_layers must be a positive integer, got {num_layers!r}")
    if not isinstance(num_stages, int) or num_stages < 1:
        raise ValueError(f"num_stages must be a positive integer, got {num_stages!r}")

    if layer_counts is None:
        if num_stages > num_layers:
            raise ValueError(
                f"pipeline_parallel_size ({num_stages}) exceeds the model's "
                f"decoder-layer count ({num_layers}): every stage must own at "
                "least one layer. Reduce --pipeline-parallel-size."
            )
        base, remainder = divmod(num_layers, num_stages)
        return [base + 1 if i < remainder else base for i in range(num_stages)]

    counts = list(layer_counts)
    if len(counts) != num_stages:
        raise ValueError(
            f"neuron_config.pipeline_layer_counts has {len(counts)} entries but "
            f"pipeline_parallel_size is {num_stages}: pass exactly one count "
            "per stage."
        )
    for i, count in enumerate(counts):
        if not isinstance(count, int) or isinstance(count, bool) or count < 1:
            raise ValueError(
                f"neuron_config.pipeline_layer_counts[{i}] = {count!r} is not a "
                "positive integer. Every stage must own at least one layer; "
                "empty stages are rejected."
            )
    if sum(counts) != num_layers:
        raise ValueError(
            f"neuron_config.pipeline_layer_counts sums to {sum(counts)} but the "
            f"model has {num_layers} decoder layers. The counts must partition "
            "the layers exactly — no layer may be dropped or duplicated."
        )
    return counts


@dataclass(frozen=True)
class PipelineStage:
    """Immutable description of one pipeline stage's share of the model.

    Attributes:
        stage_index: This stage's index, ``0 <= stage_index < num_stages``.
        num_stages: Total number of pipeline stages (``pipeline_parallel_size``).
        first_layer: First **global** decoder-layer ID this stage owns.
        end_layer: One past the last global decoder-layer ID this stage owns,
            so the owned interval is ``[first_layer, end_layer)``.
        num_layers: Total decoder layers in the whole model, across all stages.
        tensor_parallel_size: TP degree, equal on every stage.
        layer_counts: The full partition, one count per stage. Carried so any
            component can describe the *whole* partition (for cache keys,
            error messages, logs) without a second source of truth.
    """

    stage_index: int
    num_stages: int
    first_layer: int
    end_layer: int
    num_layers: int
    tensor_parallel_size: int = 1
    layer_counts: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not 0 <= self.stage_index < self.num_stages:
            raise ValueError(
                f"stage_index {self.stage_index} out of range for "
                f"num_stages {self.num_stages}"
            )
        if not 0 <= self.first_layer < self.end_layer <= self.num_layers:
            raise ValueError(
                f"stage {self.stage_index} owns the empty or out-of-range layer "
                f"interval [{self.first_layer}, {self.end_layer}) of "
                f"{self.num_layers} layers"
            )
        if self.tensor_parallel_size < 1:
            raise ValueError(
                f"tensor_parallel_size must be positive, got "
                f"{self.tensor_parallel_size}"
            )

    # ── Construction ─────────────────────────────────────────────────────

    @classmethod
    def build(
        cls,
        stage_index: int,
        num_stages: int,
        num_layers: int,
        layer_counts: list[int] | None = None,
        tensor_parallel_size: int = 1,
    ) -> "PipelineStage":
        """Build the descriptor for ``stage_index`` from the partition rules."""
        counts = partition_layers(num_layers, num_stages, layer_counts)
        first = sum(counts[:stage_index])
        return cls(
            stage_index=stage_index,
            num_stages=num_stages,
            first_layer=first,
            end_layer=first + counts[stage_index],
            num_layers=num_layers,
            tensor_parallel_size=tensor_parallel_size,
            layer_counts=tuple(counts),
        )

    @classmethod
    def single(cls, num_layers: int, tensor_parallel_size: int = 1) -> "PipelineStage":
        """The degenerate PP=1 descriptor: one stage owning every layer."""
        return cls(
            stage_index=0,
            num_stages=1,
            first_layer=0,
            end_layer=num_layers,
            num_layers=num_layers,
            tensor_parallel_size=tensor_parallel_size,
            layer_counts=(num_layers,),
        )

    # ── Ownership ────────────────────────────────────────────────────────

    @property
    def is_first(self) -> bool:
        """True on the stage that owns the token embedding."""
        return self.stage_index == 0

    @property
    def is_last(self) -> bool:
        """True on the stage that owns the final norm, LM head and sampler."""
        return self.stage_index == self.num_stages - 1

    @property
    def enabled(self) -> bool:
        """True when the model is actually split (``num_stages > 1``)."""
        return self.num_stages > 1

    @property
    def num_owned_layers(self) -> int:
        return self.end_layer - self.first_layer

    @property
    def layer_ids(self) -> range:
        """The global decoder-layer IDs this stage owns, in order."""
        return range(self.first_layer, self.end_layer)

    def owns_layer(self, global_layer_id: int) -> bool:
        return self.first_layer <= global_layer_id < self.end_layer

    # ── Rank mapping ─────────────────────────────────────────────────────
    #
    # Neuron collectives are stage-local: the runtime on a stage sees exactly
    # ``tensor_parallel_size`` participants numbered 0..TP-1, whatever the
    # global rank window is. Everything that reaches the runtime -- executable
    # device IDs and counts, and the replica groups lowered into HLO -- must be
    # expressed in that stage-local numbering, or stage 1 would ask for replica
    # 2 of a 2-replica communicator.

    @property
    def first_global_rank(self) -> int:
        """Lowest global rank belonging to this stage."""
        return self.stage_index * self.tensor_parallel_size

    def to_stage_local_rank(self, global_rank: int) -> int:
        """Map a global rank to its 0-based position within its own stage."""
        return global_rank % self.tensor_parallel_size

    def to_stage_local_ranks(self, global_ranks: list[int]) -> list[int]:
        """Map a replica group of global ranks into stage-local numbering.

        Every rank in a Neuron collective group must live on this stage — a
        collective that spanned stages would need device-to-device transport
        across the pipeline boundary, which this design deliberately does not
        provide (only activations cross, over TCP). A group that escapes the
        stage is a bug in group construction, so it is rejected here rather
        than silently renumbered into a group that happens to be in range.
        """
        low = self.first_global_rank
        high = low + self.tensor_parallel_size
        for rank in global_ranks:
            if not low <= rank < high:
                raise ValueError(
                    f"collective replica group {global_ranks} crosses a pipeline "
                    f"stage boundary: stage {self.stage_index} spans global ranks "
                    f"[{low}, {high}). Neuron collectives must stay within a "
                    "stage; only activations cross stages, over TCP."
                )
        return [rank - low for rank in global_ranks]

    # ── Naming ───────────────────────────────────────────────────────────

    def signature(self) -> str:
        """A stable string identifying this stage's share of the model.

        Used to namespace compile artifacts and capture directories so two
        same-shaped stages (equal layer counts, equal TP) never collide on one
        cache entry or overwrite each other's captures.
        """
        counts = "-".join(str(c) for c in self.layer_counts)
        return (
            f"pp{self.stage_index}of{self.num_stages}"
            f"_L{self.first_layer}-{self.end_layer}"
            f"_tp{self.tensor_parallel_size}"
            f"_part{counts}"
        )

    def describe(self) -> str:
        """Human-readable one-liner for logs and error messages."""
        return (
            f"pipeline stage {self.stage_index}/{self.num_stages} owning decoder "
            f"layers [{self.first_layer}, {self.end_layer}) of {self.num_layers} "
            f"(TP={self.tensor_parallel_size}, first={self.is_first}, "
            f"last={self.is_last})"
        )


# ---------------------------------------------------------------------------
# Process-wide descriptor
# ---------------------------------------------------------------------------
#
# One worker process serves exactly one stage for its whole life, so the
# descriptor is process-wide state rather than something threaded through every
# call site. It is set once during distributed init and read everywhere else.

_PIPELINE_STAGE: PipelineStage | None = None


def set_pipeline_stage(stage: PipelineStage) -> None:
    """Install this process's stage descriptor.

    Idempotent for an identical descriptor so a re-init (the MPExecutor test
    path re-runs parallel setup) is not an error, but a *changed* descriptor is
    rejected: the model, the KV caches and the compiled graphs are all built
    against the descriptor that was current when they were created.
    """
    global _PIPELINE_STAGE
    if _PIPELINE_STAGE is not None and _PIPELINE_STAGE != stage:
        raise RuntimeError(
            f"pipeline stage already set to {_PIPELINE_STAGE.describe()}; "
            f"refusing to replace it with {stage.describe()}"
        )
    _PIPELINE_STAGE = stage


def reset_pipeline_stage() -> None:
    """Clear the descriptor. For teardown and tests."""
    global _PIPELINE_STAGE
    _PIPELINE_STAGE = None


def pipeline_stage_or_none() -> PipelineStage | None:
    """Return the descriptor, or None if it was never set."""
    return _PIPELINE_STAGE


def get_pipeline_stage() -> PipelineStage:
    """Return the descriptor, raising if distributed init has not run.

    Callers that may run before init (CPU-only unit paths, tooling) should use
    :func:`pipeline_stage_or_none` and fall back to a PP=1 assumption.
    """
    if _PIPELINE_STAGE is None:
        raise RuntimeError(
            "pipeline stage descriptor is not initialized; "
            "init_neuron_distributed_environment() must run first"
        )
    return _PIPELINE_STAGE


def pipeline_is_enabled() -> bool:
    """True when a descriptor is installed and the model is split across stages."""
    return _PIPELINE_STAGE is not None and _PIPELINE_STAGE.enabled
