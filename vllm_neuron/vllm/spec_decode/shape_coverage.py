"""Say which shape was never warmed, instead of letting torch.compile guess.

A draft graph that marks its extents static (MTP must: a symbolic extent
cannot be lowered to HLO) is only correct if warmup covered every shape the
runtime produces. Miss one and ``torch.compile`` retraces, the
``fail_on_recompile`` stance turns that into

    RuntimeError: Detected recompile when torch.compile stance is
    'fail_on_recompile'. filename: '.../torch/_dynamo/external_utils.py',
    function name: 'inner', line number: 67

which names the shape, the tensor, and the call site: none of them. Finding
the gap by adding a candidate shape and re-serving costs one device run per
guess.

So record the signature of every warmup call and compare the runtime call
against that set directly. The shapes are known on both sides before the
compiled callable is entered, so the gap is a set difference -- not a search.
When it is non-empty this raises, naming the runtime shape, the closest
warmed shape, and the entries that differ.

Kept separate from any one proposer: the invariant belongs to every
statically-specialized draft graph, and the diff logic is worth testing
without a model.
"""

from __future__ import annotations

import logging

import torch


logger = logging.getLogger(__name__)

# One flattened ``(name, spec)`` pair per tensor reachable from the call's
# kwargs, where ``spec`` is what Dynamo actually guards on: shape, dtype and
# device type. Dtype belongs here because a guard failure on dtype is exactly
# as fatal as one on shape, and ``_build_synthetic_inputs`` hardcodes its
# dtypes -- so a target whose hidden states come back in another precision
# would retrace with every extent nonetheless matching.
#
# ``None`` for a non-tensor, whose value we deliberately do not fold in: a
# Python scalar that varies is a different problem, and folding it in would
# report the two as one.
Spec = tuple[tuple[int, ...], str, str]
Entry = tuple[str, Spec | None]
Signature = tuple[Entry, ...]


def flatten_shapes(value: object, prefix: str = "") -> list[Entry]:
    """Every tensor shape under ``value``, keyed by its path.

    Recurses dicts and sequences so attention metadata is covered as
    thoroughly as the top-level arguments -- ``slot_mapping`` living one dict
    down is exactly the kind of entry that differs between warmup and runtime.
    """
    if torch.is_tensor(value):
        return [(prefix, (tuple(value.shape), str(value.dtype), value.device.type))]
    if isinstance(value, dict):
        out: list[Entry] = []
        for key in sorted(value, key=str):
            out.extend(flatten_shapes(value[key], f"{prefix}.{key}" if prefix else str(key)))
        return out
    if isinstance(value, (list, tuple)):
        out = []
        for index, item in enumerate(value):
            out.extend(flatten_shapes(item, f"{prefix}[{index}]"))
        return out
    return [(prefix, None)]


def signature_of(kwargs: dict) -> Signature:
    return tuple(flatten_shapes(kwargs))


def _describe_spec(spec: Spec | None) -> str:
    if spec is None:
        return "-"
    shape, dtype, device = spec
    return f"{list(shape)}:{dtype.removeprefix('torch.')}@{device}"


def _describe(signature: Signature) -> str:
    return ", ".join(
        f"{name}={_describe_spec(spec)}" for name, spec in signature if spec is not None
    )


class UnwarmedShapeError(RuntimeError):
    """A runtime call shape that warmup never traced."""


class ShapeCoverage:
    """Warmup records; runtime checks.

    Checking is a dict lookup on the common path, so it stays in the decode
    loop rather than behind a debug flag -- the failure it explains is fatal,
    and it is only observable at runtime.
    """

    def __init__(self, label: str) -> None:
        self.label = label
        self.warmed: set[Signature] = set()

    def record(self, kwargs: dict) -> Signature:
        signature = signature_of(kwargs)
        if signature not in self.warmed:
            self.warmed.add(signature)
            logger.debug("%s warmed shape: %s", self.label, _describe(signature))
        return signature

    def check(self, kwargs: dict) -> None:
        if not self.warmed:
            # Nothing was recorded: either warmup was skipped for this run or
            # the caller only ever checks. Staying quiet is right -- raising
            # would turn "no warmup" into a spurious shape complaint.
            return
        signature = signature_of(kwargs)
        if signature in self.warmed:
            return
        raise UnwarmedShapeError(self._message(signature))

    def _message(self, signature: Signature) -> str:
        closest, differences = self._closest(signature)
        lines = [
            f"{self.label} was called with a shape warmup never traced, so "
            f"torch.compile would retrace it and the 'fail_on_recompile' "
            f"stance would abort the request.",
            f"  runtime: {_describe(signature)}",
        ]
        if closest is not None:
            lines.append(f"  closest warmed: {_describe(closest)}")
            lines.append("  differs in:")
            lines.extend(
                f"    {name}: warmed {_describe_spec(warmed)}"
                f" != runtime {_describe_spec(runtime)}"
                for name, warmed, runtime in differences
            )
        lines.append(
            f"  {len(self.warmed)} shape(s) warmed. Add this combination to "
            f"warmup rather than relaxing the static marking: a symbolic "
            f"extent cannot be lowered to HLO."
        )
        return "\n".join(lines)

    def _closest(
        self, signature: Signature
    ) -> tuple[Signature | None, list[tuple[str, Spec | None, Spec | None]]]:
        """The warmed signature sharing the most entries, and what differs.

        Picking a nearest neighbour rather than dumping every warmed shape:
        the answer is nearly always one or two entries away from a shape that
        *was* warmed, and that pair is the whole diagnosis.
        """
        best: Signature | None = None
        best_differences: list[tuple[str, Spec | None, Spec | None]] = []
        runtime_by_name = dict(signature)
        for candidate in self.warmed:
            candidate_by_name = dict(candidate)
            names = set(candidate_by_name) | set(runtime_by_name)
            differences = [
                (name, candidate_by_name.get(name), runtime_by_name.get(name))
                for name in sorted(names)
                if candidate_by_name.get(name) != runtime_by_name.get(name)
            ]
            if best is None or len(differences) < len(best_differences):
                best, best_differences = candidate, differences
        return best, best_differences
