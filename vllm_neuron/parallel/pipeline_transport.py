# SPDX-License-Identifier: Apache-2.0
"""Activation transport between pipeline stages, over Gloo/TCP.

Only two things ever cross a pipeline-stage boundary in this design:

* the decoder hidden states handed from stage ``k`` to stage ``k+1``, and
* the control messages vLLM's own executor already exchanges.

Neither goes device-to-device. The sending rank materializes its activation
shard on the host, ships it through a Gloo process group over ordinary TCP, and
the receiving rank copies it back to its own Neuron device. That keeps every
Neuron collective inside a single stage and lets a stage boundary fall across a
host boundary with no EFA, NIXL or libfabric involvement.

Layout is preserved end to end. Rank ``t`` of stage ``k`` sends to rank ``t`` of
stage ``k+1`` — matching tensor-parallel positions — and the shard is sent
exactly as the model produced it: sequence-sharded ``[T/TP, H]`` during prefill,
replicated ``[T, H]`` during decode. Neither side reshapes, so the receiving
stage's first decoder layer sees precisely what the sending stage's last
decoder layer produced.

Every transfer is preceded by a fixed-width header carrying a magic word, the
step identity and the tensor's dtype and shape. The receiver checks all of it
against what it was about to run, so a desynchronized pipeline fails with a
specific message instead of consuming a correctly-sized buffer from the wrong
step.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

__all__ = [
    "PipelineTransport",
    "PipelineTransportError",
    "HEADER_WORDS",
    "MAX_ACTIVATION_DIMS",
]

#: Guards against reading a header out of a stream that has desynchronized.
_HEADER_MAGIC = 0x5650_4E50  # "VPNP": vllm-neuron pipeline

#: Hidden states are 2-D today ([tokens, hidden]); the header reserves room for
#: a little growth so a future 3-D activation does not need a wire change.
MAX_ACTIVATION_DIMS = 4

#: magic, step_id, dtype_code, ndim, then MAX_ACTIVATION_DIMS dimensions.
HEADER_WORDS = 4 + MAX_ACTIVATION_DIMS

#: Wire codes for the dtypes an activation boundary can carry. Explicit rather
#: than derived from a torch enum so the wire format cannot shift underneath a
#: mixed-version pipeline.
_DTYPE_TO_CODE: dict[torch.dtype, int] = {
    torch.bfloat16: 1,
    torch.float16: 2,
    torch.float32: 3,
}
_CODE_TO_DTYPE: dict[int, torch.dtype] = {v: k for k, v in _DTYPE_TO_CODE.items()}


class PipelineTransportError(RuntimeError):
    """Raised when a pipeline transfer fails, times out, or desynchronizes."""


@dataclass(frozen=True)
class _Header:
    step_id: int
    dtype: torch.dtype
    shape: tuple[int, ...]


def _encode_header(step_id: int, tensor: torch.Tensor) -> torch.Tensor:
    if tensor.dtype not in _DTYPE_TO_CODE:
        raise PipelineTransportError(
            f"activation dtype {tensor.dtype} is not supported by the pipeline "
            f"transport (supported: {sorted(str(d) for d in _DTYPE_TO_CODE)})"
        )
    if tensor.dim() > MAX_ACTIVATION_DIMS:
        raise PipelineTransportError(
            f"activation has {tensor.dim()} dimensions; the pipeline header "
            f"carries at most {MAX_ACTIVATION_DIMS}"
        )
    header = torch.zeros(HEADER_WORDS, dtype=torch.int64)
    header[0] = _HEADER_MAGIC
    header[1] = step_id
    header[2] = _DTYPE_TO_CODE[tensor.dtype]
    header[3] = tensor.dim()
    for i, size in enumerate(tensor.shape):
        header[4 + i] = size
    return header


def _decode_header(header: torch.Tensor) -> _Header:
    if int(header[0]) != _HEADER_MAGIC:
        raise PipelineTransportError(
            f"pipeline header magic mismatch (got {int(header[0])!r}): the "
            "activation stream is out of sync with its peer"
        )
    code = int(header[2])
    if code not in _CODE_TO_DTYPE:
        raise PipelineTransportError(f"unknown activation dtype code {code}")
    ndim = int(header[3])
    if not 0 <= ndim <= MAX_ACTIVATION_DIMS:
        raise PipelineTransportError(f"invalid activation rank {ndim} in header")
    return _Header(
        step_id=int(header[1]),
        dtype=_CODE_TO_DTYPE[code],
        shape=tuple(int(header[4 + i]) for i in range(ndim)),
    )


class PipelineTransport:
    """Point-to-point activation transfer between adjacent stages.

    One instance per worker. It knows only its two neighbours: the rank it
    receives activations from and the rank it sends them to, both at the same
    tensor-parallel position in the adjacent stage.

    Args:
        group: A Gloo process group spanning this rank's pipeline column (all
            stages at one TP position), created with a bounded timeout.
        prev_global_rank: Global rank to receive from; ``None`` on stage 0.
        next_global_rank: Global rank to send to; ``None`` on the last stage.
        timeout_seconds: The timeout the group was created with. Recorded only
            so failures can say what bound was exceeded — the enforcement lives
            in the process group itself.
    """

    def __init__(
        self,
        group,
        prev_global_rank: int | None,
        next_global_rank: int | None,
        timeout_seconds: float,
    ) -> None:
        self.group = group
        self.prev_global_rank = prev_global_rank
        self.next_global_rank = next_global_rank
        self.timeout_seconds = timeout_seconds

    # ── Sending ──────────────────────────────────────────────────────────

    def send_activations(self, hidden_states: torch.Tensor, step_id: int) -> None:
        """Ship ``hidden_states`` to the next stage.

        The tensor is materialized on the host first: the device copy forces
        the Neuron execution that produced it to complete, so the bytes on the
        wire are the ones the graph actually wrote. Layout is untouched.
        """
        if self.next_global_rank is None:
            raise PipelineTransportError(
                "send_activations called on the last pipeline stage, which has "
                "no successor"
            )
        host = hidden_states.detach().to("cpu").contiguous()
        header = _encode_header(step_id, host)
        try:
            dist.send(header, dst=self.next_global_rank, group=self.group)
            dist.send(host, dst=self.next_global_rank, group=self.group)
        except Exception as exc:  # noqa: BLE001 - re-raised with context below
            raise PipelineTransportError(
                f"failed sending activations {tuple(host.shape)} to rank "
                f"{self.next_global_rank} at step {step_id} "
                f"(timeout {self.timeout_seconds}s): {exc}"
            ) from exc
        logger.debug(
            "pipeline: sent %s %s to rank %d (step %d)",
            tuple(host.shape),
            host.dtype,
            self.next_global_rank,
            step_id,
        )

    # ── Receiving ────────────────────────────────────────────────────────

    def recv_activations(
        self,
        expected_shape: tuple[int, ...],
        expected_dtype: torch.dtype,
        device: torch.device,
        step_id: int,
    ) -> torch.Tensor:
        """Receive this step's activations and place them on ``device``.

        ``expected_shape``/``expected_dtype`` describe the input the local
        compiled graph is about to be run with. They are checked against the
        header before the payload is read, so a mismatch is reported as a
        mismatch rather than as a shape error deep inside the graph.
        """
        if self.prev_global_rank is None:
            raise PipelineTransportError(
                "recv_activations called on the first pipeline stage, which has "
                "no predecessor"
            )
        header = torch.zeros(HEADER_WORDS, dtype=torch.int64)
        try:
            dist.recv(header, src=self.prev_global_rank, group=self.group)
        except Exception as exc:  # noqa: BLE001 - re-raised with context below
            raise PipelineTransportError(
                f"failed receiving the activation header from rank "
                f"{self.prev_global_rank} at step {step_id} "
                f"(timeout {self.timeout_seconds}s): the upstream stage may have "
                f"died or stalled: {exc}"
            ) from exc

        meta = _decode_header(header)
        if meta.step_id != step_id:
            raise PipelineTransportError(
                f"pipeline step mismatch: expected step {step_id} but the "
                f"upstream stage sent step {meta.step_id}. The stages are "
                "processing different scheduler outputs."
            )
        if meta.dtype is not expected_dtype:
            raise PipelineTransportError(
                f"pipeline activation dtype mismatch at step {step_id}: "
                f"expected {expected_dtype}, upstream sent {meta.dtype}"
            )
        if meta.shape != tuple(expected_shape):
            raise PipelineTransportError(
                f"pipeline activation shape mismatch at step {step_id}: this "
                f"stage is running a graph expecting {tuple(expected_shape)}, "
                f"upstream sent {meta.shape}. The stages disagree on the "
                "current bucket."
            )

        host = torch.empty(meta.shape, dtype=meta.dtype)
        try:
            dist.recv(host, src=self.prev_global_rank, group=self.group)
        except Exception as exc:  # noqa: BLE001 - re-raised with context below
            raise PipelineTransportError(
                f"failed receiving activations {meta.shape} from rank "
                f"{self.prev_global_rank} at step {step_id} "
                f"(timeout {self.timeout_seconds}s): {exc}"
            ) from exc

        logger.debug(
            "pipeline: received %s %s from rank %d (step %d)",
            meta.shape,
            meta.dtype,
            self.prev_global_rank,
            step_id,
        )
        return host.to(device)
