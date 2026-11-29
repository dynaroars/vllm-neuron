# SPDX-License-Identifier: Apache-2.0
"""Store a decode batch's convolution history and recurrent state in their FP32 pages."""
import nki
import nki.isa as ni
import nki.language as nl
from torch_neuronx.nki_hop import wrap_nki


@nki.jit
def _store_states(page, page_bases, conv, state):
    batch, heads, keys, values = state.shape
    channels, window = conv.shape[1:]
    stripe = 128
    conv_length = channels * window
    state_length = heads * keys * values
    assert conv_length % (2 * stripe) == 0 and state_length % (2 * stripe) == 0
    backing = page.reshape((page.shape[0] * page.shape[1] // stripe, stripe))
    for row in range(batch):
        index = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        ni.dma_copy(dst=index, src=page_bases[row:row + 1, :])
        base = ni.register_alloc()
        ni.register_load(base, index)
        for part in range(2):
            length = conv_length if part == 0 else state_length
            start = 0 if part == 0 else conv_length
            rows_per_core = length // (2 * stripe)
            for tile in range((rows_per_core + 127) // 128):
                height = min(128, rows_per_core - tile * 128)
                pos = (nl.program_id(0) * rows_per_core + tile * 128) * stripe
                pattern = [[stripe, height], [1, stripe]]
                target = backing.ap(pattern, offset=start + pos, scalar_offset=base, indirect_dim=0)
                data = nl.ndarray((height, stripe), dtype=page.dtype, buffer=nl.sbuf)
                if part == 0:
                    ni.dma_copy(dst=data, src=conv.ap(pattern, offset=row * length + pos))
                else:
                    ni.dma_copy(dst=data, src=state.ap(pattern, offset=row * length + pos))
                ni.dma_copy(dst=target, src=data)
    return page


_store = wrap_nki(_store_states, alias_outputs_in_place=True)


def store_decode_state(page, indices, conv, state):
    # The scalar indirect offset indexes rows of the 128-column backing view.
    bases = (indices.int() * (page.shape[1] // 128)).reshape(-1, 1)
    updated = _store[2](page, bases, conv.float().contiguous(), state.contiguous())
    page.copy_(updated)
