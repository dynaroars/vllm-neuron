# SPDX-License-Identifier: Apache-2.0
"""Prepare the stable parts of a synchronous single-request decode call."""

import weakref

import torch

from vllm_neuron import envs


class SingleTokenMetadata:
    """Cache one request's per-layer metadata, refreshing every mutable tensor."""

    def __init__(self, runner, build):
        self.runner = weakref.proxy(runner)
        self.build = weakref.WeakMethod(build)
        self.cached = None

    def __call__(
        self,
        padded_num_reqs,
        total_num_scheduled_tokens,
        max_query_len,
        max_num_draft_tokens,
        cached_seq_len=0,
        max_decode_ctx_len=0,
        token_to_request=None,
        valid_token_counts=None,
    ):
        runner = self.runner
        args = (
            padded_num_reqs,
            total_num_scheduled_tokens,
            max_query_len,
            max_num_draft_tokens,
            cached_seq_len,
            max_decode_ctx_len,
            token_to_request,
            valid_token_counts,
        )
        if not (
            padded_num_reqs == total_num_scheduled_tokens == max_query_len == 1
            and max_num_draft_tokens == 0
            and token_to_request is None
            and valid_token_counts is None
            and len(runner.input_batch.req_ids) == 1
            and not runner.neuron_config.decode_context_length_buckets
            and not runner.neuron_config.kv_segment_size_buckets
        ):
            self.cached = None
            return self.build()(*args)

        request = runner.input_batch.req_ids[0]
        blocks = runner.input_batch.block_table.block_tables
        tables = tuple(block.block_table.gpu for block in blocks)
        if self.cached is not None:
            model, config, previous_request, previous, groups, metadata = self.cached
            if (
                model() is runner.model
                and config is runner.kv_cache_config
                and request == previous_request
                and len(tables) == len(previous)
                and all(a is b for a, b in zip(tables, previous))
            ):
                for block, group in zip(blocks, groups, strict=True):
                    group["slot_mapping"] = block.slot_mapping.gpu[:1]
                    group["cached_seq_len"] = torch.tensor(
                        [[cached_seq_len]], dtype=torch.int32, device=runner.device
                    )
                if envs.VLLM_NEURON_VALIDATE_CACHE_METADATA:
                    runner._validate_attention_metadata(metadata)
                return metadata

        self.cached = None
        metadata = self.build()(*args)
        specs = runner.kv_cache_config.kv_cache_groups
        if (
            metadata
            and len(specs) == len(blocks)
            and all(spec.layer_names for spec in specs)
        ):
            groups = tuple(metadata[spec.layer_names[0]] for spec in specs)
            if all(
                group["kv_segment_size"] == 0
                and "swa_kv_pos_offset" not in group
                and "raw_block_table_tensor" not in group
                for group in groups
            ):
                self.cached = (
                    weakref.ref(runner.model),
                    runner.kv_cache_config,
                    request,
                    tables,
                    groups,
                    metadata,
                )
        return metadata
