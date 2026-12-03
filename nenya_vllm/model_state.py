# SPDX-License-Identifier: Apache-2.0
"""Model-runner state for Nenya: the n-gram context Engram hashes across chunk boundaries.

Engram's 3-gram at position t needs the token ids at t-1 and t-2. Inside the current chunk they are in input_ids;
at the start of a chunk (and for every decode step) they are earlier tokens of the request, which the runner keeps
on the GPU (`req_states.all_token_ids`). Every step this state gathers, per request, the CTX ids just before the
chunk (oldest first; <|endoftext|> before position 0, which hashes to Engram's pad id) into a fixed-address buffer
that the model receives with a matching query_start_loc. Adapted from vLLM v0.33.0's Qwen4ExpModelState (its
per-layer n-gram embedding has the same need); rollback-safe because it re-reads the history every step.
"""

import os
from typing import Any

import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
from vllm.v1.worker.gpu.states import RequestState

from nenya_vllm.layers.gdn2 import STEP as _GDN_STEP
from nenya_vllm.ops.ngram_rows import nenya_step_inputs

# the per-step n-gram context and query_start_loc buffer from one kernel launch instead of 13 PyTorch ops
# (NENYA_STEP_INPUTS_KERNEL=0: version 0.1's ops)
STEP_INPUTS_KERNEL = os.environ.get("NENYA_STEP_INPUTS_KERNEL", "1") == "1"
# reuse the stateful groups' attention metadata across decode steps of an unchanged batch (NenyaModelState.prepare_attn)
ATTN_REUSE = os.environ.get("NENYA_ATTN_REUSE", "1") == "1"


class NenyaModelState(MambaHybridModelState):
    def __init__(self, vllm_config: VllmConfig, model: nn.Module, encoder_cache: EncoderCache | None,
                 device: torch.device) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        self._attn_reuse = None          # (key, metadata by layer name, the stateful groups' ids) of the last step
        self._stateful_groups = None     # ids of the cache groups of the GDN-2 state type
        config = self.model_config.hf_text_config
        self.ngram_context_len = max(config.engram_ngram_orders) - 1
        self.fill_token_id = int(config.eot_token_id)
        self.ngram_context = torch.full((self.max_num_reqs, self.ngram_context_len), self.fill_token_id,
                                        dtype=torch.int32, device=self.device)
        self.ngram_offsets = torch.arange(-self.ngram_context_len, 0, dtype=torch.int64, device=self.device)
        self.engram_query_start_loc = torch.zeros(self.max_num_reqs + 1, dtype=torch.int32, device=self.device)

    def prepare_attn(self, input_batch: InputBatch, cudagraph_mode, block_tables, slot_mappings, attn_groups,
                     kv_cache_config, for_capture: bool = False, ubatch_idx: int = 0,
                     model_specific_attn_metadata=None) -> dict[str, Any]:
        """vLLM's per-step attention metadata, with the stateful (GDN-2 type) groups' part reused from the previous
        step while nothing about it can have changed.

        For a decode-only step under a FULL CUDA graph the metadata of a stateful group is the state slot of each
        request, which the group's builder copies into the buffer the captured kernels read. That is the same from
        step to step while the batch holds the same requests in the same order with the same padding and (with
        prefix caching, where a request moves to a new state block every block_size tokens) every request is still
        in the same block. vLLM rebuilds it every step for every group anyway: 0.21 ms per step on a Ryzen 7
        7800X3D, a fifth of the engine's host time at one stream. Here only the attention group's
        metadata is rebuilt on such steps (by vLLM's own code, given the stateful groups as empty); any other step
        -- a request added, finished or reordered, a prefill, a block boundary, a capture -- takes the full build.
        NENYA_ATTN_REUSE=0 switches this off."""
        from vllm.config.compilation import CUDAGraphMode

        if (not ATTN_REUSE or cudagraph_mode != CUDAGraphMode.FULL or for_capture or ubatch_idx != 0
                or model_specific_attn_metadata is not None or self.vllm_config.num_speculative_tokens > 0
                or self.recoverssm is not None or input_batch.num_reqs == 0):
            self._attn_reuse = None
            return super().prepare_attn(input_batch, cudagraph_mode, block_tables, slot_mappings, attn_groups,
                                        kv_cache_config, for_capture, ubatch_idx, model_specific_attn_metadata)
        n = input_batch.num_reqs
        key = [n, input_batch.num_reqs_after_padding, input_batch.num_tokens_after_padding,
               input_batch.idx_mapping_np[:n].tobytes()]
        if self._align_mode:
            # the state block each request is in: it changes when the request crosses a block boundary
            block = self.cache_config.mamba_block_size
            seq = input_batch.seq_lens_cpu_upper_bound[:n]
            key.append(((seq - 1) // block).numpy().tobytes() if isinstance(seq, torch.Tensor)
                       else ((seq - 1) // block).tobytes())
        reuse = self._attn_reuse
        if reuse is None or reuse[0] != key:
            metadata = super().prepare_attn(input_batch, cudagraph_mode, block_tables, slot_mappings, attn_groups,
                                            kv_cache_config, for_capture, ubatch_idx, model_specific_attn_metadata)
            if self._stateful_groups is None:
                from vllm.v1.worker.mamba_utils import get_mamba_group_ids, get_mamba_groups

                self._stateful_groups = frozenset(get_mamba_group_ids(get_mamba_groups(kv_cache_config)))
            stateful = self._stateful_groups
            self._attn_reuse = (key, metadata, stateful) if stateful else None
            return metadata
        _, cached, stateful = reuse
        fresh = super().prepare_attn(input_batch, cudagraph_mode, block_tables, slot_mappings,
                                     [[] if i in stateful else g for i, g in enumerate(attn_groups)],
                                     kv_cache_config, for_capture, ubatch_idx, model_specific_attn_metadata)
        metadata = dict(cached)              # the stateful layers keep their entries,
        metadata.update(fresh)               # the attention layers get this step's
        self._attn_reuse = (key, metadata, stateful)
        return metadata

    def _prepare_ngram_context(self, input_batch: InputBatch, req_states: RequestState) -> torch.Tensor:
        num_reqs = input_batch.num_reqs
        context = self.ngram_context
        context.fill_(self.fill_token_id)
        if num_reqs == 0:
            return context
        request_indices = input_batch.idx_mapping[:num_reqs].long()
        context_end = req_states.num_computed_tokens.gpu[request_indices].long()
        token_indices = context_end.unsqueeze(1) + self.ngram_offsets
        valid = token_indices >= 0
        token_indices.clamp_min_(0)
        tokens = req_states.all_token_ids.gpu[request_indices.unsqueeze(1), token_indices]
        context[:num_reqs].copy_(torch.where(valid, tokens, tokens.new_full((), self.fill_token_id)))
        return context

    def prepare_inputs(self, input_batch: InputBatch, req_states: RequestState) -> dict[str, Any]:
        model_inputs = super().prepare_inputs(input_batch, req_states)
        # the longest sequence of this step, for the GDN-2 layers' choice of prefill kernels (layers/gdn2.py)
        num_reqs = input_batch.num_reqs
        _GDN_STEP["max_query_len"] = int(input_batch.num_scheduled_tokens[:num_reqs].max()) if num_reqs else 0
        num_reqs_padded = input_batch.num_reqs_after_padding
        qsl = self.engram_query_start_loc
        if STEP_INPUTS_KERNEL and input_batch.idx_mapping.dtype == torch.int64 \
                and input_batch.query_start_loc.dtype == torch.int32:
            # the context and the fixed-size query_start_loc in one launch (ops/ngram_rows.nenya_step_inputs)
            nenya_step_inputs(input_batch.idx_mapping, req_states.num_computed_tokens.gpu,
                              req_states.all_token_ids.gpu, input_batch.query_start_loc, self.ngram_context, qsl,
                              num_reqs, num_reqs_padded, self.fill_token_id)
            model_inputs.update(query_start_loc=qsl, ngram_context=self.ngram_context)
            return model_inputs
        qsl[: num_reqs_padded + 1].copy_(input_batch.query_start_loc)
        # unused capacity = trailing zero-length requests
        qsl[num_reqs_padded + 1:].copy_(input_batch.query_start_loc[-1])
        model_inputs.update(query_start_loc=qsl, ngram_context=self._prepare_ngram_context(input_batch, req_states))
        return model_inputs

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        model_inputs = super().prepare_dummy_inputs(num_reqs, num_tokens)
        _GDN_STEP["max_query_len"] = -(-num_tokens // max(num_reqs, 1))
        qsl = self.engram_query_start_loc
        qsl[0] = 0
        per_req, extra = divmod(num_tokens, num_reqs)
        lens = torch.full((num_reqs,), per_req, dtype=qsl.dtype, device=qsl.device)
        if extra > 0:
            lens[-extra:] += 1
        torch.cumsum(lens, dim=0, out=qsl[1:num_reqs + 1])
        qsl[num_reqs + 1:].fill_(num_tokens)
        self.ngram_context.fill_(self.fill_token_id)
        model_inputs.update(query_start_loc=qsl, ngram_context=self.ngram_context)
        return model_inputs
