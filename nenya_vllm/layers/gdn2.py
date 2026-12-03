# SPDX-License-Identifier: Apache-2.0
"""Nenya's Gated DeltaNet-2 token mixer as a vLLM stateful (mamba-type) layer.

The recurrence (fla 0.5.2, the version Nenya was trained with):
    S_t = (I - k_t (b_t * k_t)^T) Diag(exp(g_t)) S_{t-1} + k_t (w_t * v_t)^T,   o_t = S_t^T (q_t / sqrt(K))
with L2-normalised q and k, a channel-wise log-decay g = -exp(A_log) * softplus(f_b(f_a(x)) + dt_bias), and
channel-wise erase (b, key axis) and write (w, value axis) gates. Prefill runs fla's chunked kernel over the
batch's variable-length sequences with their cached states; decoding runs fla's recurrent kernel, which reads and
updates vLLM's state pool in place through the state indices.

Per-request state (vLLM mamba cache): the last 3 inputs of the q/k/v short convolutions (bf16) and the recurrent
state [12, 128, 128] in fp32 (training's precision; --mamba-ssm-cache-dtype bfloat16 halves it).

Like vLLM's OLMo-Hybrid GDN layer, the whole token mixer (projections, convolution, recurrence, output norm and
projection) is one custom op and a break point for breakable CUDA graphs -- except under PIECEWISE graphs (mixed
and prefill batches), where only the convolutions + recurrence break out (nenya_gdn2_core) and the projections,
output norm and projection are captured with the rest of the graph segment.
"""

import os
from collections.abc import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import MergedColumnParallelLinear, ReplicatedLinear, RowParallelLinear
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
    is_conv_state_dim_first,
)
from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn, causal_conv1d_update
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

# under vLLM's logger so INFO lines are shown (a logger named after this package has no handler)
logger = init_logger("vllm.nenya_vllm.gdn2")

# decode-only batches: in_proj -> one fused step kernel (ops/gdn2_decode.py) -> o_proj with the gated norm fused in
FUSED = os.environ.get("NENYA_FUSED_GDN", os.environ.get("NENYA_FUSED", "1")) == "1"
# batches with prefill tokens (version 0.1's rule, NENYA_GDN_PREFILL=tokens): up to this many tokens the varlen convolution +
# sequential recurrence (2 kernels), above fla's chunked kernels (fast on the GPU, ~0.5 ms of host time per layer
# and call)
SHORT_PREFILL_T = int(os.environ.get("NENYA_SHORT_PREFILL_T", "1024"))
# version 1.0's rule (NENYA_GDN_PREFILL=shape, the default): the batch's decoding rows go to the decode kernels, in place on
# the state pool, and its prefill sequences to whichever prefill path is cheaper for their shape (prefill_plan below).
# version 0.1 chose by the batch's token count alone: above 1,024 tokens every request, decoding ones included as one-token
# sequences, went through the chunked kernels with a gather and a scatter of all their states. Measured per layer on
# an RTX 5090: 256 decoding rows + one 1,024-token prompt 1,690 us
# chunked against ~500 us split; 64 x 128 tokens 1,332 us chunked, 849 us sequential; one 4,096-token prompt 669 us
# chunked, 1,493 us sequential.
PREFILL_RULE = os.environ.get("NENYA_GDN_PREFILL", "shape")
# a batch with at most this many decoding rows and no prefill sequence longer than SEQ_ALL_MAX_LEN runs the sequential
# kernels on everything (2 launches instead of 6)
SEQ_ALL_MAX_DECODES = int(os.environ.get("NENYA_GDN_SEQ_ALL_DECODES", "16"))
SEQ_ALL_MAX_LEN = int(os.environ.get("NENYA_GDN_SEQ_ALL_LEN", "160"))
# what one call of the chunked path costs however few tokens it gets, in us: it is ~15 kernel launches with Python
# work between them, so the host bounds it (measured 480 us on a Ryzen 7 7800X3D). Slower hosts have a higher floor;
# the layer measures its own at startup (_profile_core) and NENYA_GDN_CHUNK_FLOOR_US overrides it.
CHUNK_FLOOR_US = float(os.environ.get("NENYA_GDN_CHUNK_FLOOR_US", "0"))
_chunk_floor_us = [CHUNK_FLOOR_US or 480.0]
# what the model runner knows about the current step and the metadata does not carry: the longest sequence of the
# batch (model_state.NenyaModelState sets it before every forward pass; 0 = unknown)
STEP = {"max_query_len": 0}


def prefill_plan(n_seqs: int, max_len: int, tokens: int) -> str:
    """'sequential' or 'chunked' for n_seqs prefill sequences of `tokens` tokens in all, the longest max_len: the
    cheaper path by a cost model of one layer on an RTX 5090, in us.
    Sequential: a sequence's tokens run one after another, 0.35-1.05 us per token depending on the tile width chosen
    for the number of sequences (ops/gdn2_decode.varlen_config), and sequences run side by side up to ~0.115 us per
    token of the batch. Chunked: ~0.155 us per token plus the gather and scatter of each sequence's state, never
    under the host's floor."""
    if max_len <= 0:
        max_len = tokens                       # unknown: assume one long sequence
    per_step = 0.345 if n_seqs <= 2 else 0.64 if n_seqs <= 4 else 0.79 if n_seqs <= 12 else 1.05
    sequential = max(per_step * max_len, 0.115 * tokens) + 20.0
    chunked = max(_chunk_floor_us[0], 0.14 * tokens + 60.0) + 0.8 * n_seqs
    plan = "sequential" if sequential <= chunked else "chunked"
    PLAN_COUNTS[plan] += 1
    return plan


# how often each prefill path was chosen (per layer and step), for the measurement scripts
PLAN_COUNTS = {"sequential": 0, "chunked": 0}
# [metadata's prefill_query_start_loc, its first n_prefills + 1 entries]: one object per step (see _prefill_by_shape)
_QSL_P = [None, None]
# long prefills: the chunked kernels' inputs from one prep kernel (ops/gdn2_decode.gdn2_chunk_prep)
CHUNK_PREP = os.environ.get("NENYA_GDN_CHUNK_PREP", "1") == "1"
# decode-only batches up to this many tokens take _decode_fused; larger ones the general path (cuBLAS f_b / g_b, the
# gate kernel, fla's recurrent kernel), measured 3-5% faster from 64 sequences up on an RTX 5090: the fused recurrent
# kernel recomputes f_b and g_b in each of its 4 value-block programs per head (NENYA_GDN_DECODE_T overrides)
# (version 1.0: 56, from the sweep recorded at ops/decode_gemv.GEMV_MAX_T; version 0.1 had 32)
DECODE_FUSED_MAX_T = int(os.environ.get("NENYA_GDN_DECODE_T", "56"))
# under PIECEWISE CUDA graphs (mixed and prefill batches) only the convolutions + recurrence are an eager break; the
# projections, gated norm and o_proj are captured (NENYA_GDN_SPLIT=0: the whole layer is one eager op)
SPLIT_PIECEWISE = os.environ.get("NENYA_GDN_SPLIT", "1") == "1"


# Decode batches above DECODE_FUSED_MAX_T sequences write the recurrent state on every LAZY_R-th step only and keep
# the steps in between in a small per-sequence buffer (ops/gdn2_decode._gdn2_lazy_kernel): the state's memory traffic
# is what bounds the step kernel there (104 us per layer at 128 sequences on an RTX 5090). The buffer is a
# third state tensor, [H, 3 (LAZY_R - 1) + 1, K] fp32 = 61 KB at 4: it fits in the padding vLLM adds to the state page
# anyway (814 KB of state in a 901 KB page), so memory per sequence and the 1,280-token cache block do not change
# (LAZY_R = 5 would fit too; 6 would not). Same maths, sums associated differently: equal to fp32 rounding.
# NENYA_GDN_LAZY=1: the state is written every step and the state layout is version 0.1's.
LAZY_R = int(os.environ.get("NENYA_GDN_LAZY", "4"))


def gdn2_state_shape(num_heads: int, head_dim: int, conv_kernel: int) -> tuple[tuple[int, ...], ...]:
    from nenya_vllm.ops.gdn2_decode import lazy_rows

    conv_dim = 3 * num_heads * head_dim
    shapes = (MambaStateShapeCalculator._orient_conv_shape(conv_dim, conv_kernel - 1),
              (num_heads, head_dim, head_dim))
    if LAZY_R > 1:
        shapes += ((num_heads, lazy_rows(LAZY_R), head_dim),)
    return shapes


def gdn2_state_dtype(vllm_config: VllmConfig) -> tuple[torch.dtype, ...]:
    # conv state in the model dtype, recurrent state fp32 unless --mamba-ssm-cache-dtype says otherwise
    dtypes = MambaStateDtypeCalculator.kda_state_dtype(vllm_config.model_config.dtype,
                                                       vllm_config.cache_config.mamba_cache_dtype,
                                                       vllm_config.cache_config.mamba_ssm_cache_dtype)
    if LAZY_R > 1:
        if dtypes[1] != torch.float32:
            raise NotImplementedError("Nenya's write-behind recurrent state needs the fp32 state (the default): set "
                                      "NENYA_GDN_LAZY=1 to use --mamba-ssm-cache-dtype bfloat16")
        dtypes += (torch.float32,)
    return dtypes


class NenyaGatedDeltaNet2(nn.Module, MambaBase):
    def __init__(self, config, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__()
        self.prefix = prefix
        self.model_config = vllm_config.model_config
        self.cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        if vllm_config.speculative_config is not None:
            raise NotImplementedError("Nenya's GDN-2 layer does not support speculative decoding yet")
        d = config.hidden_size
        self.num_heads = H = config.num_attention_heads
        self.head_dim = K = config.linear_head_dim
        self.key_dim = self.value_dim = kd = H * K
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.norm_eps = config.rms_norm_eps

        # q, k, v, b (erase), w (write), f_a (decay, low rank), g_a (output gate, low rank): one GEMM
        self.in_proj = MergedColumnParallelLinear(d, [kd, kd, kd, kd, kd, K, K], bias=False,
                                                  quant_config=quant_config, prefix=f"{prefix}.in_proj")
        self.f_b_proj = ReplicatedLinear(K, kd, bias=False, quant_config=quant_config, prefix=f"{prefix}.f_b_proj")
        self.g_b_proj = ReplicatedLinear(K, kd, bias=True, quant_config=quant_config, prefix=f"{prefix}.g_b_proj")
        self.o_proj = RowParallelLinear(kd, d, bias=False, quant_config=quant_config, prefix=f"{prefix}.o_proj")
        f32 = torch.float32
        # q/k/v short-convolution taps, fused [q; k; v] (fp32 as in the release)
        self.conv_weight = nn.Parameter(torch.zeros(3 * kd, self.conv_kernel_size, dtype=f32), requires_grad=False)
        self.A_log = nn.Parameter(torch.zeros(H, dtype=f32), requires_grad=False)
        self.dt_bias = nn.Parameter(torch.zeros(kd, dtype=f32), requires_grad=False)
        self.o_norm_weight = nn.Parameter(torch.ones(K, dtype=f32), requires_grad=False)
        self._state_dtype = gdn2_state_dtype(vllm_config)
        self._max_num_seqs = vllm_config.scheduler_config.max_num_seqs

        compilation_config = get_current_vllm_config().compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self
        self.kv_cache = tuple(torch.tensor([]) for _ in self._state_dtype)
        self._all_true = None

    def _states(self):
        """(conv history [slots, 3 KD, 3] canonical view, recurrent state [slots, H, K, K], write-behind buffer or
        None) of this layer's state pool."""
        conv_state = self.kv_cache[0]
        if not is_conv_state_dim_first():
            conv_state = conv_state.transpose(-1, -2)
        return conv_state, self.kv_cache[1], (self.kv_cache[2] if LAZY_R > 1 else None)

    def _true(self, n: int, device) -> torch.Tensor:
        if self._all_true is None or self._all_true.shape[0] < n:
            self._all_true = torch.ones(max(n, self._max_num_seqs), dtype=torch.bool, device=device)
        return self._all_true

    # ---- MambaBase ----
    @property
    def mamba_type(self) -> MambaAttentionBackendEnum:
        return MambaAttentionBackendEnum.GDN_ATTN

    def get_state_shape(self) -> Iterable[tuple[int, ...]]:
        return gdn2_state_shape(self.num_heads, self.head_dim, self.conv_kernel_size)

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        return self._state_dtype

    # ---- forward ----
    def forward(self, hidden_states: torch.Tensor, output: torch.Tensor) -> None:
        if FUSED and SPLIT_PIECEWISE:
            from vllm.config import CUDAGraphMode

            if get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE:
                self._forward_piecewise(hidden_states, output)
                return
        torch.ops.vllm.nenya_gdn2_forward(hidden_states, output, self.prefix)

    def _forward_piecewise(self, hidden_states: torch.Tensor, output: torch.Tensor) -> None:
        """Mixed and prefill batches under PIECEWISE CUDA graphs: the projections, the gated norm and o_proj run in
        the captured graph segments; only the metadata-dependent convolutions + recurrence break out to an eager op
        (nenya_gdn2_core). The same ops as _forward_impl's general path, minus ~6 eager launches per layer and call
        (the host time that bounded short prefills)."""
        from fla.modules.fused_norm_gate import rms_norm_gated

        T = hidden_states.shape[0]
        H, K, kd = self.num_heads, self.head_dim, self.key_dim
        proj, _ = self.in_proj(hidden_states)          # [T, q k v b w f_a g_a]
        f, _ = self.f_b_proj(proj[:, 5 * kd:5 * kd + K])
        gate, _ = self.g_b_proj(proj[:, 5 * kd + K:])
        core = torch.empty((T, H, K), dtype=hidden_states.dtype, device=hidden_states.device)
        torch.ops.vllm.nenya_gdn2_core(proj, f, core, self.prefix)
        on = rms_norm_gated(core.view(T * H, K), gate.view(T * H, K), self.o_norm_weight, None,
                            activation="sigmoid", eps=self.norm_eps)
        torch.mm(on.view(T, H * K), self.o_proj.weight.t(), out=output[:T])

    def _forward_impl(self, hidden_states: torch.Tensor, output: torch.Tensor) -> None:
        from fla.modules.fused_norm_gate import rms_norm_gated

        T = hidden_states.shape[0]
        H, K, kd = self.num_heads, self.head_dim, self.key_dim
        attn_metadata = get_forward_context().attn_metadata
        md = attn_metadata.get(self.prefix) if isinstance(attn_metadata, dict) else None
        if FUSED and md is not None and md.num_prefills == 0 and md.num_decodes > 0:
            if T <= DECODE_FUSED_MAX_T:
                self._decode_fused(hidden_states, output, md)
                return
            if LAZY_R > 1:
                self._decode_lazy(hidden_states, output, md)
                return
        proj, _ = self.in_proj(hidden_states)          # [T, q k v b w f_a g_a]
        f, _ = self.f_b_proj(proj[:, 5 * kd:5 * kd + K])
        gate, _ = self.g_b_proj(proj[:, 5 * kd + K:])

        core = torch.empty((T, H, K), dtype=hidden_states.dtype, device=hidden_states.device)
        self._core_dispatch(proj, f, core)
        # fla's FusedRMSNormGated(activation='sigmoid'), the kernel training ran: rmsnorm(o) * w * sigmoid(g)
        on = rms_norm_gated(core.view(T * H, K), gate.view(T * H, K), self.o_norm_weight, None,
                            activation="sigmoid", eps=self.norm_eps)
        torch.mm(on.view(T, H * K), self.o_proj.weight.t(), out=output[:T])

    def _core_dispatch(self, proj: torch.Tensor, f: torch.Tensor, core: torch.Tensor) -> None:
        """The metadata-dependent part: short convolutions + recurrence for the batch's real rows into core
        ([T, H, K]; padding rows zero), reading and updating the state pools."""
        T = proj.shape[0]
        H, K = self.num_heads, self.head_dim
        attn_metadata = get_forward_context().attn_metadata
        md = attn_metadata.get(self.prefix) if isinstance(attn_metadata, dict) else None
        n = 0
        if md is not None:
            assert isinstance(md, GDNAttentionMetadata)
            if md.num_prefills > 0:
                # real tokens only: the chunked kernel leaves rows past the last sequence unwritten
                n = md.num_prefill_tokens + md.num_decode_tokens
            elif md.num_decodes > 0:
                # decode-only batches may be padded for CUDA graphs; padded rows map to the null state slot
                n = min(md.num_actual_tokens, md.non_spec_state_indices_tensor.shape[0])
            if n and FUSED and md.num_prefills > 0 and PREFILL_RULE == "shape" and md.spec_sequence_masks is None:
                self._prefill_by_shape(proj, f, md, core)
            elif n and FUSED and md.num_prefills > 0 and n <= SHORT_PREFILL_T and md.spec_sequence_masks is None:
                from nenya_vllm.ops.gdn2_decode import gdn2_lazy_flush, gdn2_prefill_short

                conv_state, ssm_state, lazy = self._states()
                qsl = md.non_spec_query_start_loc
                if lazy is not None:
                    gdn2_lazy_flush(ssm_state, lazy, md.non_spec_state_indices_tensor, md.has_initial_state,
                                    md.num_decodes + md.num_prefills, H, K)
                gdn2_prefill_short(proj, f, conv_state, self.conv_weight, ssm_state, qsl,
                                   md.non_spec_state_indices_tensor, md.has_initial_state, self.A_log, self.dt_bias,
                                   qsl.shape[0] - 1, H, K, core.view(T, H * K))
            elif n and FUSED and LAZY_R > 1 and md.num_prefills == 0 and md.spec_sequence_masks is None:
                # a decode-only batch outside the FULL graphs: the same kernels as _decode_lazy
                self._decode_rows(proj[:n], f[:n], md.non_spec_state_indices_tensor[:n], core[:n])
            elif n:
                self._core(proj[:n], f[:n], md, core)
        elif T and not torch.cuda.is_current_stream_capturing():
            self._profile_core(proj, f)
        if n < T:
            core[n:].zero_()

    def _prefill_by_shape(self, proj: torch.Tensor, f: torch.Tensor, md: GDNAttentionMetadata,
                          core: torch.Tensor) -> None:
        """A batch with prefill sequences (vLLM orders it decoding rows first): the decoding rows through the decode
        kernels and the prefill sequences through the sequential or the chunked kernels, whichever prefill_plan
        picks for their shape. Every path reads and updates the state pool; the sequential and decode kernels do it
        in place, the chunked one gathers and scatters the prefill sequences' states only."""
        from nenya_vllm.ops.gdn2_decode import gdn2_lazy_flush, gdn2_prefill_short

        T = proj.shape[0]
        H, K = self.num_heads, self.head_dim
        n_d, n_p = md.num_decodes, md.num_prefills
        d_tok, p_tok = md.num_decode_tokens, md.num_prefill_tokens
        n = d_tok + p_tok
        conv_state, ssm_state, lazy = self._states()
        qsl = md.non_spec_query_start_loc
        idx = md.non_spec_state_indices_tensor
        has = md.has_initial_state
        plan = prefill_plan(n_p, STEP["max_query_len"], p_tok)
        if plan == "sequential" and (n_d == 0 or (n_d <= SEQ_ALL_MAX_DECODES
                                                  and 0 < STEP["max_query_len"] <= SEQ_ALL_MAX_LEN)):
            # few decoding rows and short prompts: the decoding rows as one-token sequences of the same two kernels
            if lazy is not None:
                gdn2_lazy_flush(ssm_state, lazy, idx, has, n_d + n_p, H, K)
            gdn2_prefill_short(proj, f, conv_state, self.conv_weight, ssm_state, qsl, idx, has, self.A_log,
                               self.dt_bias, n_d + n_p, H, K, core.view(T, H * K))
            return
        if n_d:
            self._decode_rows(proj[:d_tok], f[:d_tok], idx[:n_d], core[:d_tok])
        # the prefill sequences' offsets, from 0. The same tensor OBJECT for every layer of the step: fla memoises
        # its chunk bookkeeping by the identity of cu_seqlens, and a fresh slice per layer made it recompute that
        # (~0.2 ms of host time per layer: a 2,048-token prompt's time to first token went from 41.6 to 46.8 ms)
        src = md.prefill_query_start_loc
        if _QSL_P[0] is not src or _QSL_P[1].shape[0] != n_p + 1:
            _QSL_P[0], _QSL_P[1] = src, (src if src.shape[0] == n_p + 1 else src[:n_p + 1])
        qsl_p = _QSL_P[1]
        idx_p, has_p = idx[n_d:n_d + n_p], has[n_d:n_d + n_p]
        if lazy is not None:
            # the prefill kernels read (sequences with a state) or replace the stored state
            gdn2_lazy_flush(ssm_state, lazy, idx_p, has_p, n_p, H, K)
        if plan == "sequential":
            gdn2_prefill_short(proj[d_tok:n], f[d_tok:n], conv_state, self.conv_weight, ssm_state, qsl_p, idx_p, has_p,
                               self.A_log, self.dt_bias, n_p, H, K, core[d_tok:n].view(p_tok, H * K))
        else:
            self._prefill_chunked(proj[d_tok:n], f[d_tok:n], qsl_p, idx_p, has_p, n_p, core[d_tok:n])

    def _decode_rows(self, proj: torch.Tensor, f: torch.Tensor, idx: torch.Tensor, core: torch.Tensor) -> None:
        """One decode step for n rows (one token each) on the state pool, in place: the erase/write gates, vLLM's
        short-convolution update and fla's recurrent kernel (the general decode path of _core)."""
        from fla.ops.gdn2.fused_recurrent import fused_recurrent_gdn2_fwd

        from nenya_vllm.ops.small_kernels import gdn2_gates

        n = proj.shape[0]
        H, K, kd = self.num_heads, self.head_dim, self.key_dim
        conv_state, ssm_state, lazy = self._states()
        if lazy is not None:
            # SiLU(conv) over the q/k/v columns in place, then the step kernel that writes the state every
            # LAZY_R-th step (gates and norms inside)
            from nenya_vllm.ops.gdn2_decode import gdn2_lazy_step

            causal_conv1d_update(proj[:, :3 * kd], conv_state, self.conv_weight, None, "silu",
                                 conv_state_indices=idx, validate_data=False)
            gdn2_lazy_step(proj, f, self.A_log, self.dt_bias, ssm_state, lazy, idx, n, H, K, core.view(n, kd))
            return
        b, w = gdn2_gates(proj, 3 * kd, 4 * kd, kd)
        x = causal_conv1d_update(proj[:, :3 * kd], conv_state, self.conv_weight, None, "silu",
                                 conv_state_indices=idx, validate_data=False)
        qkv = x.reshape(n, 3, H, K).permute(1, 0, 2, 3).contiguous()     # [3, n, H, K]
        fused_recurrent_gdn2_fwd(qkv[0].unsqueeze(1), qkv[1].unsqueeze(1), qkv[2].unsqueeze(1),
                                 f.view(n, 1, H, K), b.view(n, 1, H, K), w.view(n, 1, H, K),
                                 initial_state=ssm_state, scale=K ** -0.5, inplace_final_state=True,
                                 ssm_state_indices=idx, use_qk_l2norm_in_kernel=True,
                                 out=core.view(n, 1, H, K), use_gate_in_kernel=True, A_log=self.A_log,
                                 dt_bias=self.dt_bias)

    def _prefill_chunked(self, proj: torch.Tensor, f: torch.Tensor, qsl: torch.Tensor, idx: torch.Tensor,
                         has_init: torch.Tensor, n_seqs: int, core: torch.Tensor) -> None:
        """fla's chunked kernels on n_seqs prefill sequences (offsets qsl from 0), their inputs from one prep kernel;
        the sequences' states are gathered from the pool and scattered back."""
        from fla.ops.gdn2 import chunk_gdn2

        from nenya_vllm.ops.gdn2_decode import gdn2_chunk_prep

        n = proj.shape[0]
        H, K = self.num_heads, self.head_dim
        conv_state, ssm_state, _ = self._states()
        init = torch.where(has_init[:, None, None, None], ssm_state[idx].float(), 0.0)
        q, k, v, b, w = gdn2_chunk_prep(proj, conv_state, self.conv_weight, qsl, idx, has_init, n_seqs, H, K)
        o, final = chunk_gdn2(q.view(1, n, H, K), k.view(1, n, H, K), v.view(1, n, H, K), f.view(1, n, H, K),
                              b.view(1, n, H, K), w.view(1, n, H, K), scale=K ** -0.5, initial_state=init,
                              output_final_state=True, use_qk_l2norm_in_kernel=False, cu_seqlens=qsl,
                              use_gate_in_kernel=True, A_log=self.A_log, dt_bias=self.dt_bias)
        ssm_state[idx] = final.to(ssm_state.dtype)
        core.copy_(o[0])

    def _decode_fused(self, x: torch.Tensor, output: torch.Tensor, md: GDNAttentionMetadata) -> None:
        """Decode-only batch: in_proj with the short convolutions in its epilogue, the recurrence with f_b, g_b and
        the gates in its prologue (ops/gdn2_decode.py), o_proj with fla's gated RMSNorm computed in its input
        prologue -- 3 kernels instead of 9. Above GEMV_MAX_T tokens in_proj and o_proj stay on cuBLAS (with vLLM's
        convolution kernel and fla's gated norm around them)."""
        from fla.modules.fused_norm_gate import rms_norm_gated

        from nenya_vllm.ops.decode_gemv import GATED_RMSNORM, GEMV_MAX_T, decode_linear
        from nenya_vllm.ops.gdn2_decode import gdn2_in_proj, gdn2_recurrent_step

        if md.spec_sequence_masks is not None:
            raise NotImplementedError("speculative decoding is not supported by Nenya's GDN-2 layer")
        T = x.shape[0]
        H, K = self.num_heads, self.head_dim
        idx = md.non_spec_state_indices_tensor
        # decode batches may be padded for CUDA graphs; padded rows map to the null state slot (skipped)
        n = min(md.num_actual_tokens, idx.shape[0], T)
        conv_state, ssm_state, lazy = self._states()
        small = T <= GEMV_MAX_T
        if small:
            proj = gdn2_in_proj(x, self.in_proj.weight, conv_state, self.conv_weight, idx, n)
        else:
            proj, _ = self.in_proj(x)
            # SiLU(conv) written over the q/k/v columns (out=x), the layout the recurrent kernel reads
            causal_conv1d_update(proj[:n, :3 * self.key_dim], conv_state, self.conv_weight, None, "silu",
                                 conv_state_indices=idx[:n], validate_data=False)
        core, gate = gdn2_recurrent_step(proj, self.f_b_proj.weight, self.g_b_proj.weight, self.g_b_proj.bias,
                                         self.A_log, self.dt_bias, ssm_state, idx, n, H, K, lazy_state=lazy)
        if small:
            decode_linear(core, self.o_proj.weight, prologue=GATED_RMSNORM, aux=gate, norm_weight=self.o_norm_weight,
                          eps=self.norm_eps, group=K, out=output[:T])
        else:
            on = rms_norm_gated(core.view(T * H, K), gate.view(T * H, K), self.o_norm_weight, None,
                                activation="sigmoid", eps=self.norm_eps)
            torch.mm(on.view(T, H * K), self.o_proj.weight.t(), out=output[:T])

    def _decode_lazy(self, x: torch.Tensor, output: torch.Tensor, md: GDNAttentionMetadata) -> None:
        """Decode-only batch above DECODE_FUSED_MAX_T sequences: the projections on cuBLAS, vLLM's short-convolution
        update in place, the step kernel that writes the recurrent state every LAZY_R-th step (gates and norms in
        its prologue), fla's gated RMSNorm, o_proj -- 7 kernels where the general path has 10, and about a third
        less state traffic."""
        from fla.modules.fused_norm_gate import rms_norm_gated

        from nenya_vllm.ops.gdn2_decode import gdn2_lazy_step

        if md.spec_sequence_masks is not None:
            raise NotImplementedError("speculative decoding is not supported by Nenya's GDN-2 layer")
        T = x.shape[0]
        H, K, kd = self.num_heads, self.head_dim, self.key_dim
        idx = md.non_spec_state_indices_tensor
        n = min(md.num_actual_tokens, idx.shape[0], T)
        conv_state, ssm_state, lazy = self._states()
        proj, _ = self.in_proj(x)                      # [T, q k v b w f_a g_a]
        f, _ = self.f_b_proj(proj[:, 5 * kd:5 * kd + K])
        gate, _ = self.g_b_proj(proj[:, 5 * kd + K:])
        causal_conv1d_update(proj[:n, :3 * kd], conv_state, self.conv_weight, None, "silu",
                             conv_state_indices=idx[:n], validate_data=False)
        core = torch.empty((T, kd), dtype=x.dtype, device=x.device)
        gdn2_lazy_step(proj, f, self.A_log, self.dt_bias, ssm_state, lazy, idx, n, H, K, core)
        on = rms_norm_gated(core.view(T * H, K), gate.view(T * H, K), self.o_norm_weight, None,
                            activation="sigmoid", eps=self.norm_eps)
        torch.mm(on.view(T, H * K), self.o_proj.weight.t(), out=output[:T])

    def _core(self, proj: torch.Tensor, f: torch.Tensor, md: GDNAttentionMetadata, core: torch.Tensor) -> None:
        """Short convolutions + GDN-2 recurrence for the n real rows of the batch, reading and updating the state
        pool; writes o into core[:n]."""
        from fla.ops.gdn2 import chunk_gdn2
        from fla.ops.gdn2.fused_recurrent import fused_recurrent_gdn2_fwd

        from nenya_vllm.ops.small_kernels import gdn2_gates

        if md.spec_sequence_masks is not None:
            raise NotImplementedError("speculative decoding is not supported by Nenya's GDN-2 layer")
        n = proj.shape[0]
        H, K, kd = self.num_heads, self.head_dim, self.key_dim
        conv_state, ssm_state, lazy = self._states()
        if lazy is not None:
            # these kernels read and write the stored state: apply any buffered steps first
            from nenya_vllm.ops.gdn2_decode import gdn2_lazy_flush

            idx_all = md.non_spec_state_indices_tensor
            if md.num_prefills > 0:
                gdn2_lazy_flush(ssm_state, lazy, idx_all, md.has_initial_state, md.num_decodes + md.num_prefills,
                                H, K)
            else:
                gdn2_lazy_flush(ssm_state, lazy, idx_all, self._true(n, proj.device), n, H, K)
        mixed_qkv = proj[:, :3 * kd]
        # erase / write gates: sigmoid in bf16 (the release's autocast dtype), one kernel for both (the fused chunked
        # path computes them in its prep kernel)
        if not (FUSED and CHUNK_PREP and md.num_prefills > 0):
            b, w = gdn2_gates(proj, 3 * kd, 4 * kd, kd)
        # the decay gate -exp(A_log) * softplus(f + dt_bias) is computed in fp32 inside fla's kernels
        gate_kw = dict(use_gate_in_kernel=True, A_log=self.A_log, dt_bias=self.dt_bias)

        if md.num_prefills > 0:
            # every non-speculative request (decodes too, as 1-token sequences) through the chunked path
            idx = md.non_spec_state_indices_tensor
            init = torch.where(md.has_initial_state[:, None, None, None], ssm_state[idx].float(), 0.0)
            if FUSED and CHUNK_PREP:
                # the convolutions, L2 norms and gates in one kernel, in fla's layout (gdn2_chunk_prep)
                from nenya_vllm.ops.gdn2_decode import gdn2_chunk_prep

                qsl = md.non_spec_query_start_loc
                q, k, v, b, w = gdn2_chunk_prep(proj, conv_state, self.conv_weight, qsl, idx, md.has_initial_state,
                                                qsl.shape[0] - 1, H, K)
                o, final = chunk_gdn2(q.view(1, n, H, K), k.view(1, n, H, K), v.view(1, n, H, K),
                                      f.view(1, n, H, K), b.view(1, n, H, K), w.view(1, n, H, K), scale=K ** -0.5,
                                      initial_state=init, output_final_state=True, use_qk_l2norm_in_kernel=False,
                                      cu_seqlens=qsl, **gate_kw)
            else:
                x = causal_conv1d_fn(mixed_qkv.transpose(0, 1), self.conv_weight, None, conv_states=conv_state,
                                     query_start_loc=md.non_spec_query_start_loc,
                                     cache_indices=md.non_spec_state_indices_tensor,
                                     has_initial_state=md.has_initial_state, activation="silu", metadata=md)
                qkv = x.reshape(3, H, K, n).permute(0, 3, 1, 2).contiguous()     # [3, n, H, K]
                o, final = chunk_gdn2(qkv[0].unsqueeze(0), qkv[1].unsqueeze(0), qkv[2].unsqueeze(0),
                                      f.view(1, n, H, K), b.view(1, n, H, K), w.view(1, n, H, K), scale=K ** -0.5,
                                      initial_state=init, output_final_state=True, use_qk_l2norm_in_kernel=True,
                                      cu_seqlens=md.non_spec_query_start_loc, **gate_kw)
            ssm_state[idx] = final.to(ssm_state.dtype)
            core[:n].copy_(o[0])
        else:
            idx = md.non_spec_state_indices_tensor[:n]
            x = causal_conv1d_update(mixed_qkv, conv_state, self.conv_weight, None, "silu",
                                     conv_state_indices=idx, validate_data=False)
            qkv = x.reshape(n, 3, H, K).permute(1, 0, 2, 3).contiguous()     # [3, n, H, K]
            fused_recurrent_gdn2_fwd(qkv[0].unsqueeze(1), qkv[1].unsqueeze(1), qkv[2].unsqueeze(1),
                                     f.view(n, 1, H, K), b.view(n, 1, H, K), w.view(n, 1, H, K),
                                     initial_state=ssm_state, scale=K ** -0.5, inplace_final_state=True,
                                     ssm_state_indices=idx, use_qk_l2norm_in_kernel=True,
                                     out=core[:n].view(n, 1, H, K), **gate_kw)


    def _profile_core(self, proj: torch.Tensor, f: torch.Tensor) -> None:
        """Forward passes without metadata for this layer (vLLM's memory profiling run and its kernel warmup) skip
        the recurrence, so its transient buffers would be missing from the peak memory vLLM measures to size the
        KV cache: the per-sequence fp32 initial and final states (0.8 MB each per sequence) and fla's per-chunk
        states (0.8 MB per 64-token chunk). Measured on an RTX 5090 (max_num_seqs 256): the profiled peak goes
        from 1.35 to 1.91 GiB with this, and without it a 256-request batch ran out of memory at
        --gpu-memory-utilization 0.95. Run the same kernels here on the profiling batch, split into as many sequences
        as vLLM's dummy run uses, with zero inputs and throwaway states; nothing is written to the state pool and the
        output is unused. This also autotunes fla's kernels at startup instead of on the first request."""
        from fla.ops.gdn2 import chunk_gdn2

        from nenya_vllm.ops.small_kernels import gdn2_gates

        T = proj.shape[0]
        H, K, kd = self.num_heads, self.head_dim, self.key_dim
        N = min(T, self._max_num_seqs)
        # vLLM's _dummy_run spreads the T tokens evenly over N requests
        lens = torch.full((N,), T // N, dtype=torch.int32)
        if T % N:
            lens[N - T % N:] += 1
        cu = torch.zeros(N + 1, dtype=torch.int32)
        cu[1:] = torch.cumsum(lens, 0)
        b, w = gdn2_gates(proj, 3 * kd, 4 * kd, kd)
        x = torch.zeros((3 * kd, T), dtype=proj.dtype, device=proj.device)     # the short convolutions' output
        qkv = x.reshape(3, H, K, T).permute(0, 3, 1, 2).contiguous()
        init = torch.zeros((N, H, K, K), dtype=torch.float32, device=proj.device)
        chunk_gdn2(qkv[0].unsqueeze(0), qkv[1].unsqueeze(0), qkv[2].unsqueeze(0), f.view(1, T, H, K),
                   b.view(1, T, H, K), w.view(1, T, H, K), scale=K ** -0.5, initial_state=init,
                   output_final_state=True, use_qk_l2norm_in_kernel=True, cu_seqlens=cu.to(proj.device),
                   use_gate_in_kernel=True, A_log=self.A_log, dt_bias=self.dt_bias)
        if not CHUNK_FLOOR_US and not getattr(NenyaGatedDeltaNet2, "_floor_measured", False):
            _measure_chunk_floor(H, K, self.A_log, self.dt_bias, self.conv_weight)
            NenyaGatedDeltaNet2._floor_measured = True


def _measure_chunk_floor(H: int, K: int, A_log: torch.Tensor, dt_bias: torch.Tensor,
                         conv_weight: torch.Tensor) -> None:
    """The chunked prefill path's cost on a tiny batch (one sequence of 64 tokens, where the GPU work is negligible):
    this host's floor for it, which prefill_plan compares with the sequential kernels' cost. Once per process, at
    vLLM's startup profiling run; a few milliseconds."""
    import time

    from fla.ops.gdn2 import chunk_gdn2

    from nenya_vllm.ops.gdn2_decode import gdn2_chunk_prep

    try:
        dev, kd, n = A_log.device, H * K, 64
        proj = torch.zeros((n, 5 * kd + 2 * K), dtype=torch.bfloat16, device=dev)
        f = torch.zeros((n, kd), dtype=torch.bfloat16, device=dev)
        conv_state = torch.zeros((2, 3 * kd, 3), dtype=torch.bfloat16, device=dev)
        ssm = torch.zeros((2, H, K, K), dtype=torch.float32, device=dev)
        qsl = torch.tensor([0, n], dtype=torch.int32, device=dev)
        idx = torch.tensor([1], dtype=torch.int32, device=dev)
        has = torch.tensor([False], device=dev)
        times = []
        for _ in range(6):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            init = torch.where(has[:, None, None, None], ssm[idx].float(), 0.0)
            q, k, v, b, w = gdn2_chunk_prep(proj, conv_state, conv_weight, qsl, idx, has, 1, H, K)
            _, final = chunk_gdn2(q.view(1, n, H, K), k.view(1, n, H, K), v.view(1, n, H, K), f.view(1, n, H, K),
                                  b.view(1, n, H, K), w.view(1, n, H, K), scale=K ** -0.5, initial_state=init,
                                  output_final_state=True, use_qk_l2norm_in_kernel=False, cu_seqlens=qsl,
                                  use_gate_in_kernel=True, A_log=A_log, dt_bias=dt_bias)
            ssm[idx] = final
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        floor = 1e6 * min(times[2:])                       # the first calls compile and autotune
        if 100.0 <= floor <= 20000.0:
            _chunk_floor_us[0] = floor
        logger.info("Nenya GDN-2: one call of the chunked prefill path costs at least %.0f us per layer on this host "
                    "(used to choose between the sequential and the chunked kernels; NENYA_GDN_CHUNK_FLOOR_US "
                    "overrides)", _chunk_floor_us[0])
    except Exception as e:                                 # noqa: BLE001 - the default floor stays
        logger.warning("Nenya GDN-2: could not measure the chunked prefill path's floor (%r); using %.0f us", e,
                       _chunk_floor_us[0])


@eager_break_during_capture
def nenya_gdn2_forward(hidden_states: torch.Tensor, output: torch.Tensor, layer_name: str) -> None:
    forward_context: ForwardContext = get_forward_context()
    self = forward_context.no_compile_layers[layer_name]
    self._forward_impl(hidden_states, output)


def _nenya_gdn2_forward_fake(hidden_states: torch.Tensor, output: torch.Tensor, layer_name: str) -> None:
    return None


@eager_break_during_capture
def nenya_gdn2_core(proj: torch.Tensor, f: torch.Tensor, core: torch.Tensor, layer_name: str) -> None:
    forward_context: ForwardContext = get_forward_context()
    self = forward_context.no_compile_layers[layer_name]
    self._core_dispatch(proj, f, core)


def _nenya_gdn2_core_fake(proj: torch.Tensor, f: torch.Tensor, core: torch.Tensor, layer_name: str) -> None:
    return None


direct_register_custom_op(
    op_name="nenya_gdn2_forward",
    op_func=nenya_gdn2_forward,
    mutates_args=["output"],
    fake_impl=_nenya_gdn2_forward_fake,
)


direct_register_custom_op(
    op_name="nenya_gdn2_core",
    op_func=nenya_gdn2_core,
    mutates_args=["proj", "core"],
    fake_impl=_nenya_gdn2_core_fake,
)
