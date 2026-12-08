"""Qwen3.5's Gated DeltaNet layer with Helion's conv step, gated delta rule and gated RMSNorm
(``kernels``' layer mapping: ``Qwen3_5GatedDeltaNet``).

The input projections go through the model's (kernelized) linears, or, when ``helionize``
attached one, through a fused function that runs the four in one launch
(``module.helion_fused_input``, from the linear kernels).  Batch 1; anything else keeps the
model's own forward.  These kernels update the conv and recurrent states in place, so they are
never autotuned on live arguments.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from . import gdn
from ._runtime import Compiler, ConfigTables

F32 = torch.float32
TABLES = ConfigTables("helion-gated-delta-net", Path(__file__).resolve().parent)
COMPILER = Compiler(TABLES)

# value rows per program of the gated delta rule (M4 Max): 8 for one token, 32 for more
GDN_RECURRENCE_CONFIGS = ({"block_sizes": [1, 8], "num_warps": 4}, {"block_sizes": [1, 32], "num_warps": 4})


def _spec(a) -> tuple:
    if isinstance(a, torch.Tensor):
        return (tuple(min(d, 2) for d in a.shape) if a.dim() >= 2 else tuple(a.shape), a.dtype)
    return type(a).__name__


def _run(kernel, args, config, *, static=False):
    memo = tuple((tuple(a.shape), a.dtype) if static and isinstance(a, torch.Tensor) else _spec(a) for a in args)
    key = f"{kernel.name}|{'|'.join(str(s) for s in memo)}"
    fn = COMPILER.compiled(kernel, args, key, [config], tunable=False, memo=memo)
    return fn(*args)


class Qwen3_5GatedDeltaNet(nn.Module):
    can_torch_compile = False

    def forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        from transformers.models.qwen3_5.modeling_qwen3_5 import apply_mask_to_padding_states, causal_conv1d_fn

        hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
        batch_size, seq_len, _ = hidden_states.shape
        if batch_size != 1 or kwargs.get("cu_seq_lens_q") is not None:
            raise NotImplementedError("helion-gated-delta-net runs one sequence")
        dtype = hidden_states.dtype
        hv, hk, d = self.num_v_heads, self.num_k_heads, self.head_v_dim
        layer = cache.layers[self.layer_idx] if cache is not None else None
        use_prev = cache is not None and cache.has_previous_state(self.layer_idx)

        projs = (self.in_proj_qkv, self.in_proj_z, self.in_proj_b, self.in_proj_a)
        fused_fn = getattr(self, "helion_fused_input", None)
        fused = fused_fn(*projs, hidden_states.reshape(seq_len, -1)) if fused_fn is not None else None
        if fused is not None:
            mixed_qkv, z, b, a = (t.view(1, seq_len, -1) for t in fused)
        else:
            mixed_qkv = self.in_proj_qkv(hidden_states)
            z = self.in_proj_z(hidden_states)
            b = self.in_proj_b(hidden_states)
            a = self.in_proj_a(hidden_states)

        conv_w = self.conv1d.weight.view(self.conv_dim, self.conv_kernel_size)
        if use_prev and seq_len == 1 and not layer.record_past and self.conv1d.bias is None:
            conv_state = layer.conv_states[0]
            # the conv state is updated in place, past the cache: keep its token count (as stock does)
            cache.increase_count(self.layer_idx, 0)
            mixed = _run(gdn.conv_update,
                         (conv_state.view(self.conv_dim, self.conv_kernel_size), mixed_qkv.view(-1), conv_w),
                         {"block_sizes": [256], "num_warps": 8}, static=True)
            mixed = mixed.view(1, 1, -1)
        elif use_prev and seq_len <= 16 and not layer.record_past and self.conv1d.bias is None:
            conv_state = layer.conv_states[0]
            layer.cumulative_length_linear.add_(seq_len)
            mixed = _run(gdn.conv_steps,
                         (conv_state.view(self.conv_dim, self.conv_kernel_size),
                          mixed_qkv.view(seq_len, self.conv_dim), conv_w),
                         {"block_sizes": [256], "num_warps": 8})
        else:
            xq = mixed_qkv.transpose(1, 2)
            if cache is not None:
                xq = cache.update_conv_state(xq, self.layer_idx, conv_kernel_size=self.conv_kernel_size)
            xq = causal_conv1d_fn(xq, self.conv1d.weight.squeeze(1), self.conv1d.bias,
                                  activation=self.activation, seq_idx=kwargs.get("seq_idx"))
            if cache is not None:
                xq = xq[:, :, -seq_len:]
            mixed = xq.transpose(1, 2).contiguous()

        mixed = mixed.reshape(seq_len, -1)
        query = mixed[:, : self.key_dim].view(seq_len, hk, self.head_k_dim)
        key = mixed[:, self.key_dim: 2 * self.key_dim].view(seq_len, hk, self.head_k_dim)
        value = mixed[:, 2 * self.key_dim:].view(seq_len, hv, d)

        if use_prev:
            state = layer.recurrent_states[0].view(hv, d, self.head_k_dim)
        else:
            state = torch.zeros(hv, d, self.head_k_dim, dtype=F32, device=hidden_states.device)
        cfg = GDN_RECURRENCE_CONFIGS[0 if seq_len == 1 else 1]
        out = _run(gdn.gdn_recurrent_gated,
                   (query, key, value, b.reshape(seq_len, hv), a.reshape(seq_len, hv), self.A_log, self.dt_bias, state),
                   cfg)
        if cache is not None and not (use_prev and not layer.record_past):
            cache.update_recurrent_state(state.view(1, hv, d, self.head_k_dim), self.layer_idx)

        o = _run(gdn.rms_norm_gate, (out.view(-1, d), z.reshape(-1, d).contiguous(), self.norm.weight,
                                     self.norm.variance_epsilon),
                 {"block_sizes": [1], "num_warps": 4})
        o = o.view(1, seq_len, -1)
        return self.out_proj(o if o.dtype == dtype else o.to(dtype))
