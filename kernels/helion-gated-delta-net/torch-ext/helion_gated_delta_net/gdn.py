"""Helion kernels for Qwen3.5's Gated DeltaNet (linear attention) layers.

Shapes are for one sequence (batch 1), activations float32 as transformers' packed GGUF path
runs them.  Kernels whose sizes follow the token count are compiled for dynamic sizes, so a new
prompt length does not compile them again.

- ``gdn_gates``: ``beta = sigmoid(b)``, ``g = -exp(A_log) * softplus(a + dt_bias)``.
- ``conv_update``: one decode step of the depthwise causal conv: shift the token into the conv
  state (in place) and return ``silu(sum(state * w))``.
- ``gdn_recurrent``: the gated delta rule over T tokens, state kept per (value head, value
  row) as ``[v][k]`` and updated in place; q, k L2-normalized inside (q also scaled by
  ``1/sqrt(d)``), key heads shared by ``HV / HK`` value heads.
- ``rms_norm_gate``: ``rmsnorm(o) * w * silu(z)`` per head (Qwen3_5RMSNormGated).
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

F32 = torch.float32


@helion.kernel(backend="metal", static_shapes=False)
def rms_norm_gate(o: torch.Tensor, z: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    r, d = o.size()
    d = hl.specialize(d)
    out = torch.empty_like(z)  # the model's dtype: the out projection takes it as is
    for tile_r in hl.tile(r):
        row = o[tile_r, :].to(F32)
        inv = torch.rsqrt(torch.mean(row * row, dim=-1) + eps)
        zz = z[tile_r, :].to(F32)
        out[tile_r, :] = (w[None, :].to(F32) * (row * inv[:, None]) * (zz * torch.sigmoid(zz))).to(out.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=False)
def gdn_gates(b: torch.Tensor, a: torch.Tensor, a_log: torch.Tensor, dt_bias: torch.Tensor):
    t, h = b.size()
    h = hl.specialize(h)
    beta = torch.empty([t, h], dtype=F32, device=b.device)
    g = torch.empty([t, h], dtype=F32, device=b.device)
    for tile_t, tile_h in hl.tile([t, h]):
        bb = b[tile_t, tile_h].to(F32)
        aa = a[tile_t, tile_h].to(F32) + dt_bias[tile_h].to(F32)[None, :]
        sp = torch.where(aa > 20.0, aa, torch.log1p(torch.exp(aa)))
        beta[tile_t, tile_h] = torch.sigmoid(bb)
        g[tile_t, tile_h] = -torch.exp(a_log[tile_h].to(F32))[None, :] * sp
    return beta, g


@helion.kernel(backend="metal", static_shapes=True)
def conv_update(state: torch.Tensor, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """state [C, 4] (in place), x [C], w [C, 4] -> silu(conv) [C]."""
    c, width = state.size()
    out = torch.empty([c], dtype=F32, device=x.device)
    for tile_c in hl.tile(c):
        # float32 math whatever the state's dtype (a bfloat16 model keeps a bfloat16 state)
        s1 = state[tile_c, 1].to(F32)
        s2 = state[tile_c, 2].to(F32)
        s3 = state[tile_c, 3].to(F32)
        xx = x[tile_c].to(F32)
        acc = (s1 * w[tile_c, 0].to(F32) + s2 * w[tile_c, 1].to(F32) + s3 * w[tile_c, 2].to(F32)
               + xx * w[tile_c, 3].to(F32))
        state[tile_c, 0] = s1.to(state.dtype)
        state[tile_c, 1] = s2.to(state.dtype)
        state[tile_c, 2] = s3.to(state.dtype)
        state[tile_c, 3] = xx.to(state.dtype)
        out[tile_c] = acc * torch.sigmoid(acc)
    return out


@helion.kernel(backend="metal", static_shapes=False)
def conv_steps(state: torch.Tensor, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``conv_update`` over T tokens: state [C, 4] (the last four inputs, in place), x [T, C]
    (token-major), w [C, 4] -> silu(conv) [T, C], token-major.  A thread walks its channels'
    tokens in order with the window in registers: one launch for a few-token step, in place of
    the cache's concatenation, the reference conv, the slice and the transposes."""
    c, width = state.size()
    width = hl.specialize(width)
    t = x.size(0)
    out = torch.empty([t, c], dtype=F32, device=x.device)
    for tile_c in hl.tile(c):
        s0 = state[tile_c, 0].to(F32)
        s1 = state[tile_c, 1].to(F32)
        s2 = state[tile_c, 2].to(F32)
        s3 = state[tile_c, 3].to(F32)
        w0 = w[tile_c, 0].to(F32)
        w1 = w[tile_c, 1].to(F32)
        w2 = w[tile_c, 2].to(F32)
        w3 = w[tile_c, 3].to(F32)
        for i in hl.grid(t):
            xx = x[i, tile_c].to(F32)
            acc = s1 * w0 + s2 * w1 + s3 * w2 + xx * w3
            out[i, tile_c] = acc * torch.sigmoid(acc)
            s0 = s1
            s1 = s2
            s2 = s3
            s3 = xx
        state[tile_c, 0] = s0.to(state.dtype)
        state[tile_c, 1] = s1.to(state.dtype)
        state[tile_c, 2] = s2.to(state.dtype)
        state[tile_c, 3] = s3.to(state.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=False)
def gdn_recurrent(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor,
                  beta: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
    """q, k [T, HK, D]; v [T, HV, D]; g, beta [T, HV]; state [HV, D (v), D (k)] in place.
    Returns out [T, HV, D]."""
    t, hk, d = q.size()
    d = hl.specialize(d)
    hk = hl.specialize(hk)
    hv = hl.specialize(v.size(1))
    group = hv // hk
    out = torch.empty([t, hv, d], dtype=F32, device=q.device)
    scale = 1.0 / (d ** 0.5)
    for tile_h, tile_v in hl.tile([hv, d]):
        s = state[tile_h, tile_v, :]
        for i in hl.grid(t):
            kh = tile_h.index // group
            kk = k[i, kh, :].to(F32)
            qq = q[i, kh, :].to(F32)
            kk = kk / torch.clamp(torch.sqrt(torch.sum(kk * kk, dim=-1)), min=1e-6)[:, None]
            qq = qq * (scale / torch.clamp(torch.sqrt(torch.sum(qq * qq, dim=-1)), min=1e-6))[:, None]
            decay = torch.exp(g[i, tile_h])
            s = s * decay[:, None, None]
            kv = torch.sum(s * kk[:, None, :], dim=-1)
            delta = (v[i, tile_h, tile_v].to(F32) - kv) * beta[i, tile_h][:, None]
            s = s + kk[:, None, :] * delta[:, :, None]
            out[i, tile_h, tile_v] = torch.sum(s * qq[:, None, :], dim=-1)
        state[tile_h, tile_v, :] = s
    return out


@helion.kernel(backend="metal", static_shapes=False)
def gdn_recurrent_gated(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, b: torch.Tensor,
                        a: torch.Tensor, a_log: torch.Tensor, dt_bias: torch.Tensor,
                        state: torch.Tensor) -> torch.Tensor:
    """``gdn_recurrent`` with the gates folded in (``beta = sigmoid(b)``,
    ``g = -exp(A_log) * softplus(a + dt_bias)`` per head and token): q, k [T, HK, D] and
    v [T, HV, D] may be strided views of the conv output (no copies); b, a [T, HV]."""
    t, hk, d = q.size()
    d = hl.specialize(d)
    hk = hl.specialize(hk)
    hv = hl.specialize(v.size(1))
    group = hv // hk
    out = torch.empty([t, hv, d], dtype=F32, device=q.device)
    scale = 1.0 / (d ** 0.5)
    for tile_h, tile_v in hl.tile([hv, d]):
        s = state[tile_h, tile_v, :]
        neg_a = -torch.exp(a_log[tile_h].to(F32))
        bias = dt_bias[tile_h].to(F32)
        for i in hl.grid(t):
            kh = tile_h.index // group
            kk = k[i, kh, :].to(F32)
            qq = q[i, kh, :].to(F32)
            kk = kk / torch.clamp(torch.sqrt(torch.sum(kk * kk, dim=-1)), min=1e-6)[:, None]
            qq = qq * (scale / torch.clamp(torch.sqrt(torch.sum(qq * qq, dim=-1)), min=1e-6))[:, None]
            aa = a[i, tile_h].to(F32) + bias
            sp = torch.where(aa > 20.0, aa, torch.log1p(torch.exp(aa)))
            decay = torch.exp(neg_a * sp)
            beta = torch.sigmoid(b[i, tile_h].to(F32))
            s = s * decay[:, None, None]
            kv = torch.sum(s * kk[:, None, :], dim=-1)
            delta = (v[i, tile_h, tile_v].to(F32) - kv) * beta[:, None]
            s = s + kk[:, None, :] * delta[:, :, None]
            out[i, tile_h, tile_v] = torch.sum(s * qq[:, None, :], dim=-1)
        state[tile_h, tile_v, :] = s
    return out
