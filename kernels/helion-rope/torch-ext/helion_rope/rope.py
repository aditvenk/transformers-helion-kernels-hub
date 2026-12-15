"""Rotary position embedding of queries and keys in one launch.

transformers' ``apply_rotary_pos_emb`` (Llama, Mistral, Qwen2/3, Gemma 3 and most models since)
computes ``x * cos + rotate_half(x) * sin`` for the queries and for the keys in torch ops: ten
kernels per layer (a product, a negation, a concatenation, a product and a sum, for each), each
rounding to the model's dtype.  ``rope_qk`` computes both in one launch, each element's two
products and sum in float32, rounded once to the model's dtype, as MLX's ``fast.rope`` (mlx-lm's)
and llama.cpp's rope kernels do: in a float32 model bitwise what the torch ops give up to fused
multiply-adds, in a float16 or bfloat16 one closer to the exact rotation.

With ``x1``, ``x2`` the two halves of a head's ``D`` dims (``rotate_half(x) = [-x2, x1]``)::

    out[:D/2] = x1 * cos[:D/2] - x2 * sin[:D/2]
    out[D/2:] = x2 * cos[D/2:] + x1 * sin[D/2:]

``RotaryPosEmb`` is the layer transformers' ``rotary_pos_emb`` hub mapping takes; it computes
batch 1 with full-width rotation on the kernel (the shapes a single-sequence generate uses) and
anything else with the torch ops.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

import helion
import helion.language as hl

from ._runtime import Compiler, ConfigTables

F32 = torch.float32
TABLES = ConfigTables("helion-rope", Path(__file__).resolve().parent)
COMPILER = Compiler(TABLES)
DTYPES = (torch.float32, torch.float16, torch.bfloat16)


@helion.kernel(backend="metal", static_shapes=True)
def rope_qk(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """q [H, T, 2, D/2], k [HKV, T, 2, D/2] (each head's two halves; any strides), cos and sin
    [T, 2, D/2] -> the rotated q and k, contiguous, in q's and k's dtypes."""
    h, t, _, half = q.size()
    hkv = k.size(0)
    qo = torch.empty([h, t, 2, half], dtype=q.dtype, device=q.device)
    ko = torch.empty([hkv, t, 2, half], dtype=k.dtype, device=k.device)
    for tile_h, tile_t, tile_d in hl.tile([h, t, half]):
        c1 = cos[tile_t, 0, tile_d].to(F32)
        c2 = cos[tile_t, 1, tile_d].to(F32)
        s1 = sin[tile_t, 0, tile_d].to(F32)
        s2 = sin[tile_t, 1, tile_d].to(F32)
        x1 = q[tile_h, tile_t, 0, tile_d].to(F32)
        x2 = q[tile_h, tile_t, 1, tile_d].to(F32)
        qo[tile_h, tile_t, 0, tile_d] = (x1 * c1[None, :, :] - x2 * s1[None, :, :]).to(qo.dtype)
        qo[tile_h, tile_t, 1, tile_d] = (x2 * c2[None, :, :] + x1 * s2[None, :, :]).to(qo.dtype)
    for tile_h2, tile_t2, tile_d2 in hl.tile([hkv, t, half]):
        kc1 = cos[tile_t2, 0, tile_d2].to(F32)
        kc2 = cos[tile_t2, 1, tile_d2].to(F32)
        ks1 = sin[tile_t2, 0, tile_d2].to(F32)
        ks2 = sin[tile_t2, 1, tile_d2].to(F32)
        y1 = k[tile_h2, tile_t2, 0, tile_d2].to(F32)
        y2 = k[tile_h2, tile_t2, 1, tile_d2].to(F32)
        ko[tile_h2, tile_t2, 0, tile_d2] = (y1 * kc1[None, :, :] - y2 * ks1[None, :, :]).to(ko.dtype)
        ko[tile_h2, tile_t2, 1, tile_d2] = (y2 * kc2[None, :, :] + y1 * ks2[None, :, :]).to(ko.dtype)
    return qo, ko


def default_configs(t: int) -> list[helion.Config]:
    """One SIMD group per head and token at one token; 4 tokens of a head per threadgroup above."""
    bt = 1 if t == 1 else 4
    return [helion.Config(block_sizes=[1, bt, 64, 1, bt, 64], num_warps=2 * bt)]


def apply_rotary(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                 memo: tuple[dict, tuple] | None = None):
    """q [H, T, D], k [HKV, T, D] (the last dim contiguous), cos and sin [T, D] -> rotated q, k
    [H, T, D] / [HKV, T, D], contiguous; None if no kernel covers them.  ``memo``: a dict and the
    key under which to keep the compiled kernel and the sizes (``RotaryPosEmb``'s)."""
    h, t, d = q.shape
    hkv = k.shape[0]
    if d % 2 or q.stride(-1) != 1 or k.stride(-1) != 1 or cos.stride(-1) != 1 or sin.stride(-1) != 1:
        return None
    half = d // 2
    args = (q.view(h, t, 2, half), k.view(hkv, t, 2, half), cos.view(t, 2, half), sin.view(t, 2, half))
    key = f"rope_qk|t{t if t <= 16 else 'n'}|h{h}|hkv{hkv}|d{d}|{str(q.dtype)[6:]}"
    fn = COMPILER.compiled(rope_qk, args, key, default_configs(t))
    if fn is None:
        return None
    if memo is not None:
        memo[0][memo[1]] = (fn, h, hkv, t, d)
    qo, ko = fn(*args)
    return qo.view(h, t, d), ko.view(hkv, t, d)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


# Calls the kernel took, by their shapes, dtypes, device and ``unsqueeze_dim``: the compiled kernel and the views'
# sizes, so that a repeated call (a decode step's) goes straight to the kernel.
_MEMO: dict[tuple, tuple] = {}


class RotaryPosEmb(nn.Module):
    """transformers' ``apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1)``: q [B, H, T, D],
    k [B, HKV, T, D], cos and sin [B, T, D]."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                unsqueeze_dim: int = 1):
        fast = (q.shape, k.shape, cos.shape, sin.shape, q.dtype, k.dtype, cos.dtype, sin.dtype, q.is_mps,
                unsqueeze_dim)
        hit = _MEMO.get(fast)
        if hit is not None and q.stride(-1) == 1 and k.stride(-1) == 1 and cos.stride(-1) == 1 \
                and sin.stride(-1) == 1:
            fn, h, hkv, t, d = hit
            half = d // 2
            qo, ko = fn(q[0].view(h, t, 2, half), k[0].view(hkv, t, 2, half), cos[0].view(t, 2, half),
                        sin[0].view(t, 2, half))
            return qo.view(1, h, t, d), ko.view(1, hkv, t, d)
        if (unsqueeze_dim == 1 and q.dim() == 4 and k.dim() == 4 and cos.dim() == 3 and q.shape[0] == 1
                and k.shape[0] == 1 and cos.shape[0] == 1 and cos.shape == sin.shape
                and cos.shape[-1] == q.shape[-1] == k.shape[-1] and cos.shape[1] == q.shape[2] == k.shape[2]
                and q.dtype in DTYPES and k.dtype == q.dtype and cos.dtype == q.dtype and sin.dtype == q.dtype
                and q.device.type == "mps"):
            out = apply_rotary(q[0], k[0], cos[0], sin[0], memo=(_MEMO, fast))
            if out is not None:
                return out[0].unsqueeze(0), out[1].unsqueeze(0)
        cos = cos.unsqueeze(unsqueeze_dim)
        sin = sin.unsqueeze(unsqueeze_dim)
        return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)
