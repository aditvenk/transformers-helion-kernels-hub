"""Gated-MLP activation kernels: ``act(g) * u`` in one kernel, in place of transformers' two
ops.  Shared by the linear kernels' ``GatedMLP`` layers (``common/_act.py``, copied into each
kernel by ``scripts/sync_common.py``)."""

from __future__ import annotations

import torch

import helion
import helion.language as hl

F32 = torch.float32
SQRT_2_OVER_PI = 0.7978845608028654


@helion.kernel(backend="metal", static_shapes=False)
def silu_mul(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """silu(g) * u, in float32, stored in g's dtype."""
    m, n = g.size()
    n = hl.specialize(n)
    out = torch.empty_like(g)
    for tile_m, tile_n in hl.tile([m, n]):
        a = g[tile_m, tile_n].to(F32)
        out[tile_m, tile_n] = (a * torch.sigmoid(a) * u[tile_m, tile_n].to(F32)).to(out.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=False)
def gelu_tanh_mul(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """gelu(g, approximate="tanh") * u, in float32, stored in g's dtype."""
    m, n = g.size()
    n = hl.specialize(n)
    out = torch.empty_like(g)
    for tile_m, tile_n in hl.tile([m, n]):
        a = g[tile_m, tile_n].to(F32)
        inner = SQRT_2_OVER_PI * (a + 0.044715 * a * a * a)
        out[tile_m, tile_n] = (0.5 * a * (1.0 + torch.tanh(inner)) * u[tile_m, tile_n].to(F32)).to(out.dtype)
    return out


def act_kind(act_fn) -> str | None:
    """``"silu"`` or ``"gelu_tanh"`` for an MLP's activation module, else None (the caller keeps
    the module itself)."""
    name = type(act_fn).__name__
    if name in ("SiLU", "SiLUActivation"):
        return "silu"
    if name in ("GELUTanh", "PytorchGELUTanh", "GELUTanhActivation", "NewGELUActivation", "GELUPytorchTanh"):
        return "gelu_tanh"
    if isinstance(act_fn, torch.nn.GELU) and getattr(act_fn, "approximate", "none") == "tanh":
        return "gelu_tanh"
    return None


KERNELS = {"silu": silu_mul, "gelu_tanh": gelu_tanh_mul}


def act_mul(compiler, kind: str, g: torch.Tensor, u: torch.Tensor, memo: dict | None = None) -> torch.Tensor:
    """``act(g) * u`` with the kernel for ``kind``; g, u [M, N].  ``memo`` (the caller's, one
    per MLP) keeps the compiled kernel of each row specialization, for repeated calls."""
    g, u = g.contiguous(), u.contiguous()
    if u.dtype != g.dtype:
        u = u.to(g.dtype)
    rows = 0 if g.shape[0] == 0 else min(g.shape[0], 2)
    fast = (kind, rows, g.shape[1], g.dtype, g.device)
    if memo is not None and (fn := memo.get(fast)) is not None:
        return fn(g, u)
    kernel = KERNELS[kind]
    key = f"{kernel.name}|rows{rows}|{g.shape[1]}|{str(g.dtype).removeprefix('torch.')}"
    fn = compiler.compiled(kernel, (g, u), key, [{"block_sizes": [1, 512], "num_warps": 4}], memo=rows)
    if memo is not None and fn is not None:
        memo[fast] = fn
    return fn(g, u)
