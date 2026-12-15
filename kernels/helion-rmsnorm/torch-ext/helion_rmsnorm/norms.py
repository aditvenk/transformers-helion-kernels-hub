"""Helion RMSNorm kernels for transformers on Apple GPUs.

Three variants of ``x * rsqrt(mean(x^2) + eps)``, computed in float32, which differ in where
the weight is applied (each matches its transformers class to the rounding):

- ``rms_norm``: ``w * normed.to(x.dtype)`` (``LlamaRMSNorm``: the weight in the model's dtype);
- ``rms_norm_f32w``: ``(normed * w).to(x.dtype)`` (the weight in float32);
- ``rms_norm_zc``: ``(normed * (1 + w)).to(x.dtype)`` (zero-centered: Gemma 3, Qwen3.5).

Layers (for ``kernels``' layer mapping): ``RMSNorm``, ``RMSNormFloatWeight``,
``RMSNormZeroCentered``.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

import helion
import helion.language as hl

from ._runtime import Compiler, ConfigTables

F32 = torch.float32
TABLES = ConfigTables("helion-rmsnorm", Path(__file__).resolve().parent)
COMPILER = Compiler(TABLES)


@helion.kernel(backend="metal", static_shapes=False)
def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    r, d = x.size()
    d = hl.specialize(d)
    out = torch.empty_like(x)
    for tile_r in hl.tile(r):
        row = x[tile_r, :].to(F32)
        inv = torch.rsqrt(torch.mean(row * row, dim=-1) + eps)
        normed = (row * inv[:, None]).to(out.dtype).to(F32)
        out[tile_r, :] = (w[None, :].to(F32) * normed).to(out.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=False)
def rms_norm_f32w(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    r, d = x.size()
    d = hl.specialize(d)
    out = torch.empty_like(x)
    for tile_r in hl.tile(r):
        row = x[tile_r, :].to(F32)
        inv = torch.rsqrt(torch.mean(row * row, dim=-1) + eps)
        out[tile_r, :] = (row * inv[:, None] * w[None, :].to(F32)).to(out.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=False)
def rms_norm_zc(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    r, d = x.size()
    d = hl.specialize(d)
    out = torch.empty_like(x)
    for tile_r in hl.tile(r):
        row = x[tile_r, :].to(F32)
        inv = torch.rsqrt(torch.mean(row * row, dim=-1) + eps)
        out[tile_r, :] = (row * inv[:, None] * (1.0 + w[None, :].to(F32))).to(out.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=False)
def rms_norm_plain(x: torch.Tensor, eps: float) -> torch.Tensor:
    """No weight (a norm built with ``with_scale=False``)."""
    r, d = x.size()
    d = hl.specialize(d)
    out = torch.empty_like(x)
    for tile_r in hl.tile(r):
        row = x[tile_r, :].to(F32)
        inv = torch.rsqrt(torch.mean(row * row, dim=-1) + eps)
        out[tile_r, :] = (row * inv[:, None]).to(out.dtype)
    return out


def norm(kernel, x: torch.Tensor, w: torch.Tensor | None, eps: float, memo: dict | None = None) -> torch.Tensor:
    """``memo`` (the caller's, one per norm) keeps each input shape's compiled kernel and its other
    arguments, so that a repeated call (a decode step's) goes straight to the kernel."""
    shape = x.shape
    x2 = x.reshape(-1, shape[-1])
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    if memo is not None and (hit := memo.get((shape, x.dtype, x.device))) is not None:
        fn, tail = hit
        return fn(x2, *tail).view(shape)
    rows = 0 if x2.shape[0] == 0 else min(x2.shape[0], 2)
    wdt = "none" if w is None else str(w.dtype)[6:]
    key = f"{kernel.name}|rows{rows}|{shape[-1]}|{str(x.dtype).removeprefix('torch.')}|{wdt}"
    default = {"block_sizes": [1], "num_warps": 16 if shape[-1] >= 1024 else 2}
    args = (x2, float(eps)) if w is None else (x2, w, float(eps))
    fn = COMPILER.compiled(kernel, args, key, [default], memo=rows)
    if memo is not None and fn is not None:
        memo[(shape, x.dtype, x.device)] = (fn, args[1:])
    return fn(*args).view(shape)


def _memo(module) -> dict:
    return module.__dict__.setdefault("_helion_memo", {})


def _eps(module) -> float:
    eps = getattr(module, "variance_epsilon", None)
    return float(eps if eps is not None else module.eps)


class RMSNorm(nn.Module):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return norm(rms_norm, hidden_states, self.weight, _eps(self), _memo(self))


class RMSNormFloatWeight(nn.Module):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        weight = getattr(self, "weight", None)
        if weight is None:
            return norm(rms_norm_plain, hidden_states, None, _eps(self), _memo(self))
        return norm(rms_norm_f32w, hidden_states, weight, _eps(self), _memo(self))


class RMSNormZeroCentered(nn.Module):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return norm(rms_norm_zc, hidden_states, self.weight, _eps(self), _memo(self))
