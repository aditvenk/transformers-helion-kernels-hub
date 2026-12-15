"""Layers for ``kernels``' layer mapping (stateless classes: ``forward`` only).

- ``MetalLinear``: transformers' Metal affine linear (``MetalConfig``, mlx-lm's 4-bit format):
  4-bit weights of group size 32, 64 or 128 run Helion's kernels (``affine``); anything else
  keeps transformers' own forward.
- ``GatedMLP``: ``down(act(gate(x)) * up(x))`` for a gated MLP whose projections are
  ``MetalLinear``: gate and up in one launch, the activation (SiLU or tanh-GELU) in one kernel.
  Mapped to each model's MLP class (``LlamaMLP``, ``MuseGlimmerTextMLP``, ...).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from . import _act
from .affine import COMPILER, affine_matmul, affine_matmul_pair


def _stock_forward():
    from transformers.integrations.metal_quantization import MetalLinear as HFMetalLinear

    return HFMetalLinear.forward


class MetalLinear(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(-1, self.in_features)
        out = affine_matmul(self, flat, self.__dict__.setdefault("_helion_memo", {}))
        if out is None:
            return _stock_forward()(self, x)
        if self.bias is not None:
            out = out + self.bias
        out = out.reshape(*x.shape[:-1], self.out_features)
        return out if out.dtype == x.dtype else out.to(x.dtype)


class GatedMLP(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gp, up = self.gate_proj, self.up_proj
        kind = _act.act_kind(self.act_fn)
        pair = None
        if hasattr(gp, "qbiases") and hasattr(up, "qbiases") and gp.bias is None and up.bias is None:
            pair = affine_matmul_pair(gp, up, x.reshape(-1, gp.in_features),
                                      gp.__dict__.setdefault("_helion_pair_memo", {}))
        if pair is None:
            g, u = gp(x).reshape(-1, gp.out_features), up(x).reshape(-1, up.out_features)
        else:
            g, u = pair
        if kind is None:
            h = self.act_fn(g) * u.to(g.dtype)
        else:
            h = _act.act_mul(COMPILER, kind, g, u, self.__dict__.setdefault("_helion_act_memo", {}))
        return self.down_proj(h.view(*x.shape[:-1], -1).to(x.dtype))
