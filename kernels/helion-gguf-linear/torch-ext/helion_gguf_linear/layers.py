"""Layers for ``kernels``' layer mapping (stateless classes: ``forward`` only).

- ``GgufLinear``: transformers' packed GGUF linear (made kernelizable with
  ``kernels.replace_kernel_forward_from_hub``).  Every quant type with a Helion kernel runs it,
  whatever the row count: the split layout when the weight was repacked
  (``linear.repack_weights``), the dense copy of a small Q8_0 projection (``helion_dense``,
  ``linear.dense_matmul``), else the GGUF blocks.  Any other type keeps transformers' path.
- ``GatedMLP``: ``down(act(gate(x)) * up(x))`` for a gated MLP whose projections are
  ``GgufLinear``: gate and up in one launch (when both are repacked, of one type), the
  activation (SiLU or tanh-GELU) in one kernel.  Mapped to each model's MLP class
  (``LlamaMLP``, ``Gemma3MLP``, ...).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from . import _act
from .linear import COMPILER, dense_matmul, gguf_matmul, split_matmul, split_matmul_pair


def _stock_forward():
    from transformers.integrations.gguf.utils import GgufLinear as HFGgufLinear

    return HFGgufLinear.forward


class GgufLinear(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(-1, self.in_features)
        if self.input_permutation is not None:
            flat = flat.index_select(1, self.input_permutation)
        split = getattr(self, "helion_split", None)
        if split is not None:
            out = split_matmul(split, flat, self.ggml_type, self.__dict__.setdefault("_helion_memo", {}))
        elif getattr(self, "helion_dense", None) is not None:
            out = dense_matmul(self, flat, self.__dict__.setdefault("_helion_memo", {}))
        else:
            out = gguf_matmul(self.weight, flat, self.ggml_type, self.out_features)
        if out is None:
            return _stock_forward()(self, x)
        if self.bias is not None:
            out = out + self.bias
        out = out.reshape(*x.shape[:-1], self.out_features)
        return out if out.dtype == x.dtype else out.to(x.dtype)


def _projection_pair(gp, up, x):
    """A gated MLP's gate and up projections of x in one launch, or None."""
    sg, su = getattr(gp, "helion_split", None), getattr(up, "helion_split", None)
    if sg is None or su is None or gp.ggml_type != up.ggml_type:
        return None
    if gp.input_permutation is not None or up.input_permutation is not None or gp.bias is not None \
            or up.bias is not None:
        return None
    return split_matmul_pair(sg, su, x.reshape(-1, gp.in_features), gp.ggml_type,
                             gp.__dict__.setdefault("_helion_pair_memo", {}))


class GatedMLP(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gp, up = self.gate_proj, self.up_proj
        kind = _act.act_kind(self.act_fn)
        pair = _projection_pair(gp, up, x)
        if pair is None:
            g, u = gp(x).reshape(-1, gp.out_features), up(x).reshape(-1, up.out_features)
        else:
            g, u = pair
        if kind is None:
            h = self.act_fn(g) * u.to(g.dtype)
        else:
            h = _act.act_mul(COMPILER, kind, g, u, self.__dict__.setdefault("_helion_act_memo", {}))
        return self.down_proj(h.view(*x.shape[:-1], -1).to(x.dtype))
