"""Helion kernels for transformers' Metal affine linears (``MetalConfig``: the 4-bit format of
mlx-lm's checkpoints) on Apple GPUs.

Layers (for ``kernels``' layer mapping): ``MetalLinear``, ``GatedMLP``.
Functions: ``affine_matmul``, ``affine_matmul_pair``, ``affine_gdn_input``, ``dequantize``,
``supports``.
"""

from . import layers  # noqa: F401
from .affine import affine_gdn_input, affine_matmul, affine_matmul_pair, supports
from .affine_kernels import dequantize
from .layers import GatedMLP, MetalLinear

__all__ = ["GatedMLP", "MetalLinear", "affine_gdn_input", "affine_matmul", "affine_matmul_pair", "dequantize",
           "layers", "supports"]
