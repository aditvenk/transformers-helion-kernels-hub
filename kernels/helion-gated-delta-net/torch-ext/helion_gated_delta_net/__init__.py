"""Helion kernels for Qwen3.5's Gated DeltaNet (linear attention) layers on Apple GPUs.

Layers (for ``kernels``' layer mapping): ``Qwen3_5GatedDeltaNet``.
"""

from . import gdn, layers  # noqa: F401
from .layers import Qwen3_5GatedDeltaNet

__all__ = ["Qwen3_5GatedDeltaNet", "gdn", "layers"]
