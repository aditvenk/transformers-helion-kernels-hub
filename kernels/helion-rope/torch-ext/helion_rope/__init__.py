"""Helion rotary position embedding for transformers on Apple GPUs.

Layers (for ``kernels``' layer mapping): ``RotaryPosEmb`` (transformers' ``rotary_pos_emb``:
``apply_rotary_pos_emb``).  Functions: ``apply_rotary``.
"""

from . import rope as layers  # noqa: F401
from .rope import RotaryPosEmb, apply_rotary

__all__ = ["RotaryPosEmb", "apply_rotary", "layers"]
